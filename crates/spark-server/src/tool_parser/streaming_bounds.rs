// SPDX-License-Identifier: AGPL-3.0-only

//! Where a tool call starts and ends in the streaming buffer.

/// First wrapper opener in `buf`: `(position, length)`.
///   - `<tool_call>` (hermes / qwen3-coder)
///   - `<|tool_call>` (gemma-4)
///   - `<minimax:tool_call>` (MiniMax canonical)
///   - `<minimax:_call>` (MiniMax BPE-broken — F73 / fix42)
///
/// A bare `<function` in front of the opener wins: that block is a call
/// of its own and must not be flushed as content ahead of the wrapper.
pub(super) fn wrapper_open(buf: &str) -> Option<(usize, usize)> {
    [
        "<tool_call>",
        "<|tool_call>",
        "<minimax:tool_call>",
        "<minimax:_call>",
    ]
    .iter()
    .find_map(|tag| buf.find(tag).map(|p| (p, tag.len())))
    .filter(|(p, _)| buf.find("<function").is_none_or(|f| f > *p))
}

/// End of the call the buffer is inside of: `(position, length of the
/// closer, wrapper stays open)`.
///   - `</tool_call>` (hermes / qwen3-coder)
///   - `<tool_call|>` (gemma-4)
///   - `</minimax:tool_call>` / `</minimax:_call>`
///
/// A `</function>` directly followed by the next `<function=` ends the
/// call as well and leaves the wrapper open: the model put several calls
/// into one wrapper. Not inside an open `<parameter=…>` — there the text
/// is an argument value.
pub(super) fn call_close(buf: &str) -> Option<(usize, usize, bool)> {
    let wrapper = [
        "</tool_call>",
        "<tool_call|>",
        "</minimax:tool_call>",
        "</minimax:_call>",
    ]
    .iter()
    .find_map(|tag| buf.find(tag).map(|p| (p, tag.len(), false)));
    const END: &str = "</function>";
    let next_function = buf.find(END).map(|p| p + END.len()).filter(|&end| {
        let head = &buf[..end];
        let value_open = head.rfind("<parameter=") > head.rfind("</parameter>");
        !value_open && buf[end..].trim_start().starts_with("<function=")
    });
    match (next_function, wrapper) {
        (Some(end), Some((close, _, _))) if end < close => Some((end, 0, true)),
        (Some(end), None) => Some((end, 0, true)),
        _ => wrapper,
    }
}

/// `text` with one `<tool_call>` wrapper per call: a wrapper holding
/// several `<function=…>` blocks is split at the boundaries `call_close`
/// finds. For the parser of complete responses.
pub(super) fn one_wrapper_per_call(text: &str) -> std::borrow::Cow<'_, str> {
    const OPEN: &str = "<tool_call>";
    let mut out = String::new();
    let mut rest = text;
    let mut split = false;
    while let Some(open) = rest.find(OPEN) {
        let body = open + OPEN.len();
        out.push_str(&rest[..body]);
        rest = &rest[body..];
        while let Some((end, _, true)) = call_close(rest) {
            out.push_str(&rest[..end]);
            out.push_str("\n</tool_call>\n<tool_call>");
            rest = &rest[end..];
            split = true;
        }
    }
    if !split {
        return std::borrow::Cow::Borrowed(text);
    }
    out.push_str(rest);
    std::borrow::Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_function_ends_the_call_and_keeps_the_wrapper() {
        let buf = "<function=a>\n</function>\n<function=b>";
        assert_eq!(call_close(buf), Some((24, 0, true)));
        // Not decided before the next opener is complete.
        assert_eq!(call_close("<function=a>\n</function>\n<func"), None);
        assert_eq!(
            call_close("<function=a>\n</function>\n</tool_call>"),
            Some((25, 12, false))
        );
    }

    #[test]
    fn function_markup_inside_a_parameter_value_is_text() {
        let buf = "<function=a>\n<parameter=doc>\n</function>\n<function=b>";
        assert_eq!(call_close(buf), None);
    }

    #[test]
    fn bare_function_in_front_wins_over_the_wrapper() {
        assert_eq!(wrapper_open("x <tool_call>\n<function=a>"), Some((2, 11)));
        assert_eq!(wrapper_open("<function=a></function>\n<tool_call>"), None);
    }
}
