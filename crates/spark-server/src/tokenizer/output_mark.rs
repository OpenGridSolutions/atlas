// SPDX-License-Identifier: AGPL-3.0-only

//! The output side of the control-token boundary (`data_guard` is the
//! input side).
//!
//! The server's reasoning and tool-call parsers find `<think>` or
//! `<tool_call>` in decoded text. A model that writes such a spelling as
//! text — quoting it, explaining the format — produces ordinary tokens that
//! decode to the same characters, and the parsers acted on it: a streamed
//! answer was cut off at a quoted `<think>` or `<tool_call>`. Only the
//! control token itself means structure.
//!
//! [`mark`] breaks every spelling in decoded text that ordinary tokens
//! produced, by putting [`OUTPUT_MARK`] before its last character, so no
//! parser matches it; [`unmark`] removes the marks where text leaves the
//! server. The mark sits before the last character on purpose: a spelling
//! is only recognised once its last character is decoded, and that
//! character has not been sent yet, so text already streamed out never
//! changes.

use tokenizers::Tokenizer;

use super::data_guard::DataGuard;

/// Breaks a control-token spelling that ordinary tokens produced (a
/// Unicode noncharacter; request data cannot contain it, see `data_guard`).
pub const OUTPUT_MARK: char = '\u{FDD3}';

/// `text` without output marks: what a client receives.
pub fn unmark(text: &str) -> String {
    if text.contains(OUTPUT_MARK) {
        text.replace(OUTPUT_MARK, "")
    } else {
        text.to_string()
    }
}

/// `text`, the decoding of `ids`, with every control-token spelling that
/// ordinary tokens produced broken by [`OUTPUT_MARK`]. Spellings of control
/// tokens stay intact. Text that cannot be reconciled with its tokens, or
/// already contains the mark, is returned as it is (the behaviour before
/// marking).
pub(super) fn mark(
    guard: &DataGuard,
    tokenizer: &Tokenizer,
    ids: &[u32],
    text: String,
    skip_special_tokens: bool,
) -> String {
    let hits = guard.occurrences(&text);
    if hits.is_empty() || text.contains(OUTPUT_MARK) {
        return text;
    }
    // Where each spelling in `text` comes from, in order: a run of
    // ordinary tokens contributes the spellings its own decoding contains,
    // a visible control token exactly one. A spelling cannot straddle a
    // control token, which decodes to a whole spelling of its own.
    let mut from_text: Vec<bool> = Vec::with_capacity(hits.len());
    let mut run_start = 0;
    let decode_run = |run: &[u32], out: &mut Vec<bool>| {
        if run.is_empty() {
            return true;
        }
        match tokenizer.decode(run, skip_special_tokens) {
            Ok(part) => {
                out.extend(std::iter::repeat_n(true, guard.occurrences(&part).len()));
                true
            }
            Err(_) => false,
        }
    };
    for (i, id) in ids.iter().enumerate() {
        if !guard.is_control(*id) {
            continue;
        }
        if !decode_run(&ids[run_start..i], &mut from_text) {
            return text;
        }
        if guard.is_visible_control(*id) || !skip_special_tokens {
            from_text.push(false);
        }
        run_start = i + 1;
    }
    if !decode_run(&ids[run_start..], &mut from_text) || from_text.len() != hits.len() {
        tracing::debug!(
            spellings = hits.len(),
            reconciled = from_text.len(),
            "control-token spellings in output could not be matched to tokens; left unmarked"
        );
        return text;
    }
    let mut out = String::with_capacity(text.len() + 3 * hits.len());
    let mut at = 0;
    for (&(_, end), text_made) in hits.iter().zip(from_text) {
        if !text_made {
            continue;
        }
        let last = text[..end].chars().next_back().map_or(0, char::len_utf8);
        out.push_str(&text[at..end - last]);
        out.push(OUTPUT_MARK);
        at = end - last;
    }
    out.push_str(&text[at..]);
    out
}
