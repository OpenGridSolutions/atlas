// SPDX-License-Identifier: AGPL-3.0-only

//! Keeps request data from becoming control tokens.
//!
//! A chat template is rendered to one string and tokenized. Without a guard
//! every spelling of a control token in that string becomes the control
//! token — also when it came from a message, a tool result or a tool
//! description, which lets third-party text end a turn or open a tool call
//! (prompt injection). The reference encoders of the models tokenize message
//! data without control tokens; this module gives the template path the same
//! property:
//!
//! 1. Before rendering, every data string of the request is searched for
//!    the spellings of the model's control tokens ([`DataGuard::mark_text`]).
//!    A hit is wrapped in marker characters together with the text it would
//!    share tokens with, and the spelling itself is broken by a third
//!    marker, so the template's own logic (`'</think>' in content`,
//!    `startswith('<tool_response>')`) does not act on it either.
//! 2. After rendering, the string is split at the markers
//!    ([`DataGuard::encode`]): text outside is tokenized as before, marked
//!    text with a tokenizer that knows no added tokens.
//!
//! A request without such spellings takes the old path unchanged.
//!
//! Control tokens are: every added token flagged `special`, every added
//! token whose spelling occurs in the chat template, and the reasoning and
//! tool tags the server's parsers act on ([`STRUCTURAL`]; `<think>` and
//! `<tool_call>` are added but not special in the Qwen tokenizers). Added
//! tokens that are ordinary text for the model (Gemma's `<table>`) are not.

use anyhow::{Context, Result};
use tokenizers::Tokenizer;

/// Start and end of a span of request data that is tokenized without
/// control tokens, and the character that breaks a spelling inside it.
/// Unicode noncharacters: not valid in interchanged text, so request data
/// that contains them is changed to U+FFFD first.
const OPEN: char = '\u{FDD0}';
const CLOSE: char = '\u{FDD1}';
const BREAK: char = '\u{FDD2}';

/// Tags the server's reasoning and tool-call parsers act on. Where a
/// tokenizer has them as added tokens they are control tokens, whether or
/// not the model's template writes them.
const STRUCTURAL: [&str; 6] = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
];

fn is_marker(c: char) -> bool {
    ('\u{FDD0}'..='\u{FDEF}').contains(&c)
}

pub(super) struct DataGuard {
    /// Spellings of the control tokens, longest first.
    spellings: Vec<String>,
    /// Ids of the control tokens.
    control_ids: std::collections::HashSet<u32>,
    /// Control tokens whose spelling stays in decoded text (decoding skips
    /// the ones flagged `special`).
    visible_controls: std::collections::HashSet<u32>,
    /// The model's tokenizer without added tokens.
    plain: Tokenizer,
}

impl DataGuard {
    /// `tokenizer_json` is the content of `tokenizer.json`, `templates` the
    /// chat templates the server renders for this model.
    pub(super) fn new(tokenizer_json: &str, templates: &[&str]) -> Result<Self> {
        // What the tokenizer itself treats as added tokens, with the ids
        // it assigns them.
        let control = Tokenizer::from_bytes(tokenizer_json.as_bytes())
            .map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;
        let mut spellings = Vec::new();
        let mut control_ids = std::collections::HashSet::new();
        for (id, token) in control.get_added_tokens_decoder() {
            let in_template = templates.iter().any(|t| t.contains(token.content.as_str()));
            // A one-character spelling cannot be broken and is no control
            // token of any supported model.
            let structural = STRUCTURAL.contains(&token.content.as_str());
            if (token.special || in_template || structural) && token.content.chars().count() >= 2 {
                control_ids.insert(id);
                spellings.push(token.content);
            }
        }
        let visible_controls = control_ids
            .iter()
            .copied()
            .filter(|id| {
                control
                    .decode(&[*id], true)
                    .is_ok_and(|text| spellings.contains(&text))
            })
            .collect();
        let mut json: serde_json::Value =
            serde_json::from_str(tokenizer_json).context("tokenizer.json is not JSON")?;
        spellings.sort_by(|a, b| b.len().cmp(&a.len()).then(a.cmp(b)));
        spellings.dedup();
        json["added_tokens"] = serde_json::Value::Array(Vec::new());
        let plain = Tokenizer::from_bytes(json.to_string().as_bytes())
            .map_err(|e| anyhow::anyhow!("tokenizer without added tokens: {e}"))?;
        Ok(Self {
            spellings,
            control_ids,
            visible_controls,
            plain,
        })
    }

    /// Whether `id` is a control token that decoding writes out.
    pub(super) fn is_visible_control(&self, id: u32) -> bool {
        self.visible_controls.contains(&id)
    }

    /// Whether `id` is a control token.
    pub(super) fn is_control(&self, id: u32) -> bool {
        self.control_ids.contains(&id)
    }

    /// Spellings the guard treats as control tokens (diagnostics, tests).
    pub(super) fn spellings(&self) -> &[String] {
        &self.spellings
    }

    /// Byte ranges of the control-token spellings in `text`: leftmost
    /// first, the longest at a position, not overlapping.
    pub(super) fn occurrences(&self, text: &str) -> Vec<(usize, usize)> {
        let mut found: Vec<(usize, usize)> = self
            .spellings
            .iter()
            .flat_map(|s| {
                text.match_indices(s.as_str())
                    .map(|(at, m)| (at, at + m.len()))
            })
            .collect();
        found.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (start, end) in found {
            if out.last().is_none_or(|last| start >= last.1) {
                out.push((start, end));
            }
        }
        out
    }

    /// `text` as it goes into the template. Without a control-token
    /// spelling it is returned as is (marker characters replaced). With
    /// one, the spelling is wrapped in [`OPEN`]/[`CLOSE`] together with the
    /// rest of its whitespace-delimited word, one preceding space and the
    /// line breaks after it — the text a byte-level BPE tokenizer forms
    /// tokens with — so the span tokenizes like the same text in the
    /// model's reference encoder. Leading and trailing whitespace of the
    /// string stays outside the spans, so a template's `trim` still
    /// applies. The spelling itself is broken by [`BREAK`].
    pub(super) fn mark_text(&self, text: &str) -> String {
        let cleaned: std::borrow::Cow<'_, str> = if text.chars().any(is_marker) {
            text.chars()
                .map(|c| if is_marker(c) { '\u{FFFD}' } else { c })
                .collect::<String>()
                .into()
        } else {
            text.into()
        };
        let text = cleaned.as_ref();
        let hits = self.occurrences(text);
        if hits.is_empty() {
            return cleaned.into_owned();
        }
        let inner_start = text.len() - text.trim_start().len();
        let inner_end = text.trim_end().len();
        // Widen every hit to its span, then merge spans that touch.
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for &(hit_start, hit_end) in &hits {
            let mut start = hit_start;
            while let Some(c) = text[..start].chars().next_back() {
                if c.is_whitespace() {
                    break;
                }
                start -= c.len_utf8();
            }
            if start > inner_start && text[..start].ends_with(' ') {
                start -= 1;
            }
            let mut end = hit_end;
            while let Some(c) = text[end..].chars().next() {
                if c.is_whitespace() {
                    break;
                }
                end += c.len_utf8();
            }
            while end < inner_end && matches!(text.as_bytes()[end], b'\r' | b'\n') {
                end += 1;
            }
            match spans.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => spans.push((start, end)),
            }
        }
        let mut out = String::with_capacity(text.len() + 3 * hits.len() + 6 * spans.len());
        let mut at = 0;
        let mut hit = hits.iter().peekable();
        for (start, end) in spans {
            out.push_str(&text[at..start]);
            out.push(OPEN);
            let mut pos = start;
            while let Some(&&(hit_start, hit_end)) = hit.peek() {
                if hit_start >= end {
                    break;
                }
                // The spelling, broken after its first character.
                let first = text[hit_start..].chars().next().map_or(0, char::len_utf8);
                out.push_str(&text[pos..hit_start + first]);
                out.push(BREAK);
                out.push_str(&text[hit_start + first..hit_end]);
                pos = hit_end;
                hit.next();
            }
            out.push_str(&text[pos..end]);
            out.push(CLOSE);
            at = end;
        }
        out.push_str(&text[at..]);
        out
    }

    /// Token ids of a rendered template: text outside the marked spans
    /// through `control` (the model's tokenizer), spans without added
    /// tokens.
    pub(super) fn encode(&self, control: &Tokenizer, rendered: &str) -> Result<Vec<u32>> {
        let encode = |tokenizer: &Tokenizer, text: &str| -> Result<Vec<u32>> {
            Ok(tokenizer
                .encode(text, false)
                .map_err(|e| anyhow::anyhow!("Tokenizer encode error: {e}"))?
                .get_ids()
                .to_vec())
        };
        if !rendered.contains([OPEN, CLOSE, BREAK]) {
            return encode(control, rendered);
        }
        let mut ids = Vec::new();
        let mut in_span = false;
        let mut piece = String::new();
        let flush = |piece: &mut String, in_span: bool, ids: &mut Vec<u32>| -> Result<()> {
            if piece.is_empty() {
                return Ok(());
            }
            if in_span {
                ids.extend(self.encode_plain(piece)?);
            } else {
                ids.extend(encode(control, piece)?);
            }
            piece.clear();
            Ok(())
        };
        for c in rendered.chars() {
            match c {
                // A template may cut a span apart; an end without a start
                // changes nothing, a second start keeps the span open.
                OPEN | CLOSE => {
                    if in_span != (c == OPEN) {
                        flush(&mut piece, in_span, &mut ids)?;
                        in_span = c == OPEN;
                    }
                }
                BREAK => {
                    if !in_span {
                        // The spelling this broke must not re-form.
                        flush(&mut piece, in_span, &mut ids)?;
                    }
                }
                _ => piece.push(c),
            }
        }
        flush(&mut piece, in_span, &mut ids)?;
        Ok(ids)
    }

    /// `text` tokenized without added tokens. Some vocabularies hold a
    /// control token as an ordinary piece as well; text that would still
    /// produce one is halved until it does not. (Added tokens that are
    /// ordinary text, like a line break in SentencePiece vocabularies, may
    /// appear.)
    fn encode_plain(&self, text: &str) -> Result<Vec<u32>> {
        let ids = self
            .plain
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("Tokenizer encode error: {e}"))?
            .get_ids()
            .to_vec();
        if !ids.iter().any(|id| self.control_ids.contains(id)) {
            return Ok(ids);
        }
        let chars = text.chars().count();
        if chars < 2 {
            anyhow::bail!("request text maps to a control token and cannot be encoded as data");
        }
        let mid = text
            .char_indices()
            .nth(chars / 2)
            .map_or(text.len(), |(at, _)| at);
        let mut out = self.encode_plain(&text[..mid])?;
        out.extend(self.encode_plain(&text[mid..])?);
        Ok(out)
    }
}
