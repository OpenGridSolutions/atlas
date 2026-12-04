// SPDX-License-Identifier: AGPL-3.0-only

//! CJK token suppression (MODEL.toml `[behavior] suppress_cjk_tokens`).
//!
//! Some models drift into Chinese inside other languages (Qwen4 on German
//! prompts: "überschaubarere 代码basen"). With the flag set, every token
//! whose text contains a CJK character — Han, Hiragana/Katakana, Hangul,
//! Bopomofo, CJK and full-width punctuation — gets probability zero at every
//! position, answer and thinking alike; the token is drawn from the rest of
//! the distribution, whose ratios stay as they were.
//!
//! A token's text is read from its bytes, so byte-fallback pieces count
//! too: a piece that opens a UTF-8 sequence which can only become a CJK
//! character is masked, which keeps such a character from being spelled out
//! byte by byte. (A piece opening a sequence whose range is mixed, say
//! `EF`, stays allowed; the pieces that would complete it to a CJK
//! character carry no lead byte and are not recognisable on their own.)
//!
//! The mask is per model: installed at boot and on every swap, `None` when
//! the model's flag is off. If masking would leave a position with no
//! token at all (a grammar that only admits CJK text), that position is
//! left unmasked.

use std::sync::Arc;

/// Code-point ranges counted as CJK (inclusive).
const CJK_RANGES: [(u32, u32); 8] = [
    (0x1100, 0x11FF),   // Hangul Jamo
    (0x2E80, 0x9FFF),   // radicals .. CJK symbols, kana, Bopomofo, Han
    (0xA960, 0xA97F),   // Hangul Jamo extended A
    (0xAC00, 0xD7FF),   // Hangul syllables, Jamo extended B
    (0xF900, 0xFAFF),   // CJK compatibility ideographs
    (0xFE30, 0xFE4F),   // CJK compatibility forms
    (0xFF00, 0xFFEF),   // half-width and full-width forms
    (0x20000, 0x3FFFF), // Han extensions B..H
];

fn range_is_cjk(lo: u32, hi: u32) -> bool {
    CJK_RANGES.iter().any(|&(a, b)| a <= lo && hi <= b)
}

/// True iff `bytes` contain a CJK character, or end in an incomplete UTF-8
/// sequence that can only complete to one.
pub fn bytes_are_cjk(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        let (len, lead_bits) = match b {
            0xC0..=0xDF => (2, u32::from(b & 0x1F)),
            0xE0..=0xEF => (3, u32::from(b & 0x0F)),
            0xF0..=0xF7 => (4, u32::from(b & 0x07)),
            // ASCII, or a continuation byte without its lead.
            _ => {
                i += 1;
                continue;
            }
        };
        let mut cp = lead_bits;
        let mut have = 1;
        while have < len && i + have < bytes.len() && bytes[i + have] & 0xC0 == 0x80 {
            cp = (cp << 6) | u32::from(bytes[i + have] & 0x3F);
            have += 1;
        }
        let missing = 6 * (len - have) as u32;
        let (lo, hi) = (cp << missing, (cp << missing) | ((1u32 << missing) - 1));
        let truncated = have < len && i + have == bytes.len();
        if (have == len || truncated) && range_is_cjk(lo, hi) {
            return true;
        }
        i += have;
    }
    false
}

/// The bytes of a byte-level BPE token string (GPT-2 byte-to-unicode
/// mapping); `None` if a character is outside the mapping.
pub fn byte_level_bytes(token: &str) -> Option<Vec<u8>> {
    let direct = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
    let shifted: Vec<u8> = (0u32..256)
        .filter(|&b| !direct(b))
        .map(|b| b as u8)
        .collect();
    token
        .chars()
        .map(|c| {
            let c = c as u32;
            if c < 256 && direct(c) {
                Some(c as u8)
            } else {
                c.checked_sub(256)
                    .and_then(|n| shifted.get(n as usize).copied())
            }
        })
        .collect()
}

/// `mask[id]` for every id: the token's bytes (byte-level vocabularies) or
/// its decoded text contain CJK.
pub fn build_mask(tokenizer: &crate::tokenizer::ChatTokenizer) -> Vec<bool> {
    let inner = tokenizer.inner();
    (0..inner.get_vocab_size(true) as u32)
        .map(|id| {
            let from_bytes = inner
                .id_to_token(id)
                .and_then(|t| byte_level_bytes(&t))
                .is_some_and(|b| bytes_are_cjk(&b));
            from_bytes
                || tokenizer
                    .decode_with_special(&[id])
                    .is_ok_and(|s| bytes_are_cjk(s.as_bytes()))
        })
        .collect()
}

struct Cell(Arc<[bool]>);

static MASK: arc_swap::ArcSwapOption<Cell> = arc_swap::ArcSwapOption::const_empty();

/// Install the mask of the loaded model (`None`: suppression off).
pub fn install(mask: Option<Arc<[bool]>>) {
    MASK.store(mask.map(|m| Arc::new(Cell(m))));
}

pub fn mask() -> Option<Arc<[bool]>> {
    MASK.load().as_ref().map(|c| c.0.clone())
}

pub fn active() -> bool {
    MASK.load().is_some()
}

/// False iff suppression is on and `token` is masked.
pub fn allows(token: u32) -> bool {
    mask().is_none_or(|m| !m.get(token as usize).copied().unwrap_or(false))
}

/// Set masked tokens to -inf, unless no token would remain.
pub fn apply(logits: &mut [f32]) {
    if let Some(m) = mask() {
        apply_with(&m, logits);
    }
}

fn apply_with(mask: &[bool], logits: &mut [f32]) {
    let masked = |j: usize| mask.get(j).copied().unwrap_or(false);
    let remains = logits
        .iter()
        .enumerate()
        .any(|(j, v)| v.is_finite() && !masked(j));
    if !remains {
        return;
    }
    for (j, v) in logits.iter_mut().enumerate() {
        if masked(j) {
            *v = f32::NEG_INFINITY;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_characters() {
        for s in [
            "代码",
            "basen代码",
            "意味着",
            "ありがとう",
            "カタカナ",
            "한국어",
            "，",
            "。",
            "「",
            "Ａ",
        ] {
            assert!(bytes_are_cjk(s.as_bytes()), "{s}");
        }
        for s in [
            "Code",
            "Wärmepumpe",
            "über",
            "naïve",
            "→",
            "│──┐",
            "😀",
            "€",
            "Ж",
            "—",
            "½",
        ] {
            assert!(!bytes_are_cjk(s.as_bytes()), "{s}");
        }
    }

    #[test]
    fn incomplete_sequences() {
        let code = "代".as_bytes(); // E4 BB A3
        assert!(bytes_are_cjk(&code[..1]), "lead byte of a Han range");
        assert!(bytes_are_cjk(&code[..2]));
        assert!(!bytes_are_cjk(&code[1..]), "continuation bytes alone");
        let box_drawing = "│".as_bytes(); // E2 94 82
        assert!(!bytes_are_cjk(&box_drawing[..1]), "E2 opens mixed ranges");
        assert!(!bytes_are_cjk(&[0xEF]), "EF opens mixed ranges");
        assert!(
            bytes_are_cjk(&"，".as_bytes()[..2]),
            "EF BC: full-width forms"
        );
        let emoji = "😀".as_bytes();
        assert!(!bytes_are_cjk(&emoji[..2]));
        let ext_b = "𠀀".as_bytes(); // U+20000
        assert!(bytes_are_cjk(&ext_b[..2]));
    }

    #[test]
    fn byte_level_mapping() {
        // GPT-2 mapping: space -> 'Ġ' (U+0120), 'ä' bytes C3 A4 -> "Ã¤".
        assert_eq!(byte_level_bytes("Ġx").unwrap(), b" x");
        assert_eq!(byte_level_bytes("Ã¤").unwrap(), "ä".as_bytes());
        let han: String = "代"
            .bytes()
            .map(|b| {
                let direct = (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
                assert!(direct, "the bytes of 代 map to themselves");
                char::from(b)
            })
            .collect();
        assert_eq!(byte_level_bytes(&han).unwrap(), "代".as_bytes());
        assert!(byte_level_bytes("代").is_none(), "outside the mapping");
    }

    #[test]
    fn apply_masks_unless_nothing_remains() {
        let mask = [false, true, false, true];
        let mut l = vec![1.0, 5.0, 0.5, 4.0];
        apply_with(&mask, &mut l);
        assert_eq!(l, vec![1.0, f32::NEG_INFINITY, 0.5, f32::NEG_INFINITY]);
        let mut only_cjk = vec![f32::NEG_INFINITY, 2.0, f32::NEG_INFINITY, 1.0];
        apply_with(&mask, &mut only_cjk);
        assert_eq!(
            only_cjk,
            vec![f32::NEG_INFINITY, 2.0, f32::NEG_INFINITY, 1.0]
        );
    }
}
