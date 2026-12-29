use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

/// Base code points of all 68 Unicode Nd contiguous 10-digit runs (Unicode 15.0.0).
const DECIMAL_DIGIT_BASES: [u32; 68] = [
    0x0030, 0x0660, 0x06F0, 0x07C0, 0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6,
    0x0D66, 0x0DE6, 0x0E50, 0x0ED0, 0x0F20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80,
    0x1A90, 0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0,
    0xFF10, 0x104A0, 0x10D30, 0x11066, 0x110F0, 0x11136, 0x111D0, 0x112F0, 0x11450, 0x114D0,
    0x11650, 0x116C0, 0x11730, 0x118E0, 0x11950, 0x11C50, 0x11D50, 0x11DA0, 0x11F50, 0x16A60,
    0x16AC0, 0x16B50, 0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E4F0,
    0x1E950, 0x1FBF0,
];

/// Maps between Unicode scalar value (`char`) indices and UTF-8 byte offsets.
#[derive(Debug, Clone)]
pub struct CharIndex {
    ascii_len: Option<usize>,
    char_to_byte: Vec<usize>,
}

impl CharIndex {
    /// Build a char-to-byte index for `text` with zero allocation for pure ASCII inputs.
    pub fn new(text: &str) -> Self {
        if text.is_ascii() {
            return Self {
                ascii_len: Some(text.len()),
                char_to_byte: Vec::new(),
            };
        }
        let mut char_to_byte = Vec::with_capacity(text.len() + 1);
        for (byte_idx, _) in text.char_indices() {
            char_to_byte.push(byte_idx);
        }
        char_to_byte.push(text.len());
        Self {
            ascii_len: None,
            char_to_byte,
        }
    }

    /// Return the total number of Unicode scalar values in the indexed string.
    pub fn char_len(&self) -> usize {
        match self.ascii_len {
            Some(len) => len,
            None => self.char_to_byte.len().saturating_sub(1),
        }
    }

    /// Convert a char index into its exact UTF-8 byte offset.
    pub fn byte_offset(&self, char_idx: usize) -> usize {
        match self.ascii_len {
            Some(len) => char_idx.min(len),
            None => self.char_to_byte[char_idx.min(self.char_len())],
        }
    }

    /// Convert a UTF-8 byte offset into its exact char index.
    pub fn char_offset(&self, byte_idx: usize) -> usize {
        match self.ascii_len {
            Some(len) => byte_idx.min(len),
            None => self.char_to_byte.partition_point(|&b| b < byte_idx),
        }
    }

    /// Slice `text` using `[start, end)` char indices.
    pub fn slice_chars<'a>(&self, text: &'a str, start: usize, end: usize) -> &'a str {
        let b_start = self.byte_offset(start);
        let b_end = self.byte_offset(end);
        &text[b_start..b_end]
    }
}

/// Output of NFC cluster folding together with optional back-mapping arrays.
#[derive(Debug, Clone)]
pub struct FoldedText {
    pub text: String,
    pub start_map: Option<Vec<usize>>,
    pub end_map: Option<Vec<usize>>,
}

/// Sparse offset jump table for collapsed repeated separator runs.
#[derive(Debug, Clone)]
pub struct CollapsedJumps {
    pub jump_positions: Vec<usize>,
    pub cum_deltas: Vec<usize>,
}

/// Convert a Unicode Nd decimal digit to ASCII `'0'..='9'`, rejecting non-Nd numerics.
pub fn unicode_decimal_digit(ch: char) -> Option<char> {
    if ch.is_ascii_digit() {
        return Some(ch);
    }
    let cp = ch as u32;
    let idx = DECIMAL_DIGIT_BASES.partition_point(|&base| base <= cp);
    if idx == 0 {
        return None;
    }
    let base = DECIMAL_DIGIT_BASES[idx - 1];
    let delta = cp - base;
    if delta < 10 {
        Some(char::from(b'0' + delta as u8))
    } else {
        None
    }
}

/// Return true if `ch` belongs to Unicode combining mark categories (`M*`).
pub fn is_combining_mark(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

/// Return true if `ch` matches Python Unicode `\w` (`[\p{L}\p{N}_]`).
pub fn is_python_word_char(ch: char) -> bool {
    ch == '_'
        || matches!(
            get_general_category(ch),
            GeneralCategory::LowercaseLetter
                | GeneralCategory::ModifierLetter
                | GeneralCategory::OtherLetter
                | GeneralCategory::TitlecaseLetter
                | GeneralCategory::UppercaseLetter
                | GeneralCategory::DecimalNumber
                | GeneralCategory::LetterNumber
                | GeneralCategory::OtherNumber
        )
}

/// Replace every Unicode decimal digit with its ASCII equivalent while preserving char count.
pub fn normalize_digits_1to1(value: &str) -> String {
    if value.is_ascii() {
        return value.to_owned();
    }
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        out.push(unicode_decimal_digit(ch).unwrap_or(ch));
    }
    out
}

/// Fold case 1:1 while mapping Turkish dotted and dotless `I` characters to ASCII `i`.
pub fn fold_turkish(value: &str) -> String {
    if value.is_ascii() {
        return value.to_ascii_lowercase();
    }
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\u{0130}' | '\u{0131}' | 'I' => out.push('i'),
            _ => {
                if let Some(first) = ch.to_lowercase().next() {
                    out.push(first);
                } else {
                    out.push(ch);
                }
            }
        }
    }
    out
}

/// Normalize NFC, convert decimal digits, fold Turkish case, and drop combining dot above.
pub fn fold_for_search(value: &str) -> String {
    if value.is_ascii() {
        return value.to_ascii_lowercase();
    }
    let nfc: String = value.nfc().collect();
    let digits = normalize_digits_1to1(&nfc);
    let folded = fold_turkish(&digits);
    folded.replace('\u{0307}', "")
}

/// Fold NFC clusters and decimal digits while tracking char offsets back to `text`.
pub fn normalize_and_fold_with_map(text: &str) -> FoldedText {
    if text.is_ascii() {
        return FoldedText {
            text: text.to_ascii_lowercase(),
            start_map: None,
            end_map: None,
        };
    }

    let chars: Vec<char> = text.chars().collect();
    let total = chars.len();
    let mut folded_text = String::with_capacity(text.len());
    let mut start_map = Vec::with_capacity(total);
    let mut end_map = Vec::with_capacity(total);
    let mut cluster = String::new();

    let mut idx = 0;
    while idx < total {
        let ch = chars[idx];
        let mut end = idx + 1;
        while end < total && is_combining_mark(chars[end]) {
            end += 1;
        }
        if end == idx + 1 && ch.is_ascii() {
            folded_text.push(ch.to_ascii_lowercase());
            start_map.push(idx);
            end_map.push(end);
            idx = end;
            continue;
        }
        cluster.clear();
        for &c in &chars[idx..end] {
            cluster.push(c);
        }
        let folded_cluster = fold_for_search(&cluster);
        if !folded_cluster.is_empty() {
            folded_text.push_str(&folded_cluster);
            for _ in folded_cluster.chars() {
                start_map.push(idx);
                end_map.push(end);
            }
        }
        idx = end;
    }

    FoldedText {
        text: folded_text,
        start_map: Some(start_map),
        end_map: Some(end_map),
    }
}

/// Keep 1:1 char lengths when a downstream tokenizer calls `.lower()`.
pub fn safe_model_chunk(chunk: &str) -> String {
    if chunk.is_ascii() {
        return chunk.to_owned();
    }
    let needs_fix = chunk
        .chars()
        .any(|ch| ch == '\u{0130}' || ch.to_lowercase().count() != 1);
    if !needs_fix {
        return chunk.to_owned();
    }
    let mut out = String::with_capacity(chunk.len());
    for ch in chunk.chars() {
        if ch == '\u{0130}' {
            out.push('I');
        } else {
            let mut lower = ch.to_lowercase();
            let first = lower.next().unwrap_or(ch);
            if lower.next().is_some() {
                out.push(first);
            } else {
                out.push(ch);
            }
        }
    }
    out
}

/// Normalize casing length and collapse runs of 4 or more identical separators down to 3.
pub fn prepare_model_text(text: &str) -> (String, Option<CollapsedJumps>) {
    let safe = safe_model_chunk(text);
    let chars: Vec<char> = safe.chars().collect();
    let total = chars.len();
    let mut out: Option<String> = None;
    let mut jump_positions = Vec::new();
    let mut cum_deltas = Vec::new();
    let mut cum_dropped = 0usize;
    let mut cursor = 0usize;

    while cursor < total {
        let ch = chars[cursor];
        if !is_python_word_char(ch) && !ch.is_whitespace() {
            let mut end = cursor + 1;
            while end < total && chars[end] == ch {
                end += 1;
            }
            let run_len = end - cursor;
            if run_len >= 4 {
                let buf = out.get_or_insert_with(|| {
                    let mut prefix = String::with_capacity(safe.len());
                    for &prev in &chars[..cursor] {
                        prefix.push(prev);
                    }
                    prefix
                });
                for _ in 0..3 {
                    buf.push(ch);
                }
                let m0 = cursor - cum_dropped;
                cum_dropped += run_len - 3;
                jump_positions.push(m0 + 2);
                cum_deltas.push(cum_dropped);
            } else if let Some(buf) = out.as_mut() {
                for &c in &chars[cursor..end] {
                    buf.push(c);
                }
            }
            cursor = end;
        } else {
            if let Some(buf) = out.as_mut() {
                buf.push(ch);
            }
            cursor += 1;
        }
    }

    match out {
        Some(collapsed) => (
            collapsed,
            Some(CollapsedJumps {
                jump_positions,
                cum_deltas,
            }),
        ),
        None => (safe, None),
    }
}

/// Map a char offset in collapsed model text back to the original char offset.
pub fn map_collapsed_offset(pos: usize, jumps: Option<&CollapsedJumps>) -> usize {
    let Some(jumps) = jumps else {
        return pos;
    };
    let idx = jumps.jump_positions.partition_point(|&jp| jp <= pos);
    pos + if idx > 0 {
        jumps.cum_deltas[idx - 1]
    } else {
        0
    }
}

/// Map a `[start, end)` char range from folded text back to original text bounds.
pub fn mapped_span(
    start: usize,
    end: usize,
    start_map: Option<&[usize]>,
    end_map: Option<&[usize]>,
) -> (usize, usize) {
    match (start_map, end_map) {
        (Some(sm), Some(em)) if start < sm.len() && end > 0 && end <= em.len() => {
            (sm[start], em[end - 1])
        }
        _ => (start, end),
    }
}
