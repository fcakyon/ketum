use std::collections::HashMap;
use std::sync::OnceLock;

use regex::Regex;

use crate::pipeline::EntityDetector;
use crate::rules::{CHUNK_OVERLAP_CHARS, MAX_CHUNK_CHARS, MAX_CHUNK_TOKENS};
use crate::unicode::CharIndex;

/// A split word token with char offsets relative to the input slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordToken {
    pub word: String,
    pub start: usize,
    pub end: usize,
}

/// Regex word splitter compatible with GLiNER2 1.2.4 and Alim's contract stub.
#[derive(Debug, Clone, Copy)]
pub struct WhitespaceTokenSplitter {
    pattern: &'static Regex,
}

impl WhitespaceTokenSplitter {
    /// GLiNER2 1.2.4 `WhitespaceTokenSplitter` pattern matching URLs, emails, handles, words, and symbols.
    pub fn gliner2() -> Self {
        static RE: OnceLock<Regex> = OnceLock::new();
        let pattern = RE.get_or_init(|| {
            Regex::new(
                r"(?i)(?:https?://[^\s]+|www\.[^\s]+)|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|@[a-z0-9_]+|[\p{L}\p{N}_]+(?:[-_][\p{L}\p{N}_]+)*|\S",
            )
            .expect("GLiNER2 word splitter regex must compile")
        });
        Self { pattern }
    }

    /// Simplified splitter used by Alim's `services/pii/stub_server.py`.
    pub fn stub() -> Self {
        static RE: OnceLock<Regex> = OnceLock::new();
        let pattern = RE.get_or_init(|| {
            Regex::new(r"[\p{L}\p{N}_]+(?:[-_][\p{L}\p{N}_]+)*|\S")
                .expect("stub word splitter regex must compile")
        });
        Self { pattern }
    }

    /// Split `text` into tokens with char offsets, lowercasing when `lower` is true.
    pub fn split(&self, text: &str, lower: bool) -> Vec<WordToken> {
        let lowered;
        let target = if lower {
            lowered = text.to_lowercase();
            lowered.as_str()
        } else {
            text
        };
        let index = CharIndex::new(target);
        self.pattern
            .find_iter(target)
            .map(|m| WordToken {
                word: m.as_str().to_owned(),
                start: index.char_offset(m.start()),
                end: index.char_offset(m.end()),
            })
            .collect()
    }
}

/// One overlapping chunk prepared for batched detector inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextChunk {
    pub start: usize,
    pub char_len: usize,
    pub padded: String,
}

fn word_subword_count(
    word: &str,
    detector: &dyn EntityDetector,
    tok_cache: &mut HashMap<String, usize>,
) -> usize {
    if let Some(&count) = tok_cache.get(word) {
        return count;
    }
    let count = detector.count_word_subwords(word);
    tok_cache.insert(word.to_owned(), count);
    count
}

fn count_subwords(
    slice_text: &str,
    detector: &dyn EntityDetector,
    tok_cache: &mut HashMap<String, usize>,
) -> usize {
    detector
        .split_words(slice_text, true)
        .into_iter()
        .map(|tok| word_subword_count(&tok.word, detector, tok_cache))
        .sum()
}

fn max_subword_end(
    chars: &[char],
    start: usize,
    hi_exclusive: usize,
    detector: &dyn EntityDetector,
    tok_cache: &mut HashMap<String, usize>,
    max_tokens: usize,
) -> usize {
    let mut lo = start + 1;
    let mut hi = hi_exclusive.saturating_sub(1);
    let mut best = lo;
    let mut slice_buf = String::new();
    while lo <= hi {
        let mid = (lo + hi) / 2;
        slice_buf.clear();
        for &ch in &chars[start..mid] {
            slice_buf.push(ch);
        }
        if count_subwords(&slice_buf, detector, tok_cache) <= max_tokens {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    best
}

fn next_chunk_start(chars: &[char], start: usize, end: usize) -> usize {
    let overlap = CHUNK_OVERLAP_CHARS.min((end - start) / 4);
    let mut next_start = (start + 1).max(end.saturating_sub(overlap));
    if next_start > start + 1 && !chars[next_start - 1].is_whitespace() {
        let mut word_start = next_start;
        while word_start < end && !chars[word_start - 1].is_whitespace() {
            word_start += 1;
        }
        if word_start < end {
            next_start = word_start;
        }
    }
    next_start
}

fn append_chunk(chunks: &mut Vec<TextChunk>, chars: &[char], start: usize, end: usize) {
    let chunk: String = chars[start..end].iter().collect();
    if chunk.trim().is_empty() {
        return;
    }
    let char_len = end - start;
    let padded = if chunk.ends_with(['.', '!', '?', '؟']) {
        chunk
    } else {
        let mut buf = String::with_capacity(chunk.len() + 2);
        buf.push_str(&chunk);
        buf.push_str(" .");
        buf
    };
    chunks.push(TextChunk {
        start,
        char_len,
        padded,
    });
}

/// Split one prepared item into overlapping chunks bounded by char and subword limits.
pub fn build_chunks(
    model_text: &str,
    detector: &dyn EntityDetector,
    tok_cache: &mut HashMap<String, usize>,
) -> Vec<TextChunk> {
    let chars: Vec<char> = model_text.chars().collect();
    let total = chars.len();
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut window = String::new();

    while start < total {
        while start < total && chars[start].is_whitespace() {
            start += 1;
        }
        if start >= total {
            break;
        }
        let max_end = (start + MAX_CHUNK_CHARS).min(total);
        window.clear();
        for &ch in &chars[start..max_end] {
            window.push(ch);
        }
        let win_len = max_end - start;
        let mut subwords = 0usize;
        let mut end = start;
        let mut oversized_next = false;
        let mut broke_early = false;

        for tok in detector.split_words(&window, true) {
            let truncated =
                tok.end == win_len && max_end < total && !chars[max_end].is_whitespace();
            let w_sub = word_subword_count(&tok.word, detector, tok_cache);
            if truncated || subwords + w_sub > MAX_CHUNK_TOKENS {
                if end == start {
                    end = if w_sub <= MAX_CHUNK_TOKENS {
                        start + tok.end
                    } else {
                        max_subword_end(
                            &chars,
                            start,
                            start + tok.end,
                            detector,
                            tok_cache,
                            MAX_CHUNK_TOKENS,
                        )
                    };
                } else {
                    let mut word_oversized = w_sub > MAX_CHUNK_TOKENS;
                    if truncated && !word_oversized {
                        let word_limit = total.min(start + tok.start + MAX_CHUNK_CHARS + 1);
                        word_oversized = word_limit - (start + tok.start) > MAX_CHUNK_CHARS
                            && !chars[max_end..word_limit].iter().any(|c| c.is_whitespace());
                    }
                    oversized_next = word_oversized;
                }
                broke_early = true;
                break;
            }
            subwords += w_sub;
            end = start + tok.end;
        }

        if !broke_early {
            end = max_end;
        }
        if end <= start {
            end = max_end;
        }
        append_chunk(&mut chunks, &chars, start, end);
        if end >= total {
            break;
        }
        start = if oversized_next {
            end
        } else {
            next_chunk_start(&chars, start, end)
        };
    }

    chunks
}
