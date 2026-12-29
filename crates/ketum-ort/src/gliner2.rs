use std::cmp::Ordering;

use ketum_core::{CharIndex, RawEntitySpan, WhitespaceTokenSplitter};
use ndarray::{Array2, ArrayView2, ArrayView3};

use crate::manifest::{OrtError, SchemaSpec, TokenPooling, TokenizerSpec};

/// Tokenized GLiNER2 flat entity prompt paired with subword and char mappings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedSample {
    pub normalized_text: String,
    pub input_ids: Vec<i64>,
    pub p_token_pos: usize,
    pub e_token_positions: Vec<usize>,
    pub word_first_positions: Vec<usize>,
    pub word_char_spans: Vec<(usize, usize)>,
}

/// Apply GLiNER2 input normalization prior to word splitting.
pub fn normalize_text(text: &str, tok: &TokenizerSpec) -> String {
    if text.is_empty() {
        return tok.empty_text_replacement.clone();
    }
    if tok
        .append_trailing_period_if_not_in
        .iter()
        .any(|suffix| text.ends_with(suffix))
    {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len() + 1);
    out.push_str(text);
    out.push('.');
    out
}

/// Build the GLiNER2 1.2.4 entity schema token sequence.
pub fn build_entity_schema_tokens(labels: &[&str]) -> Vec<String> {
    let mut tokens = Vec::with_capacity(labels.len() * 2 + 7);
    tokens.push("(".to_owned());
    tokens.push("[P]".to_owned());
    tokens.push("entities".to_owned());
    tokens.push("(".to_owned());
    for label in labels {
        tokens.push("[E]".to_owned());
        tokens.push((*label).to_owned());
    }
    tokens.push(")".to_owned());
    tokens.push(")".to_owned());
    tokens.push("[SEP_TEXT]".to_owned());
    tokens
}

/// Encode one chunk into GLiNER2 word-tokenized subwords with exact `[P]`, `[E]`, and word spans.
pub fn encode_chunk_with_tokenizer<F>(
    chunk: &str,
    labels: &[&str],
    schema: &SchemaSpec,
    tok_spec: &TokenizerSpec,
    mut tokenize_piece: F,
) -> Result<EncodedSample, OrtError>
where
    F: FnMut(&str) -> Result<Vec<u32>, OrtError>,
{
    let normalized_text = normalize_text(chunk, tok_spec);
    let words =
        WhitespaceTokenSplitter::gliner2().split(&normalized_text, tok_spec.lowercase_before_split);

    let matches_manifest = !schema.prefix_input_ids.is_empty()
        && schema.labels.len() == labels.len()
        && schema.labels.iter().zip(labels.iter()).all(|(a, b)| a == b);

    let (mut input_ids, p_token_pos, e_token_positions) = if matches_manifest {
        (
            schema.prefix_input_ids.clone(),
            schema.p_token_index,
            schema.e_token_indices.clone(),
        )
    } else {
        let schema_tokens = build_entity_schema_tokens(labels);
        let mut ids = Vec::new();
        let mut p_pos = None;
        let mut e_pos = Vec::with_capacity(labels.len());
        for token in &schema_tokens {
            let start = ids.len();
            let pieces = tokenize_piece(token)?;
            if token == "[P]" && !pieces.is_empty() && p_pos.is_none() {
                p_pos = Some(start);
            } else if token == "[E]" && !pieces.is_empty() {
                e_pos.push(start);
            }
            ids.extend(pieces.into_iter().map(i64::from));
        }
        let p_token_pos = p_pos
            .ok_or_else(|| OrtError::Tokenizer("missing [P] token in encoded schema".to_owned()))?;
        (ids, p_token_pos, e_pos)
    };

    if e_token_positions.len() != labels.len() {
        return Err(OrtError::Tokenizer(format!(
            "expected {} [E] tokens, encoded {}",
            labels.len(),
            e_token_positions.len()
        )));
    }

    let mut word_first_positions = Vec::with_capacity(words.len());
    let mut word_char_spans = Vec::with_capacity(words.len());
    for tok in words {
        let start = input_ids.len();
        let pieces = tokenize_piece(&tok.word)?;
        if pieces.is_empty() {
            continue;
        }
        word_first_positions.push(start);
        input_ids.extend(pieces.into_iter().map(i64::from));
        word_char_spans.push((tok.start, tok.end));
    }

    Ok(EncodedSample {
        normalized_text,
        input_ids,
        p_token_pos,
        e_token_positions,
        word_first_positions,
        word_char_spans,
    })
}

/// Pool encoder subword embeddings into one embedding per split word (first-subword matching GLiNER2).
pub fn pool_word_embeddings(
    hidden: ArrayView2<'_, f32>,
    word_first_positions: &[usize],
    pooling: TokenPooling,
) -> Result<Array2<f32>, OrtError> {
    let dim = hidden.ncols();
    let seq_len = hidden.nrows();
    if pooling != TokenPooling::First {
        return Err(OrtError::InvalidManifest(format!(
            "only first-subword pooling is supported by the exported span_head, got {pooling:?}"
        )));
    }
    let mut out = Array2::<f32>::zeros((word_first_positions.len(), dim));
    for (word_idx, &pos) in word_first_positions.iter().enumerate() {
        if pos >= seq_len {
            return Err(OrtError::Shape(format!(
                "word position {pos} out of bounds for seq_len {seq_len}"
            )));
        }
        out.row_mut(word_idx).assign(&hidden.row(pos));
    }
    Ok(out)
}

/// Return argmax over a 1D slice of logits.
pub fn argmax_count(logits: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}

/// Decode `span_head.onnx` outputs with strict shape checks, count gate, and overlap selection.
pub fn decode_entity_spans(
    normalized_text: &str,
    labels: &[&str],
    span_scores: ArrayView3<'_, f32>,
    count_logits: &[f32],
    word_char_spans: &[(usize, usize)],
    threshold: f32,
    max_width: usize,
) -> Result<Vec<RawEntitySpan>, OrtError> {
    if count_logits.is_empty() || !count_logits.iter().all(|v| v.is_finite()) {
        return Err(OrtError::Shape(
            "count_logits must be non-empty and finite".to_owned(),
        ));
    }
    let num_words = word_char_spans.len();
    if num_words == 0 {
        return Ok(Vec::new());
    }

    let (score_labels, score_words, score_widths) = span_scores.dim();
    if score_labels != labels.len() || score_words != num_words || score_widths != max_width {
        return Err(OrtError::Shape(format!(
            "span_scores shape ({score_labels}, {score_words}, {score_widths}) does not match expected ({}, {num_words}, {max_width})",
            labels.len()
        )));
    }

    if argmax_count(count_logits) == 0 {
        return Ok(Vec::new());
    }

    let char_index = CharIndex::new(normalized_text);
    let mut out = Vec::new();

    for (p, label) in labels.iter().enumerate() {
        let mut candidates: Vec<(f32, usize, usize)> = Vec::new();
        for start in 0..num_words {
            let max_w = max_width.min(num_words - start);
            for width in 0..max_w {
                let score = span_scores[[p, start, width]];
                if !score.is_finite() {
                    return Err(OrtError::Shape("non-finite span score".to_owned()));
                }
                if score < threshold {
                    continue;
                }
                let char_start = word_char_spans[start].0;
                let char_end = word_char_spans[start + width].1;
                if char_start >= char_end {
                    continue;
                }
                let trimmed = char_index
                    .slice_chars(normalized_text, char_start, char_end)
                    .trim();
                if !trimmed.is_empty() {
                    candidates.push((score, char_start, char_end));
                }
            }
        }

        candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));

        let mut selected: Vec<(usize, usize)> = Vec::new();
        for (_, char_start, char_end) in candidates {
            if selected
                .iter()
                .any(|&(prev_s, prev_e)| !(char_end <= prev_s || char_start >= prev_e))
            {
                continue;
            }
            selected.push((char_start, char_end));
            out.push(RawEntitySpan {
                label: (*label).to_owned(),
                start: char_start,
                end: char_end,
            });
        }
    }

    Ok(out)
}
