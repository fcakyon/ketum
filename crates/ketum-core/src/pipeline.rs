use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::chunking::{WhitespaceTokenSplitter, WordToken, build_chunks};
use crate::rules::{
    CategorizedSpan, LABELS, MAX_BATCH_ITEMS, MAX_TEXT_CHARS, MODEL_ID, MODEL_REVISION,
    accept_model_span, collect_rule_spans_with_index, label_to_category, merge_categorized_spans,
    normalize_span_value, trim_leading_span_label,
};
use crate::unicode::{
    CharIndex, CollapsedJumps, fold_for_search, map_collapsed_offset, prepare_model_text,
};

pub const DEFAULT_THRESHOLD: f32 = 0.5;
pub const MAX_IDENTITIES: usize = 1_000;
pub const MAX_COUNTERS: usize = 64;
pub const MAX_COUNTER_SEED: usize = 1_000_000_000;

/// A model-detected entity span using char offsets within a padded chunk string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawEntitySpan {
    pub label: String,
    pub start: usize,
    pub end: usize,
}

/// Errors produced by input validation or entity detection.
#[derive(Debug, Error)]
pub enum RedactionError {
    #[error("{0}")]
    InvalidInput(String),
    #[error("Invalid model span")]
    InvalidModelSpan,
    #[error("{0}")]
    DetectorFailure(String),
}

/// Optional literal identities, counter seeds, and raw placeholder mappings.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RedactOptions {
    #[serde(default)]
    pub identities: Option<Vec<String>>,
    #[serde(default)]
    pub counters: Option<BTreeMap<String, usize>>,
    #[serde(default)]
    pub include_mappings: bool,
}

/// Single-text redaction output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactResult {
    pub text: String,
    pub model: String,
    pub revision: String,
    pub redacted_spans: usize,
    pub placeholder_counts: BTreeMap<String, usize>,
    pub counters: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mappings: BTreeMap<String, String>,
}

/// Multi-text batch redaction output with shared placeholders and counters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchRedactResult {
    pub texts: Vec<String>,
    pub model: String,
    pub revision: String,
    pub redacted_spans: usize,
    pub placeholder_counts: BTreeMap<String, usize>,
    pub counters: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mappings: BTreeMap<String, String>,
}

/// Pluggable NER/PII detector invoked on bounded overlapping chunks.
pub trait EntityDetector: Send + Sync {
    fn model_id(&self) -> &str {
        MODEL_ID
    }

    fn model_revision(&self) -> &str {
        MODEL_REVISION
    }

    fn split_words(&self, text: &str, lower: bool) -> Vec<WordToken> {
        WhitespaceTokenSplitter::gliner2().split(text, lower)
    }

    fn count_word_subwords(&self, word: &str) -> usize {
        word.chars().count()
    }

    /// Return false when no model chunks are needed (rules-only execution).
    fn needs_model_chunks(&self) -> bool {
        true
    }

    /// Detect raw labeled spans for each padded chunk in `chunks`.
    fn detect_batch(
        &self,
        chunks: &[String],
        labels: &[&str],
        threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError>;
}

/// Deterministic rules-only detector requiring zero model weights or chunk inference.
#[derive(Debug, Default, Clone, Copy)]
pub struct RulesOnlyDetector;

impl EntityDetector for RulesOnlyDetector {
    fn model_id(&self) -> &str {
        "ketum-rules-only"
    }

    fn model_revision(&self) -> &str {
        "v1"
    }

    fn needs_model_chunks(&self) -> bool {
        false
    }

    fn detect_batch(
        &self,
        chunks: &[String],
        _labels: &[&str],
        _threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
        Ok(vec![Vec::new(); chunks.len()])
    }
}

/// Contract stub detector matching Alim's `services/pii/stub_server.py`.
#[derive(Debug, Clone)]
pub struct StubMarkerDetector {
    marker_lower: String,
    marker_char_len: usize,
}

impl Default for StubMarkerDetector {
    fn default() -> Self {
        Self::new("ACCT998877")
    }
}

impl StubMarkerDetector {
    /// Create a stub detector that flags case-insensitive occurrences of `marker` as `bank_account`.
    pub fn new(marker: impl Into<String>) -> Self {
        let raw = marker.into();
        let marker_lower = raw.to_lowercase();
        let marker_char_len = raw.chars().count();
        Self {
            marker_lower,
            marker_char_len,
        }
    }
}

impl EntityDetector for StubMarkerDetector {
    fn split_words(&self, text: &str, lower: bool) -> Vec<WordToken> {
        WhitespaceTokenSplitter::stub().split(text, lower)
    }

    fn detect_batch(
        &self,
        chunks: &[String],
        _labels: &[&str],
        _threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
        if self.marker_lower.is_empty() {
            return Ok(vec![Vec::new(); chunks.len()]);
        }
        let mut results = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let lowered = chunk.to_lowercase();
            let index = CharIndex::new(&lowered);
            let mut spans = Vec::new();
            let mut offset = 0usize;
            while let Some(rel) = lowered[offset..].find(&self.marker_lower) {
                let byte_start = offset + rel;
                let char_start = index.char_offset(byte_start);
                spans.push(RawEntitySpan {
                    label: "bank_account".to_owned(),
                    start: char_start,
                    end: char_start + self.marker_char_len,
                });
                offset = byte_start + self.marker_lower.len();
            }
            results.push(spans);
        }
        Ok(results)
    }
}

fn validate_common_options(options: &RedactOptions) -> Result<(), RedactionError> {
    if let Some(identities) = &options.identities
        && identities.len() > MAX_IDENTITIES
    {
        return Err(RedactionError::InvalidInput(
            "Invalid identities".to_owned(),
        ));
    }
    if let Some(counters) = &options.counters {
        if counters.len() > MAX_COUNTERS {
            return Err(RedactionError::InvalidInput("Invalid counters".to_owned()));
        }
        if counters.values().any(|&v| v > MAX_COUNTER_SEED) {
            return Err(RedactionError::InvalidInput("Invalid counters".to_owned()));
        }
    }
    Ok(())
}

/// Validate single-text input length and optional identities or counter seeds.
pub fn validate_input(text: &str, options: &RedactOptions) -> Result<(), RedactionError> {
    if text.chars().count() > MAX_TEXT_CHARS {
        return Err(RedactionError::InvalidInput(format!(
            "Text must contain at most {MAX_TEXT_CHARS} characters"
        )));
    }
    validate_common_options(options)
}

/// Validate batch item count, total character count, and optional identities or counter seeds.
pub fn validate_batch_input(
    texts: &[String],
    options: &RedactOptions,
) -> Result<(), RedactionError> {
    let total_chars: usize = texts.iter().map(|s| s.chars().count()).sum();
    if texts.is_empty() || texts.len() > MAX_BATCH_ITEMS || total_chars > MAX_TEXT_CHARS {
        return Err(RedactionError::InvalidInput(format!(
            "Texts must contain 1..{MAX_BATCH_ITEMS} strings totaling at most {MAX_TEXT_CHARS} characters"
        )));
    }
    validate_common_options(options)
}

struct ChunkRef {
    item_idx: usize,
    chunk_start: usize,
    chunk_len: usize,
    padded_char_len: usize,
}

fn collect_reserved_tokens(texts: &[String]) -> HashSet<&str> {
    let mut reserved = HashSet::new();
    for text in texts {
        for segment in text.split_inclusive(']') {
            if segment.ends_with(']')
                && let Some(start) = segment.rfind('[')
            {
                reserved.insert(&segment[start..]);
            }
        }
    }
    reserved
}

struct PlaceholderState<'a> {
    counters: BTreeMap<String, usize>,
    value_to_placeholder: HashMap<(&'static str, String), String>,
    counts: BTreeMap<String, usize>,
    mappings: Option<BTreeMap<String, String>>,
    reserved_tokens: HashSet<&'a str>,
}

fn apply_typed_placeholders(
    text: &str,
    char_index: &CharIndex,
    merged: &[CategorizedSpan],
    state: &mut PlaceholderState<'_>,
) -> Result<String, RedactionError> {
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;

    for span in merged {
        let raw_val = char_index.slice_chars(text, span.left, span.right);
        let norm_key = (span.category, normalize_span_value(span.category, raw_val));
        let placeholder = match state.value_to_placeholder.entry(norm_key) {
            Entry::Occupied(entry) => entry.into_mut().as_str(),
            Entry::Vacant(vacant) => {
                let entry = state.counters.entry(span.category.to_owned()).or_insert(0);
                let created = loop {
                    *entry = entry.checked_add(1).ok_or_else(|| {
                        RedactionError::InvalidInput("Invalid counters".to_owned())
                    })?;
                    let candidate = format!("[{}_{}]", span.category, *entry);
                    if !state.reserved_tokens.contains(candidate.as_str()) {
                        break candidate;
                    }
                };
                if let Some(map) = state.mappings.as_mut() {
                    map.insert(created.clone(), raw_val.to_owned());
                }
                vacant.insert(created).as_str()
            }
        };
        let count_entry = state.counts.entry(span.category.to_owned()).or_insert(0);
        *count_entry = count_entry
            .checked_add(1)
            .ok_or_else(|| RedactionError::InvalidInput("Invalid counters".to_owned()))?;
        out.push_str(char_index.slice_chars(text, cursor, span.left));
        out.push_str(placeholder);
        cursor = span.right;
    }
    out.push_str(char_index.slice_chars(text, cursor, char_index.char_len()));
    Ok(out)
}

struct ItemState {
    spans: Vec<CategorizedSpan>,
    char_index: CharIndex,
    jumps: Option<CollapsedJumps>,
}

/// Core batch pipeline shared by single and batch redaction calls.
pub fn redact_items_with_stats(
    texts: &[String],
    detector: &dyn EntityDetector,
    options: &RedactOptions,
) -> Result<(BatchRedactResult, usize), RedactionError> {
    validate_common_options(options)?;
    let folded_identities: Vec<String> = options
        .identities
        .as_deref()
        .into_iter()
        .flatten()
        .map(|s| fold_for_search(s.trim()))
        .filter(|s| !s.is_empty())
        .collect();
    let mut items: Vec<ItemState> = Vec::with_capacity(texts.len());
    let mut chunk_refs: Vec<ChunkRef> = Vec::new();
    let mut padded_chunks: Vec<String> = Vec::new();
    let mut tok_cache: HashMap<String, usize> = HashMap::new();

    let run_chunks = detector.needs_model_chunks();
    for (item_idx, text) in texts.iter().enumerate() {
        let char_index = CharIndex::new(text);
        let spans = collect_rule_spans_with_index(text, &char_index, &folded_identities);
        let jumps = if run_chunks && !text.trim().is_empty() {
            let (model_text, jumps) = prepare_model_text(text);
            for chunk in build_chunks(&model_text, detector, &mut tok_cache) {
                let padded_char_len = chunk.padded.chars().count();
                chunk_refs.push(ChunkRef {
                    item_idx,
                    chunk_start: chunk.start,
                    chunk_len: chunk.char_len,
                    padded_char_len,
                });
                padded_chunks.push(chunk.padded);
            }
            jumps
        } else {
            None
        };
        items.push(ItemState {
            spans,
            char_index,
            jumps,
        });
    }
    tok_cache.clear();

    let chunk_count = padded_chunks.len();
    if chunk_count > 0 {
        let raw_results = detector.detect_batch(&padded_chunks, &LABELS, DEFAULT_THRESHOLD)?;
        if raw_results.len() != chunk_count {
            return Err(RedactionError::DetectorFailure(
                "Detector returned mismatched batch length".to_owned(),
            ));
        }

        for (meta, spans) in chunk_refs.iter().zip(raw_results) {
            let orig_text = &texts[meta.item_idx];
            let item = &mut items[meta.item_idx];
            let orig_idx = &item.char_index;
            let item_jumps = item.jumps.as_ref();
            for span in spans {
                if span.start >= span.end || span.end > meta.padded_char_len {
                    return Err(RedactionError::InvalidModelSpan);
                }
                if span.start >= meta.chunk_len {
                    continue;
                }
                let clamped_end = span.end.min(meta.chunk_len);
                let orig_left = map_collapsed_offset(meta.chunk_start + span.start, item_jumps);
                let orig_right = map_collapsed_offset(meta.chunk_start + clamped_end, item_jumps);
                if orig_left < orig_right
                    && orig_right <= orig_idx.char_len()
                    && accept_model_span(&span.label, orig_text, orig_idx, orig_left, orig_right)
                {
                    let (trimmed_left, trimmed_right) =
                        trim_leading_span_label(orig_text, orig_idx, orig_left, orig_right);
                    item.spans.push(CategorizedSpan {
                        left: trimmed_left,
                        right: trimmed_right,
                        category: label_to_category(&span.label),
                    });
                }
            }
        }
    }

    let mut state = PlaceholderState {
        counters: options.counters.clone().unwrap_or_default(),
        value_to_placeholder: HashMap::new(),
        counts: BTreeMap::new(),
        mappings: options.include_mappings.then(BTreeMap::new),
        reserved_tokens: if options.include_mappings {
            collect_reserved_tokens(texts)
        } else {
            HashSet::new()
        },
    };
    let mut out_texts = Vec::with_capacity(texts.len());

    for (text, item) in texts.iter().zip(items) {
        let merged = merge_categorized_spans(item.spans);
        out_texts.push(apply_typed_placeholders(
            text,
            &item.char_index,
            &merged,
            &mut state,
        )?);
    }

    let redacted_spans = state.counts.values().sum();
    Ok((
        BatchRedactResult {
            texts: out_texts,
            model: detector.model_id().to_owned(),
            revision: detector.model_revision().to_owned(),
            redacted_spans,
            placeholder_counts: state.counts,
            counters: state.counters,
            mappings: state.mappings.unwrap_or_default(),
        },
        chunk_count,
    ))
}

/// Mask financial details, credentials, and government IDs in a single string.
pub fn redact(
    text: &str,
    detector: &dyn EntityDetector,
    options: &RedactOptions,
) -> Result<RedactResult, RedactionError> {
    validate_input(text, options)?;
    let single = [text.to_owned()];
    let (mut batch, _) = redact_items_with_stats(&single, detector, options)?;
    Ok(RedactResult {
        text: batch.texts.pop().unwrap_or_default(),
        model: batch.model,
        revision: batch.revision,
        redacted_spans: batch.redacted_spans,
        placeholder_counts: batch.placeholder_counts,
        counters: batch.counters,
        mappings: batch.mappings,
    })
}

/// Mask a batch of texts independently while sharing placeholders and counters.
pub fn redact_batch(
    texts: &[String],
    detector: &dyn EntityDetector,
    options: &RedactOptions,
) -> Result<BatchRedactResult, RedactionError> {
    validate_batch_input(texts, options)?;
    let (batch, _) = redact_items_with_stats(texts, detector, options)?;
    Ok(batch)
}

/// Replace mapped bracketed tokens in the input once, preserving inserted values verbatim.
pub fn restore(text: &str, mappings: &BTreeMap<String, String>) -> String {
    if mappings.is_empty() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    for segment in text.split_inclusive(']') {
        if segment.ends_with(']')
            && let Some(start) = segment.rfind('[')
            && let Some(raw) = mappings.get(&segment[start..])
        {
            out.push_str(&segment[..start]);
            out.push_str(raw);
            continue;
        }
        out.push_str(segment);
    }
    out
}
