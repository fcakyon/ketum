pub mod chunking;
pub mod pipeline;
pub mod rules;
pub mod unicode;

pub use chunking::{TextChunk, WhitespaceTokenSplitter, WordToken, build_chunks};
pub use pipeline::{
    BatchRedactResult, DEFAULT_THRESHOLD, EntityDetector, MAX_COUNTER_SEED, MAX_COUNTERS,
    MAX_IDENTITIES, RawEntitySpan, RedactOptions, RedactResult, RedactionError, RulesOnlyDetector,
    StubMarkerDetector, redact, redact_batch, redact_items_with_stats, restore,
    validate_batch_input, validate_input,
};
pub use rules::{
    CHUNK_OVERLAP_CHARS, CategorizedSpan, INFERENCE_BATCH_SIZE, LABELS, MAX_BATCH_ITEMS,
    MAX_CHUNK_CHARS, MAX_CHUNK_TOKENS, MAX_TEXT_CHARS, MODEL_ID, MODEL_REVISION, accept_model_span,
    category_priority, collect_rule_spans, collect_rule_spans_with_index, is_digit_required_label,
    is_secret_label, label_to_category, luhn_valid, merge_categorized_spans, normalize_span_value,
    sentence_spans, trim_leading_span_label,
};
pub use unicode::{
    CharIndex, CollapsedJumps, FoldedText, fold_for_search, fold_turkish, map_collapsed_offset,
    normalize_and_fold_with_map, normalize_digits_1to1, prepare_model_text, safe_model_chunk,
};
