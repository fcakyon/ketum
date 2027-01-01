use std::collections::BTreeMap;
use std::sync::Mutex;

use ketum_core::{
    CharIndex, EntityDetector, LABELS, MAX_CHUNK_CHARS, MAX_CHUNK_TOKENS, MAX_COUNTER_SEED,
    RawEntitySpan, RedactOptions, RedactionError, RulesOnlyDetector, StubMarkerDetector,
    WhitespaceTokenSplitter, WordToken, redact, redact_batch, restore,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct ParityFixture {
    labels: Vec<String>,
    excluded_labels: Vec<String>,
    stub_model_cases: Vec<SingleCase>,
    counter_continuation_cases: Vec<SingleCase>,
    target_span_cases: Vec<TargetCase>,
    overeager_model_cases: Vec<SingleCase>,
    batch_cases: Vec<BatchCase>,
    trailing_and_turkish_cases: Vec<DetectorSingleCase>,
}

#[derive(Debug, Deserialize)]
struct SingleCase {
    name: String,
    input: String,
    #[serde(default)]
    identities: Option<Vec<String>>,
    #[serde(default)]
    counters: Option<BTreeMap<String, usize>>,
    expected_text: String,
    expected_redacted_spans: usize,
    expected_placeholder_counts: BTreeMap<String, usize>,
    expected_counters: BTreeMap<String, usize>,
}

#[derive(Debug, Deserialize)]
struct TargetCase {
    name: String,
    label: String,
    needle: String,
    input: String,
    expected_text: String,
    expected_redacted_spans: usize,
    expected_placeholder_counts: BTreeMap<String, usize>,
    expected_counters: BTreeMap<String, usize>,
}

#[derive(Debug, Deserialize)]
struct BatchCase {
    name: String,
    detector: String,
    inputs: Vec<String>,
    expected_texts: Vec<String>,
    expected_redacted_spans: usize,
    expected_placeholder_counts: BTreeMap<String, usize>,
    expected_counters: BTreeMap<String, usize>,
}

#[derive(Debug, Deserialize)]
struct DetectorSingleCase {
    name: String,
    detector: String,
    input: String,
    expected_text: String,
    expected_redacted_spans: usize,
    expected_placeholder_counts: BTreeMap<String, usize>,
    expected_counters: BTreeMap<String, usize>,
}

fn load_fixture() -> ParityFixture {
    let raw = include_str!("fixtures/parity_cases.json");
    serde_json::from_str(raw).expect("parity_cases.json must deserialize")
}

struct TargetSpanDetector {
    label: String,
    needle: String,
}

impl EntityDetector for TargetSpanDetector {
    fn split_words(&self, text: &str, lower: bool) -> Vec<WordToken> {
        WhitespaceTokenSplitter::stub().split(text, lower)
    }

    fn detect_batch(
        &self,
        chunks: &[String],
        _labels: &[&str],
        _threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
        let needle_len = self.needle.chars().count();
        let mut out = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let mut spans = Vec::new();
            if let Some(byte_idx) = chunk.find(&self.needle) {
                let idx = CharIndex::new(chunk);
                let char_start = idx.char_offset(byte_idx);
                spans.push(RawEntitySpan {
                    label: self.label.clone(),
                    start: char_start,
                    end: char_start + needle_len,
                });
            }
            out.push(spans);
        }
        Ok(out)
    }
}

struct OvereagerSecretAndAcronymDetector;

impl EntityDetector for OvereagerSecretAndAcronymDetector {
    fn split_words(&self, text: &str, lower: bool) -> Vec<WordToken> {
        WhitespaceTokenSplitter::stub().split(text, lower)
    }

    fn detect_batch(
        &self,
        chunks: &[String],
        _labels: &[&str],
        _threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
        let needles = [
            ("Fatih", "password"),
            ("horse-battery-staple", "password"),
            ("CVC", "card_cvv"),
            ("742", "card_cvv"),
        ];
        let mut out = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let idx = CharIndex::new(chunk);
            let mut spans = Vec::new();
            for (needle, label) in needles {
                if let Some(byte_idx) = chunk.find(needle) {
                    let start = idx.char_offset(byte_idx);
                    spans.push(RawEntitySpan {
                        label: label.to_owned(),
                        start,
                        end: start + needle.chars().count(),
                    });
                }
            }
            out.push(spans);
        }
        Ok(out)
    }
}

struct TrailingPeriodDetector;

impl EntityDetector for TrailingPeriodDetector {
    fn split_words(&self, text: &str, lower: bool) -> Vec<WordToken> {
        WhitespaceTokenSplitter::stub().split(text, lower)
    }

    fn detect_batch(
        &self,
        chunks: &[String],
        _labels: &[&str],
        _threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
        let mut out = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let len = chunk.chars().count();
            let start = if chunk.contains("padonly") {
                len - 2
            } else {
                len - 6
            };
            out.push(vec![RawEntitySpan {
                label: "bank_account".to_owned(),
                start,
                end: len,
            }]);
        }
        Ok(out)
    }
}

struct LowercasingOffsetDetector(StubMarkerDetector);

impl EntityDetector for LowercasingOffsetDetector {
    fn split_words(&self, text: &str, lower: bool) -> Vec<WordToken> {
        self.0.split_words(text, lower)
    }

    fn detect_batch(
        &self,
        chunks: &[String],
        labels: &[&str],
        threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
        for chunk in chunks {
            assert_eq!(
                chunk.to_lowercase().chars().count(),
                chunk.chars().count(),
                "detector received character that expands under lowercase"
            );
        }
        self.0.detect_batch(chunks, labels, threshold)
    }
}

struct BadSpanDetector;

impl EntityDetector for BadSpanDetector {
    fn detect_batch(
        &self,
        chunks: &[String],
        _labels: &[&str],
        _threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
        Ok(chunks
            .iter()
            .map(|c| {
                vec![RawEntitySpan {
                    label: "bank_account".to_owned(),
                    start: 0,
                    end: c.chars().count() + 5,
                }]
            })
            .collect())
    }
}

struct BatchedCountingDetector {
    inner: StubMarkerDetector,
    batch_sizes: Mutex<Vec<usize>>,
}

impl BatchedCountingDetector {
    fn new() -> Self {
        Self {
            inner: StubMarkerDetector::default(),
            batch_sizes: Mutex::new(Vec::new()),
        }
    }
}

impl EntityDetector for BatchedCountingDetector {
    fn split_words(&self, text: &str, lower: bool) -> Vec<WordToken> {
        self.inner.split_words(text, lower)
    }

    fn detect_batch(
        &self,
        chunks: &[String],
        labels: &[&str],
        threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
        self.batch_sizes.lock().unwrap().push(chunks.len());
        self.inner.detect_batch(chunks, labels, threshold)
    }
}

struct DenseTokenDetector(StubMarkerDetector);

impl EntityDetector for DenseTokenDetector {
    fn split_words(&self, text: &str, lower: bool) -> Vec<WordToken> {
        self.0.split_words(text, lower)
    }

    fn count_word_subwords(&self, word: &str) -> usize {
        word.chars().count().div_ceil(2)
    }

    fn detect_batch(
        &self,
        chunks: &[String],
        labels: &[&str],
        threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
        self.0.detect_batch(chunks, labels, threshold)
    }
}

#[derive(Default)]
struct GlinerStats {
    max_subwords: usize,
    max_word_len: usize,
    max_splitter_len: usize,
    chunk_count: usize,
}

struct GlinerStyleDetector {
    inner: StubMarkerDetector,
    chars_per_subword: usize,
    stats: Mutex<GlinerStats>,
}

impl GlinerStyleDetector {
    fn new(chars_per_subword: usize) -> Self {
        Self {
            inner: StubMarkerDetector::default(),
            chars_per_subword,
            stats: Mutex::new(GlinerStats::default()),
        }
    }
}

impl EntityDetector for GlinerStyleDetector {
    fn split_words(&self, text: &str, lower: bool) -> Vec<WordToken> {
        let len = text.chars().count();
        let mut st = self.stats.lock().unwrap();
        st.max_splitter_len = st.max_splitter_len.max(len);
        drop(st);
        self.inner.split_words(text, lower)
    }

    fn count_word_subwords(&self, word: &str) -> usize {
        let len = word.chars().count();
        if len == 0 {
            return 0;
        }
        let mut st = self.stats.lock().unwrap();
        st.max_word_len = st.max_word_len.max(len);
        drop(st);
        if len == 1 && !word.chars().next().unwrap().is_alphanumeric() {
            2
        } else {
            len.div_ceil(self.chars_per_subword)
        }
    }

    fn detect_batch(
        &self,
        chunks: &[String],
        labels: &[&str],
        threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
        for chunk in chunks {
            let subwords: usize = self
                .inner
                .split_words(chunk, true)
                .into_iter()
                .map(|tok| self.count_word_subwords(&tok.word))
                .sum();
            let mut st = self.stats.lock().unwrap();
            st.chunk_count += 1;
            st.max_subwords = st.max_subwords.max(subwords);
        }
        self.inner.detect_batch(chunks, labels, threshold)
    }
}

#[test]
fn labels_match_pruned_11_set() {
    let fixture = load_fixture();
    let actual: Vec<&str> = LABELS.to_vec();
    let expected: Vec<&str> = fixture.labels.iter().map(String::as_str).collect();
    assert_eq!(actual, expected);
    assert_eq!(LABELS.len(), 11);
    for excluded in &fixture.excluded_labels {
        assert!(!LABELS.contains(&excluded.as_str()));
    }
}

#[test]
fn parity_stub_model_cases() {
    let fixture = load_fixture();
    let stub = StubMarkerDetector::default();
    for case in &fixture.stub_model_cases {
        let opts = RedactOptions {
            identities: case.identities.clone(),
            counters: case.counters.clone(),
            ..RedactOptions::default()
        };
        let res = redact(&case.input, &stub, &opts).unwrap();
        assert_eq!(res.text, case.expected_text, "case {}", case.name);
        assert_eq!(
            res.redacted_spans, case.expected_redacted_spans,
            "case {} spans",
            case.name
        );
        assert_eq!(
            res.placeholder_counts, case.expected_placeholder_counts,
            "case {} counts",
            case.name
        );
        assert_eq!(
            res.counters, case.expected_counters,
            "case {} counters",
            case.name
        );
    }
}

#[test]
fn parity_counter_continuation_cases() {
    let fixture = load_fixture();
    let stub = StubMarkerDetector::default();
    for case in &fixture.counter_continuation_cases {
        let opts = RedactOptions {
            counters: case.counters.clone(),
            ..RedactOptions::default()
        };
        let res = redact(&case.input, &stub, &opts).unwrap();
        assert_eq!(res.text, case.expected_text, "case {}", case.name);
        assert_eq!(
            res.redacted_spans, case.expected_redacted_spans,
            "case {} spans",
            case.name
        );
        assert_eq!(
            res.placeholder_counts, case.expected_placeholder_counts,
            "case {} counts",
            case.name
        );
        assert_eq!(
            res.counters, case.expected_counters,
            "case {} counters",
            case.name
        );
    }
}

#[test]
fn parity_target_span_cases() {
    let fixture = load_fixture();
    for case in &fixture.target_span_cases {
        let detector = TargetSpanDetector {
            label: case.label.clone(),
            needle: case.needle.clone(),
        };
        let res = redact(&case.input, &detector, &RedactOptions::default()).unwrap();
        assert_eq!(res.text, case.expected_text, "case {}", case.name);
        assert_eq!(
            res.redacted_spans, case.expected_redacted_spans,
            "case {} spans",
            case.name
        );
        assert_eq!(
            res.placeholder_counts, case.expected_placeholder_counts,
            "case {} counts",
            case.name
        );
        assert_eq!(
            res.counters, case.expected_counters,
            "case {} counters",
            case.name
        );
    }
}

#[test]
fn parity_overeager_model_cases() {
    let fixture = load_fixture();
    let detector = OvereagerSecretAndAcronymDetector;
    for case in &fixture.overeager_model_cases {
        let res = redact(&case.input, &detector, &RedactOptions::default()).unwrap();
        assert_eq!(res.text, case.expected_text, "case {}", case.name);
        assert_eq!(
            res.redacted_spans, case.expected_redacted_spans,
            "case {} spans",
            case.name
        );
        assert_eq!(
            res.placeholder_counts, case.expected_placeholder_counts,
            "case {} counts",
            case.name
        );
        assert_eq!(
            res.counters, case.expected_counters,
            "case {} counters",
            case.name
        );
    }
}

#[test]
fn parity_batch_cases() {
    let fixture = load_fixture();
    let stub = StubMarkerDetector::default();
    let overeager = OvereagerSecretAndAcronymDetector;
    for case in &fixture.batch_cases {
        let detector: &dyn EntityDetector = match case.detector.as_str() {
            "stub" => &stub,
            "overeager" => &overeager,
            other => panic!("unknown detector {other}"),
        };
        let res = redact_batch(&case.inputs, detector, &RedactOptions::default()).unwrap();
        assert_eq!(res.texts, case.expected_texts, "case {}", case.name);
        assert_eq!(
            res.redacted_spans, case.expected_redacted_spans,
            "case {} spans",
            case.name
        );
        assert_eq!(
            res.placeholder_counts, case.expected_placeholder_counts,
            "case {} counts",
            case.name
        );
        assert_eq!(
            res.counters, case.expected_counters,
            "case {} counters",
            case.name
        );
    }
}

#[test]
fn parity_trailing_and_turkish_cases() {
    let fixture = load_fixture();
    let tp = TrailingPeriodDetector;
    let tr = LowercasingOffsetDetector(StubMarkerDetector::default());
    for case in &fixture.trailing_and_turkish_cases {
        let detector: &dyn EntityDetector = match case.detector.as_str() {
            "trailing_period" => &tp,
            "lowercasing_stub" => &tr,
            other => panic!("unknown detector {other}"),
        };
        let res = redact(&case.input, detector, &RedactOptions::default()).unwrap();
        assert_eq!(res.text, case.expected_text, "case {}", case.name);
        assert_eq!(
            res.redacted_spans, case.expected_redacted_spans,
            "case {} spans",
            case.name
        );
        assert_eq!(
            res.placeholder_counts, case.expected_placeholder_counts,
            "case {} counts",
            case.name
        );
        assert_eq!(
            res.counters, case.expected_counters,
            "case {} counters",
            case.name
        );
    }
}

#[test]
fn batched_inference_runs_across_multiple_chunks() {
    let detector = BatchedCountingDetector::new();
    let text = format!(
        "{}Send ACCT998877.",
        "Meeting discussion item without secrets. ".repeat(45)
    );
    let res = redact(&text, &detector, &RedactOptions::default()).unwrap();
    let sizes = detector.batch_sizes.lock().unwrap();
    assert_eq!(sizes.len(), 1);
    assert!(sizes[0] > 1);
    assert!(res.text.contains("[ACCOUNT_1]"));
    assert!(!res.text.contains("ACCT998877"));
}

#[test]
fn dense_token_binary_search_snaps_to_word_boundaries() {
    let mut words = vec!["alpha"; 300];
    words[160] = "ACCT998877";
    let text = words.join(" ");
    let detector = DenseTokenDetector(StubMarkerDetector::default());
    let res = redact(&text, &detector, &RedactOptions::default()).unwrap();
    assert_eq!(res.text.matches("[ACCOUNT_1]").count(), 1);
    assert!(!res.text.contains("ACCT998877"));
}

#[test]
fn invalid_model_span_returns_error() {
    let err = redact("Signed by J", &BadSpanDetector, &RedactOptions::default()).unwrap_err();
    assert!(matches!(err, RedactionError::InvalidModelSpan));
}

#[test]
fn counter_seed_bounds_prevent_overflow() {
    let stub = StubMarkerDetector::default();
    let mut max_ok = BTreeMap::new();
    max_ok.insert("SECRET".to_owned(), MAX_COUNTER_SEED);
    let ok_res = redact(
        "api_key=sk-1234567890abcdef",
        &stub,
        &RedactOptions {
            counters: Some(max_ok),
            ..RedactOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        ok_res.text,
        format!("api_key=[SECRET_{}]", MAX_COUNTER_SEED + 1)
    );

    for bad_seed in [MAX_COUNTER_SEED + 1, usize::MAX] {
        let mut counters = BTreeMap::new();
        counters.insert("SECRET".to_owned(), bad_seed);
        let err = redact(
            "api_key=sk-1234567890abcdef",
            &stub,
            &RedactOptions {
                counters: Some(counters),
                ..RedactOptions::default()
            },
        )
        .unwrap_err();
        assert!(
            matches!(err, RedactionError::InvalidInput(_)),
            "bad seed {bad_seed} should fail validation"
        );
    }
}

#[test]
fn placeholder_mappings_are_omitted_by_default() {
    let opts: RedactOptions = serde_json::from_str("{}").unwrap();
    assert!(!opts.include_mappings);
    let text = "api_key=sk-live-9f8a2c4e1b7d";
    let result = redact(text, &RulesOnlyDetector, &opts).unwrap();
    let batch = redact_batch(&[text.to_owned()], &RulesOnlyDetector, &opts).unwrap();
    assert_eq!(result.text, "api_key=[SECRET_1]");
    assert_eq!(batch.texts, [result.text.as_str()]);
    assert!(result.mappings.is_empty());
    assert!(batch.mappings.is_empty());
    assert!(
        serde_json::to_value(result)
            .unwrap()
            .get("mappings")
            .is_none()
    );
    assert!(
        serde_json::to_value(batch)
            .unwrap()
            .get("mappings")
            .is_none()
    );
}

#[test]
fn placeholder_mappings_restore_original_text_and_ai_reply() {
    let primary = "DE89 3704 0044 0532 0130 00";
    let backup = "GB29 NWBK 6016 1331 9268 19";
    let live_key = "sk-live-9f8a2c4e1b7d";
    let test_key = "sk-test-4c7e1a2b9f0d";
    let text = format!("{primary}\n{backup}\n{primary}\napi_key={live_key}\napi_key={test_key}");
    let opts = RedactOptions {
        include_mappings: true,
        ..RedactOptions::default()
    };
    let result = redact(&text, &RulesOnlyDetector, &opts).unwrap();
    assert_eq!(
        result.text,
        "[ACCOUNT_1]\n[ACCOUNT_2]\n[ACCOUNT_1]\napi_key=[SECRET_1]\napi_key=[SECRET_2]"
    );
    assert_eq!(
        result.mappings,
        BTreeMap::from([
            ("[ACCOUNT_1]".to_owned(), primary.to_owned()),
            ("[ACCOUNT_2]".to_owned(), backup.to_owned()),
            ("[SECRET_1]".to_owned(), live_key.to_owned()),
            ("[SECRET_2]".to_owned(), test_key.to_owned()),
        ])
    );
    assert_eq!(restore(&result.text, &result.mappings), text);
    assert_eq!(
        restore(
            "Verify [ACCOUNT_1] and [ACCOUNT_2]. Rotate [SECRET_1] and [SECRET_2].",
            &result.mappings,
        ),
        format!("Verify {primary} and {backup}. Rotate {live_key} and {test_key}.")
    );

    let batch = redact_batch(
        &[primary.to_owned(), "DE89370400440532013000".to_owned()],
        &RulesOnlyDetector,
        &opts,
    )
    .unwrap();
    assert_eq!(batch.texts, ["[ACCOUNT_1]", "[ACCOUNT_1]"]);
    assert_eq!(
        batch.mappings,
        BTreeMap::from([("[ACCOUNT_1]".to_owned(), primary.to_owned())])
    );
}

#[test]
fn restore_never_expands_tokens_inside_inserted_values() {
    let text = "Référence[SECRET_1] and api_key=sk-live-9f8a2c4e1b7d";
    let opts = RedactOptions {
        identities: Some(vec!["Référence[SECRET_1]".to_owned()]),
        include_mappings: true,
        ..RedactOptions::default()
    };
    let result = redact(text, &RulesOnlyDetector, &opts).unwrap();
    assert_eq!(result.text, "[REDACTED_1] and api_key=[SECRET_2]");
    assert_eq!(restore(&result.text, &result.mappings), text);
    assert_eq!(
        restore("«[UNKNOWN]» [[REDACTED_1]] [unfinished", &result.mappings),
        "«[UNKNOWN]» [Référence[SECRET_1]] [unfinished"
    );

    let manual = BTreeMap::from([
        ("[REDACTED_1]".to_owned(), "Référence[SECRET_1]".to_owned()),
        ("[SECRET_1]".to_owned(), "sk-live-9f8a2c4e1b7d".to_owned()),
    ]);
    assert_eq!(
        restore("[REDACTED_1] and [SECRET_1]", &manual),
        "Référence[SECRET_1] and sk-live-9f8a2c4e1b7d"
    );
}

fn take_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

#[test]
fn gliner_chunking_bounds_subwords_and_maps_collapsed_offsets() {
    let dots_unit = format!("Section 2.1 Overview {} 42\n", ".".repeat(80));
    let dots_32k = take_chars(
        &format!(
            "{}My SSN is 123-45-6789 and IBAN DE89370400440532013000 and ACCT998877.\n",
            dots_unit.repeat(300)
        ),
        32_233,
    );
    let dashes_unit = format!("{}\n", "-".repeat(79));
    let dashes_32k = take_chars(
        &format!(
            "{}Password: SuperSecret99! ACCT998877\n",
            dashes_unit.repeat(400)
        ),
        32_233,
    );
    let csv_32k = take_chars(&"12,34,56,78,90,11,22,33,44,55,\n".repeat(1100), 32_233);
    let url_unit = format!("https://example.com/{} ", "a1b2c3d4".repeat(120));
    let url_32k = take_chars(&format!("{}ACCT998877 ", url_unit.repeat(32)), 32_233);
    let long_word = format!("{} ACCT998877", "a".repeat(5000));
    let mixed_punct = format!("{} ACCT998877", ".-".repeat(2000));

    let stress_cases = [
        ("dots_32k", dots_32k, "DE89370400440532013000"),
        ("dashes_32k", dashes_32k, "SuperSecret99!"),
        ("csv_32k", csv_32k, ""),
        ("url_32k", url_32k, ""),
        ("long_word", long_word, ""),
        ("mixed_punct", mixed_punct, ""),
    ];

    for (name, sample, secret) in stress_cases {
        let detector = GlinerStyleDetector::new(2);
        let res = redact(&sample, &detector, &RedactOptions::default()).unwrap();
        let st = detector.stats.lock().unwrap();
        assert!(
            st.max_subwords <= MAX_CHUNK_TOKENS + 2,
            "{name} exceeded chunk subword budget: {}",
            st.max_subwords
        );
        assert!(
            st.max_word_len <= MAX_CHUNK_CHARS,
            "{name} tokenized oversized word: {}",
            st.max_word_len
        );
        assert!(
            st.max_splitter_len <= MAX_CHUNK_CHARS,
            "{name} passed unbounded text to splitter: {}",
            st.max_splitter_len
        );
        if !secret.is_empty() {
            assert!(!res.text.contains(secret), "{name} leaked secret");
        }
        if sample.contains("ACCT998877") {
            assert!(!res.text.contains("ACCT998877"), "{name} missed marker");
            assert!(
                res.text.contains("[ACCOUNT_1]"),
                "{name} missing placeholder"
            );
        }
        if name == "url_32k" {
            assert!(
                st.chunk_count <= 135,
                "url_32k produced decaying tail chunks: {}",
                st.chunk_count
            );
        }
    }

    let compressible = format!("hello {} ACCT998877", "a".repeat(5000));
    let comp_detector = GlinerStyleDetector::new(8);
    let comp_res = redact(&compressible, &comp_detector, &RedactOptions::default()).unwrap();
    assert!(comp_res.text.contains("[ACCOUNT_1]"));
    assert!(comp_detector.stats.lock().unwrap().chunk_count <= 6);

    let adjacent = "....---- ACCT998877 ====end";
    let adj_detector = GlinerStyleDetector::new(2);
    let adj_res = redact(adjacent, &adj_detector, &RedactOptions::default()).unwrap();
    assert_eq!(adj_res.text, "....---- [ACCOUNT_1] ====end");

    let turkish = format!(
        "İSTANBUL {} ACCT998877 {} sonrası.",
        ".".repeat(50),
        "-".repeat(40)
    );
    let tr_detector = GlinerStyleDetector::new(2);
    let tr_res = redact(&turkish, &tr_detector, &RedactOptions::default()).unwrap();
    assert_eq!(
        tr_res.text,
        format!(
            "İSTANBUL {} [ACCOUNT_1] {} sonrası.",
            ".".repeat(50),
            "-".repeat(40)
        )
    );

    let single_detector = GlinerStyleDetector::new(2);
    redact("hello\n", &single_detector, &RedactOptions::default()).unwrap();
    assert_eq!(single_detector.stats.lock().unwrap().chunk_count, 1);
}

#[test]
fn opt_in_mappings_avoid_literal_placeholder_collisions() {
    let input = "Old [CARD_1] and new cvv=123.";
    let disabled = redact(input, &RulesOnlyDetector, &RedactOptions::default()).unwrap();
    assert_eq!(disabled.text, "Old [CARD_1] and new cvv=[CARD_1].");

    let opts = RedactOptions {
        include_mappings: true,
        ..RedactOptions::default()
    };
    let single = redact(input, &RulesOnlyDetector, &opts).unwrap();
    assert_eq!(single.text, "Old [CARD_1] and new cvv=[CARD_2].");
    assert!(!single.mappings.contains_key("[CARD_1]"));
    assert_eq!(single.mappings["[CARD_2]"], "123");
    assert_eq!(restore(&single.text, &single.mappings), input);

    let batch_inputs = vec!["cvv=123".to_owned(), "keep literal [CARD_1]".to_owned()];
    let batch = redact_batch(&batch_inputs, &RulesOnlyDetector, &opts).unwrap();
    assert_eq!(batch.texts, vec!["cvv=[CARD_2]", "keep literal [CARD_1]"]);
    assert_eq!(restore(&batch.texts[0], &batch.mappings), batch_inputs[0]);
    assert_eq!(restore(&batch.texts[1], &batch.mappings), batch_inputs[1]);
}

#[test]
fn restore_handles_empty_maps_and_nested_or_unclosed_brackets() {
    let empty = BTreeMap::new();
    assert_eq!(restore("Keep [CARD_1]", &empty), "Keep [CARD_1]");

    let mappings = BTreeMap::from([("[CARD_1]".to_owned(), "4242".to_owned())]);
    assert_eq!(restore("[[CARD_1]]", &mappings), "[4242]");
    assert_eq!(restore("[open [CARD_1]", &mappings), "[open 4242");
    assert_eq!(restore("unclosed [CARD_1", &mappings), "unclosed [CARD_1");
}

#[test]
fn long_pay_lines_mask_every_amount() {
    for filler in [
        "123 ",
        "12 12 ",
        "1'",
        "Dana 2026-11-20 09:00-17:30 room 12, ",
    ] {
        let input = format!(
            "payroll {}x her salary is $180,000",
            filler.repeat(120_000 / filler.len())
        );
        let result = redact(&input, &RulesOnlyDetector, &RedactOptions::default()).unwrap();
        assert!(!result.text.contains("180"), "{filler}");
    }
}

#[test]
fn pay_sentences_mask_only_the_amount_and_restore_exactly() {
    let options = RedactOptions {
        include_mappings: true,
        ..Default::default()
    };
    for (input, expected) in [
        (
            "Annual salary is $180,000. Ship on Tuesday.",
            "Annual salary is [FINANCIAL_NOTE_1]. Ship on Tuesday.",
        ),
        (
            "Raise her salary from 90k to 105k USD in 2026",
            "Raise her salary from [FINANCIAL_NOTE_1] to [FINANCIAL_NOTE_2] in 2026",
        ),
        ("He earns 250k base", "He earns [FINANCIAL_NOTE_1] base"),
        (
            "Her total comp is 400k",
            "Her total comp is [FINANCIAL_NOTE_1]",
        ),
        ("Maaşı 90.000 TL oldu", "Maaşı [FINANCIAL_NOTE_1] oldu"),
        ("Maaş 90 bin TL", "Maaş [FINANCIAL_NOTE_1]"),
        (
            "Son salaire est de 45 000 €",
            "Son salaire est de [FINANCIAL_NOTE_1]",
        ),
        ("الراتب ٩٠٠٠ ريال", "الراتب [FINANCIAL_NOTE_1]"),
        (
            "Salary $180,000/year, 90.000/ay or $45/hr",
            "Salary [FINANCIAL_NOTE_1]/year, [FINANCIAL_NOTE_2]/ay or [FINANCIAL_NOTE_3]/hr",
        ),
        (
            "Her salary is $180,000: signed",
            "Her salary is [FINANCIAL_NOTE_1]: signed",
        ),
        (
            "Salary range 120,000-150,000",
            "Salary range [FINANCIAL_NOTE_1]-[FINANCIAL_NOTE_2]",
        ),
        (
            "Salary 120-150k or 120000-150000 USD",
            "Salary [FINANCIAL_NOTE_1]-[FINANCIAL_NOTE_2] or [FINANCIAL_NOTE_3]-[FINANCIAL_NOTE_4]",
        ),
        (
            "Salary range $120,000 - $150,000",
            "Salary range [FINANCIAL_NOTE_1] - [FINANCIAL_NOTE_2]",
        ),
        (
            "Maaşı 90.000-100.000 TL arası",
            "Maaşı [FINANCIAL_NOTE_1]-[FINANCIAL_NOTE_2] arası",
        ),
        ("Maaşı 90.000TL", "Maaşı [FINANCIAL_NOTE_1]"),
        (
            "Salary USD180,000 or 180000USD",
            "Salary [FINANCIAL_NOTE_1] or [FINANCIAL_NOTE_2]",
        ),
        ("MAAŞI 90 BİN LİRA", "MAAŞI [FINANCIAL_NOTE_1]"),
        (
            "Maaşı 90 bine çıktı, 95 bin liraya da çıkar",
            "Maaşı [FINANCIAL_NOTE_1] çıktı, [FINANCIAL_NOTE_2] da çıkar",
        ),
        (
            "Salary 120 to 150k",
            "Salary [FINANCIAL_NOTE_1] to [FINANCIAL_NOTE_2]",
        ),
        (
            "Maaşı 3 milyon liradan 4 milyona",
            "Maaşı [FINANCIAL_NOTE_1] [FINANCIAL_NOTE_2]",
        ),
        ("Salary 90 000", "Salary [FINANCIAL_NOTE_1]"),
        (
            "My salary went from 90K to 91k and back to 90k",
            "My salary went from [FINANCIAL_NOTE_1] to [FINANCIAL_NOTE_2] and back to [FINANCIAL_NOTE_3]",
        ),
        (
            "He earns 250K, she earns 250k, both 250k",
            "He earns [FINANCIAL_NOTE_1], she earns [FINANCIAL_NOTE_2], both [FINANCIAL_NOTE_2]",
        ),
        (
            "الراتب ٩٠٠٠ ريال ثم 9000 ريال",
            "الراتب [FINANCIAL_NOTE_1] ثم [FINANCIAL_NOTE_2]",
        ),
        (
            "Salario entre 30 y 40 mil euros, o 800 pesos",
            "Salario entre [FINANCIAL_NOTE_1] y [FINANCIAL_NOTE_2], o [FINANCIAL_NOTE_3]",
        ),
        (
            "Le salaire est de 1,2 millions",
            "Le salaire est de [FINANCIAL_NOTE_1]",
        ),
        ("الراتب 9 آلاف ريال", "الراتب [FINANCIAL_NOTE_1]"),
        (
            "Salary rose in 2025 to 150k",
            "Salary rose in 2025 to [FINANCIAL_NOTE_1]",
        ),
        (
            "Salary is 2000 a month, or 45 an hour",
            "Salary is [FINANCIAL_NOTE_1] a month, or [FINANCIAL_NOTE_2] an hour",
        ),
        (
            "Salary 90000,95000 or 180,000/40,000",
            "Salary [FINANCIAL_NOTE_1] or [FINANCIAL_NOTE_2]/[FINANCIAL_NOTE_3]",
        ),
        (
            "Payslip total 845.20, tax 1900.50",
            "Payslip total [FINANCIAL_NOTE_1], tax [FINANCIAL_NOTE_2]",
        ),
        (
            "Salary 95'000 or ٤٥٬٠٠٠",
            "Salary [FINANCIAL_NOTE_1] or [FINANCIAL_NOTE_2]",
        ),
        (
            "Payslip Jan 2026 $45, Feb 2026 USD 95",
            "Payslip Jan 2026 [FINANCIAL_NOTE_1], Feb 2026 [FINANCIAL_NOTE_2]",
        ),
        (
            "Hourly wage 12.50/13.50 USD",
            "Hourly wage [FINANCIAL_NOTE_1]/[FINANCIAL_NOTE_2]",
        ),
        (
            "Salary JPY4,500,000 or _120,000_",
            "Salary JPY[FINANCIAL_NOTE_1] or _[FINANCIAL_NOTE_2]_",
        ),
        (
            "Salary 45kUSD or 2000-3000 USD",
            "Salary [FINANCIAL_NOTE_1] or [FINANCIAL_NOTE_2]-[FINANCIAL_NOTE_3]",
        ),
        ("Payroll card 4242 4242 4242 4242", "Payroll card [CARD_1]"),
        (
            "Salary paid to IBAN DE89 3704 0044 0532 0130 00",
            "Salary paid to IBAN [ACCOUNT_1]",
        ),
        (
            "Annual salary $5,000, SSN 123-45-6789",
            "Annual salary [FINANCIAL_NOTE_1], SSN [GOV_ID_1]",
        ),
    ] {
        let result = redact(input, &RulesOnlyDetector, &options).unwrap();
        assert_eq!(result.text, expected);
        assert_eq!(restore(&result.text, &result.mappings), input);
    }
    for input in [
        "Salary discussion moved to Friday",
        "Her salary is too low",
        "Salary review on 2026-11-20 at 15:00 for 12 engineers",
        "Review W-2 and Form 1099 handling in 2026",
        "Tax return due April 15, 2026",
        "My bank statement is missing",
        "Payroll integration v2.14.3 ships in 3 weeks",
        "Payroll in 2026 try again, see #48213 and https://example.test/pull/48213",
        "Payroll runs 12.05.2026, 2026/05/12 and 05/12/2026 from 9:00-17:30",
    ] {
        assert_eq!(
            redact(input, &RulesOnlyDetector, &options).unwrap().text,
            input
        );
    }
}
