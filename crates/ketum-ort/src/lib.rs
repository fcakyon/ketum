pub mod gliner2;
pub mod manifest;
pub mod session;

pub use gliner2::{
    EncodedSample, argmax_count, build_entity_schema_tokens, decode_entity_spans,
    encode_chunk_with_tokenizer, normalize_text, pool_word_embeddings,
};
pub use manifest::{
    DecodingSpec, OnnxFileSpec, OnnxManifest, OrtError, SchemaSpec, TensorSpec, TokenPooling,
    TokenizerSpec, VariantSpec,
};
pub use session::{
    Gliner2Backend, Gliner2Detector, HfPieceTokenizer, OrtBackend, OrtDetector, PieceTokenizer,
};

#[cfg(test)]
mod tests {
    use ketum_core::{EntityDetector, RedactOptions, redact};
    use ndarray::{Array2, Array3, ArrayView2, arr2};

    use super::*;

    struct MockTokenizer;

    impl PieceTokenizer for MockTokenizer {
        fn tokenize_piece(&self, piece: &str) -> Result<Vec<u32>, OrtError> {
            let id = match piece {
                "[P]" => 1,
                "[E]" => 2,
                "[SEP_TEXT]" => 3,
                "ACCT998877" | "acct998877" => 10,
                "send" => 11,
                "now" => 12,
                "fatih" => 13,
                _ => 20,
            };
            if piece == "acct998877" {
                Ok(vec![10, 10])
            } else {
                Ok(vec![id])
            }
        }
    }

    struct MockGliner2Backend {
        target_label_idx: usize,
        zero_count: bool,
    }

    impl Gliner2Backend for MockGliner2Backend {
        fn encode(
            &self,
            input_ids: &Array2<i64>,
            _attention_mask: &Array2<i64>,
            _shrink_arena: bool,
        ) -> Result<Array3<f32>, OrtError> {
            let (batch, seq) = input_ids.dim();
            let mut out = Array3::<f32>::zeros((batch, seq, 2));
            for b in 0..batch {
                let mut e_seen = 0usize;
                for s in 0..seq {
                    let tid = input_ids[[b, s]];
                    if tid == 2 {
                        if e_seen == self.target_label_idx {
                            out[[b, s, 0]] = 5.0;
                        } else {
                            out[[b, s, 1]] = 5.0;
                        }
                        e_seen += 1;
                    } else if tid == 10 {
                        out[[b, s, 0]] = 5.0;
                        out[[b, s, 1]] = -5.0;
                    }
                }
            }
            Ok(out)
        }

        fn run_span_head(
            &self,
            word_embs: ArrayView2<'_, f32>,
            _p_emb: ArrayView2<'_, f32>,
            e_embs: ArrayView2<'_, f32>,
            _shrink_arena: bool,
        ) -> Result<(Array3<f32>, Array2<f32>), OrtError> {
            let num_words = word_embs.nrows();
            let num_labels = e_embs.nrows();
            let mut scores = Array3::<f32>::zeros((num_labels, num_words, 4));
            for p in 0..num_labels {
                for w in 0..num_words {
                    let dot =
                        word_embs[[w, 0]] * e_embs[[p, 0]] + word_embs[[w, 1]] * e_embs[[p, 1]];
                    scores[[p, w, 0]] = 1.0 / (1.0 + (-dot).exp());
                }
            }
            let mut count_logits = Array2::<f32>::zeros((1, 20));
            if self.zero_count {
                count_logits[[0, 0]] = 1.0;
            } else {
                count_logits[[0, 1]] = 1.0;
            }
            Ok((scores, count_logits))
        }
    }

    fn sample_manifest_json() -> &'static str {
        r#"{
            "format_version": 1,
            "model_id": "fastino/gliner2-privacy-filter-PII-multi",
            "model_revision": "1cb4166094dc58fa8d836429f060d6c95f62b495",
            "architecture": "gliner2_flat_entities",
            "hidden_size": 768,
            "max_width": 4,
            "default_variant": "fp32",
            "tokenizer": {
                "file": "tokenizer.json",
                "pad_token_id": 0,
                "lowercase_before_split": true,
                "append_trailing_period_if_not_in": [".", "!", "?"],
                "empty_text_replacement": ".",
                "word_subword_pooling": "first"
            },
            "variants": {
                "fp32": {
                    "encoder": { "file": "encoder.onnx", "sha256": "028bad1d408fa931cc6b70900224aca01d4e536c9eb354099f9b6d28d89f4a95" },
                    "span_head": { "file": "span_head.onnx", "sha256": "2559d451fa12c6a7a25a95b24c183495652e8f2bfcd090bebc89b57fec237020" }
                },
                "int8": {
                    "encoder": { "file": "encoder_int8.onnx", "sha256": "6a8368a05d4227c57ad428c94b563e9ddb63bb1f750d118d2c61a97cf0d4a686" },
                    "span_head": { "file": "span_head_int8.onnx", "sha256": "b82b1e9c3fa9640a5ae06870472ec66c8fd09f58ef553122a0c25ebd31ce96d0" }
                }
            }
        }"#
    }

    #[test]
    fn manifest_parses_step1_schema_and_resolves_variant_aliases() {
        let parsed = OnnxManifest::from_json(sample_manifest_json()).unwrap();
        assert_eq!(parsed.schema.labels.len(), 11);
        assert_eq!(parsed.max_width, 4);
        assert_eq!(parsed.tokenizer.word_subword_pooling, TokenPooling::First);
        assert_eq!(parsed.resolve_variant(None).unwrap().0, "fp32");
        assert_eq!(parsed.resolve_variant(Some("auto")).unwrap().0, "fp32");
        assert_eq!(parsed.resolve_variant(Some("float32")).unwrap().0, "fp32");
        assert_eq!(parsed.resolve_variant(Some("bf16")).unwrap().0, "fp32");
        assert_eq!(parsed.resolve_variant(Some("bfloat16")).unwrap().0, "fp32");
        assert_eq!(parsed.resolve_variant(Some("qint8")).unwrap().0, "int8");
        assert!(parsed.resolve_variant(Some("fp16")).is_err());

        let fp32_rev = parsed.runtime_revision("fp32");
        let int8_rev = parsed.runtime_revision("int8");
        assert_eq!(
            fp32_rev,
            "1cb4166094dc58fa8d836429f060d6c95f62b495:onnx-fp32-028bad1d-2559d451"
        );
        assert_eq!(
            int8_rev,
            "1cb4166094dc58fa8d836429f060d6c95f62b495:onnx-int8-6a8368a0-b82b1e9c"
        );
        assert_ne!(fp32_rev, int8_rev);

        for bad in [
            r#"{"format_version":2,"variants":{"fp32":{"encoder":{"file":"e.onnx"},"span_head":{"file":"s.onnx"}}}}"#,
            r#"{"format_version":1,"schema":{"labels":[]},"variants":{"fp32":{"encoder":{"file":"e.onnx"},"span_head":{"file":"s.onnx"}}}}"#,
            r#"{"format_version":1,"max_width":0,"variants":{"fp32":{"encoder":{"file":"e.onnx"},"span_head":{"file":"s.onnx"}}}}"#,
            r#"{"format_version":1,"decoding":{"default_threshold":1.0},"variants":{"fp32":{"encoder":{"file":"e.onnx"},"span_head":{"file":"s.onnx"}}}}"#,
            r#"{"format_version":1,"variants":{}}"#,
            r#"{"format_version":1,"variants":{"fp32":{"encoder":{"file":""},"span_head":{"file":"s.onnx"}}}}"#,
        ] {
            assert!(OnnxManifest::from_json(bad).is_err(), "should fail: {bad}");
        }
    }

    #[test]
    fn word_pooling_extracts_first_subword_position() {
        let hidden = arr2(&[[1.0, 2.0], [3.0, 6.0], [9.0, 0.0]]);
        let first = pool_word_embeddings(hidden.view(), &[0, 2], TokenPooling::First).unwrap();
        assert_eq!(first, arr2(&[[1.0, 2.0], [9.0, 0.0]]));
        assert!(pool_word_embeddings(hidden.view(), &[3], TokenPooling::First).is_err());
    }

    #[test]
    fn schema_encoding_normalization_and_repeated_span_decoding() {
        let tok = TokenizerSpec::default();
        assert_eq!(normalize_text("", &tok), ".");
        assert_eq!(normalize_text("hello", &tok), "hello.");
        assert_eq!(normalize_text("hello?", &tok), "hello?");

        let labels = ["iban", "bank_account"];
        let schema = SchemaSpec {
            labels: labels.iter().map(|s| (*s).to_owned()).collect(),
            ..SchemaSpec::default()
        };
        let sample =
            encode_chunk_with_tokenizer("ACCT998877 and ACCT998877", &labels, &schema, &tok, |p| {
                MockTokenizer.tokenize_piece(p)
            })
            .unwrap();
        assert_eq!(sample.p_token_pos, 1);
        assert_eq!(sample.e_token_positions.len(), 2);
        assert_eq!(sample.word_first_positions.len(), 4);

        let mut scores = Array3::<f32>::zeros((2, 4, 2));
        scores[[1, 0, 0]] = 0.9;
        scores[[1, 2, 0]] = 0.8;
        let spans = decode_entity_spans(
            &sample.normalized_text,
            &labels,
            scores.view(),
            &[0.0, 1.0],
            &sample.word_char_spans,
            0.5,
            2,
        )
        .unwrap();
        // Every non-overlapping occurrence is emitted so ketum-core reuses placeholders.
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].label, "bank_account");
        assert_eq!((spans[0].start, spans[0].end), (0, 10));
        assert_eq!(spans[1].label, "bank_account");
        assert_eq!((spans[1].start, spans[1].end), (15, 25));

        let gated = decode_entity_spans(
            &sample.normalized_text,
            &labels,
            scores.view(),
            &[1.0, 0.0],
            &sample.word_char_spans,
            0.5,
            2,
        )
        .unwrap();
        assert!(gated.is_empty());
    }

    #[test]
    fn incompatible_span_head_shapes_and_logits_fail_closed() {
        let tok = TokenizerSpec::default();
        let labels = ["iban", "bank_account"];
        let schema = SchemaSpec {
            labels: labels.iter().map(|s| (*s).to_owned()).collect(),
            ..SchemaSpec::default()
        };
        let sample =
            encode_chunk_with_tokenizer("ACCT998877 and ACCT998877", &labels, &schema, &tok, |p| {
                MockTokenizer.tokenize_piece(p)
            })
            .unwrap();

        for bad_shape in [(1, 4, 2), (2, 3, 2), (2, 4, 1)] {
            let bad_scores = Array3::<f32>::zeros(bad_shape);
            let err = decode_entity_spans(
                &sample.normalized_text,
                &labels,
                bad_scores.view(),
                &[1.0, 0.0],
                &sample.word_char_spans,
                0.5,
                2,
            )
            .unwrap_err();
            assert!(matches!(err, OrtError::Shape(_)), "shape {bad_shape:?}");
        }

        let valid_scores = Array3::<f32>::zeros((2, 4, 2));
        for bad_logits in [&[][..], &[f32::NAN, 0.0][..], &[0.0, f32::INFINITY][..]] {
            let err = decode_entity_spans(
                &sample.normalized_text,
                &labels,
                valid_scores.view(),
                bad_logits,
                &sample.word_char_spans,
                0.5,
                2,
            )
            .unwrap_err();
            assert!(matches!(err, OrtError::Shape(_)));
        }

        struct BadShapeBackend;
        impl Gliner2Backend for BadShapeBackend {
            fn encode(
                &self,
                input_ids: &Array2<i64>,
                _attention_mask: &Array2<i64>,
                _shrink_arena: bool,
            ) -> Result<Array3<f32>, OrtError> {
                Ok(Array3::<f32>::zeros((
                    input_ids.nrows(),
                    input_ids.ncols(),
                    2,
                )))
            }

            fn run_span_head(
                &self,
                word_embs: ArrayView2<'_, f32>,
                _p_emb: ArrayView2<'_, f32>,
                e_embs: ArrayView2<'_, f32>,
                _shrink_arena: bool,
            ) -> Result<(Array3<f32>, Array2<f32>), OrtError> {
                let mut count_logits = Array2::<f32>::zeros((1, 20));
                count_logits[[0, 1]] = 1.0;
                Ok((
                    Array3::<f32>::zeros((e_embs.nrows() - 1, word_embs.nrows(), 4)),
                    count_logits,
                ))
            }
        }

        let manifest = OnnxManifest::from_json(sample_manifest_json()).unwrap();
        let detector = Gliner2Detector::new(manifest, BadShapeBackend, MockTokenizer).unwrap();
        let err = redact(
            "Fatih send ACCT998877",
            &detector,
            &RedactOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            ketum_core::RedactionError::DetectorFailure(_)
        ));
    }

    #[test]
    fn mock_gliner2_backend_runs_end_to_end_through_ketum_core() {
        let manifest = OnnxManifest::from_json(sample_manifest_json()).unwrap();
        let bank_idx = manifest
            .schema
            .labels
            .iter()
            .position(|l| l == "bank_account")
            .unwrap();

        let detector = Gliner2Detector::new(
            manifest.clone(),
            MockGliner2Backend {
                target_label_idx: bank_idx,
                zero_count: false,
            },
            MockTokenizer,
        )
        .unwrap();
        let res = redact(
            "Fatih send ACCT998877 and ACCT998877 now",
            &detector,
            &RedactOptions::default(),
        )
        .unwrap();
        assert_eq!(res.text, "Fatih send [ACCOUNT_1] and [ACCOUNT_1] now");

        let zero = Gliner2Detector::new(
            manifest,
            MockGliner2Backend {
                target_label_idx: bank_idx,
                zero_count: true,
            },
            MockTokenizer,
        )
        .unwrap();
        let zero_res = redact(
            "Fatih send ACCT998877 now",
            &zero,
            &RedactOptions::default(),
        )
        .unwrap();
        assert_eq!(zero_res.text, "Fatih send ACCT998877 now");
    }

    #[test]
    fn length_sorted_multi_batch_preserves_order_and_caches_tokens() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        struct CountingTokenizer(Arc<AtomicUsize>);
        impl PieceTokenizer for CountingTokenizer {
            fn tokenize_piece(&self, piece: &str) -> Result<Vec<u32>, OrtError> {
                if matches!(piece, "send" | "now" | "acct998877") {
                    self.0.fetch_add(1, Ordering::Relaxed);
                }
                MockTokenizer.tokenize_piece(piece)
            }
        }

        struct RecordingBackend {
            inner: MockGliner2Backend,
            batch_dims: Arc<Mutex<Vec<(usize, usize)>>>,
        }
        impl Gliner2Backend for RecordingBackend {
            fn encode(
                &self,
                input_ids: &Array2<i64>,
                attention_mask: &Array2<i64>,
                shrink_arena: bool,
            ) -> Result<Array3<f32>, OrtError> {
                self.batch_dims.lock().unwrap().push(input_ids.dim());
                self.inner.encode(input_ids, attention_mask, shrink_arena)
            }

            fn run_span_head(
                &self,
                word_embs: ArrayView2<'_, f32>,
                p_emb: ArrayView2<'_, f32>,
                e_embs: ArrayView2<'_, f32>,
                shrink_arena: bool,
            ) -> Result<(Array3<f32>, Array2<f32>), OrtError> {
                self.inner
                    .run_span_head(word_embs, p_emb, e_embs, shrink_arena)
            }
        }

        let manifest = OnnxManifest::from_json(sample_manifest_json()).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let batch_dims = Arc::new(Mutex::new(Vec::new()));
        let detector = Gliner2Detector::new(
            manifest,
            RecordingBackend {
                inner: MockGliner2Backend {
                    target_label_idx: 0,
                    zero_count: false,
                },
                batch_dims: Arc::clone(&batch_dims),
            },
            CountingTokenizer(Arc::clone(&calls)),
        )
        .unwrap();

        let padded_short = format!("send{}", " ".repeat(200));
        let chunks: Vec<String> = vec![
            "send ACCT998877".to_owned(),
            "send now now now now now now now now".to_owned(),
            padded_short,
            "send now ACCT998877 now now now".to_owned(),
            "send now now".to_owned(),
            "send now now now now".to_owned(),
            "send now now now now now".to_owned(),
            "send now now now now now now".to_owned(),
            "send now now now now now now now".to_owned(),
            "ACCT998877".to_owned(),
        ];
        let labels = ["bank_account"];
        let out = detector.detect_batch(&chunks, &labels, 0.75).unwrap();
        assert_eq!(out.len(), chunks.len());
        assert_eq!(out[0].len(), 1);
        assert_eq!((out[0][0].start, out[0][0].end), (5, 15));
        assert!(out[1].is_empty());
        assert!(out[2].is_empty());
        assert_eq!(out[3].len(), 1);
        assert_eq!((out[3][0].start, out[3][0].end), (9, 19));
        assert_eq!(out[9].len(), 1);
        assert_eq!((out[9][0].start, out[9][0].end), (0, 10));
        // Each distinct input word should hit the tokenizer once across both batches.
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        let dims = batch_dims.lock().unwrap();
        assert_eq!(dims.len(), 2);
        assert_eq!(dims[0].0, 8);
        assert_eq!(dims[1].0, 2);
        assert!(dims[1].1 < dims[0].1);
    }
}
