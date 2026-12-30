use std::cmp::Reverse;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use ketum_core::{EntityDetector, INFERENCE_BATCH_SIZE, RawEntitySpan, RedactionError};
use ndarray::{Array2, Array3, ArrayView2, Axis};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{RunOptions, Session};
use ort::value::TensorRef;
use tokenizers::{EncodeOptions, Tokenizer};

use crate::gliner2::{
    EncodedSample, decode_entity_spans, encode_chunk_with_tokenizer, pool_word_embeddings,
};
use crate::manifest::{OnnxManifest, OrtError, VariantSpec};

const SHRINK_MIN_CHUNKS: usize = 6;

/// Return freed glibc heap pages to the OS after model load or ORT arena shrinkage.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn trim_allocator() {
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> std::ffi::c_int;
    }
    // SAFETY: glibc `malloc_trim(0)` is thread-safe and releases unused arena pages.
    unsafe {
        let _ = malloc_trim(0);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn trim_allocator() {}

/// Abstraction over ONNX tensor execution so GLiNER2 decoding stays testable without model files.
pub trait Gliner2Backend: Send + Sync {
    /// Run `encoder.onnx` over a padded batch `(B, S)` -> `(B, S, D)`.
    fn encode(
        &self,
        input_ids: &Array2<i64>,
        attention_mask: &Array2<i64>,
        shrink_arena: bool,
    ) -> Result<Array3<f32>, OrtError>;

    /// Run `span_head.onnx` returning `(span_scores[E, W, K], count_logits[1, C])`.
    fn run_span_head(
        &self,
        word_embs: ArrayView2<'_, f32>,
        p_emb: ArrayView2<'_, f32>,
        e_embs: ArrayView2<'_, f32>,
        shrink_arena: bool,
    ) -> Result<(Array3<f32>, Array2<f32>), OrtError>;

    /// Release backend-owned temporary memory after multi-chunk request buffers are dropped.
    fn after_request(&self) {}
}

/// Piece tokenizer callback decoupling `Gliner2Detector` from `tokenizers::Tokenizer` in unit tests.
pub trait PieceTokenizer: Send + Sync {
    fn tokenize_piece(&self, piece: &str) -> Result<Vec<u32>, OrtError>;
}

/// Hugging Face `tokenizers` implementation that prefers added-token ID lookup for schema markers.
pub struct HfPieceTokenizer {
    inner: Tokenizer,
}

impl HfPieceTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, OrtError> {
        let inner = tokenizers::from_file(path).map_err(|e| OrtError::Tokenizer(e.to_string()))?;
        Ok(Self { inner })
    }
}

impl PieceTokenizer for HfPieceTokenizer {
    fn tokenize_piece(&self, piece: &str) -> Result<Vec<u32>, OrtError> {
        let encodings = self
            .inner
            .encode(piece, &EncodeOptions::no_specials())
            .wait()
            .map_err(|e| OrtError::Tokenizer(e.to_string()))?;
        Ok(encodings
            .first()
            .map(|enc| enc.ids().to_vec())
            .unwrap_or_default())
    }
}

/// Native ONNX Runtime backend loaded from an `onnx_manifest.json` bundle.
pub struct OrtBackend {
    encoder: Mutex<Session>,
    span_head: Mutex<Session>,
    shrink_opts: RunOptions,
}

impl OrtBackend {
    /// Load `encoder` and `span_head` sessions for `variant` with CPU memory arena shrinkage support.
    pub fn load(dir: &Path, variant: &VariantSpec, threads: usize) -> Result<Self, OrtError> {
        let env = ort::init()
            .with_name("ketum")
            .build()
            .map_err(|e| OrtError::Runtime(e.to_string()))?;
        let encoder = load_session(&env, &dir.join(&variant.encoder.file), threads)?;
        let span_head = load_session(&env, &dir.join(&variant.span_head.file), threads)?;
        let mut shrink_opts = RunOptions::new().map_err(|e| OrtError::Runtime(e.to_string()))?;
        shrink_opts
            .set("memory.enable_memory_arena_shrinkage", "cpu:0")
            .map_err(|e| OrtError::Runtime(e.to_string()))?;
        Ok(Self {
            encoder: Mutex::new(encoder),
            span_head: Mutex::new(span_head),
            shrink_opts,
        })
    }
}

fn load_session(env: &Environment, path: &Path, threads: usize) -> Result<Session, OrtError> {
    if !path.is_file() {
        return Err(OrtError::InvalidManifest(format!(
            "missing ONNX artifact {}",
            path.display()
        )));
    }
    let mut builder = Session::builder(env)
        .map_err(|e| OrtError::Runtime(e.to_string()))?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| OrtError::Runtime(e.to_string()))?
        .with_approximate_gelu()
        .map_err(|e| OrtError::Runtime(e.to_string()))?
        .with_flush_to_zero()
        .map_err(|e| OrtError::Runtime(e.to_string()))?
        .with_intra_threads(threads.max(1))
        .map_err(|e| OrtError::Runtime(e.to_string()))?
        .with_inter_threads(1)
        .map_err(|e| OrtError::Runtime(e.to_string()))?
        .with_parallel_execution(false)
        .map_err(|e| OrtError::Runtime(e.to_string()))?
        .with_memory_pattern(true)
        .map_err(|e| OrtError::Runtime(e.to_string()))?;
    let session = builder
        .commit_from_file(path)
        .map_err(|e| OrtError::Runtime(e.to_string()))?;
    trim_allocator();
    Ok(session)
}

impl Gliner2Backend for OrtBackend {
    fn encode(
        &self,
        input_ids: &Array2<i64>,
        attention_mask: &Array2<i64>,
        shrink_arena: bool,
    ) -> Result<Array3<f32>, OrtError> {
        let ids_val =
            TensorRef::from_array_view(input_ids).map_err(|e| OrtError::Runtime(e.to_string()))?;
        let mask_val = TensorRef::from_array_view(attention_mask)
            .map_err(|e| OrtError::Runtime(e.to_string()))?;
        let inputs = ort::inputs![
            "input_ids" => ids_val,
            "attention_mask" => mask_val,
        ];
        let mut session = self
            .encoder
            .lock()
            .map_err(|_| OrtError::Runtime("encoder session mutex poisoned".to_owned()))?;
        let outputs = if shrink_arena {
            session.run_with_options(inputs, &self.shrink_opts)
        } else {
            session.run(inputs)
        }
        .map_err(|e| OrtError::Runtime(e.to_string()))?;
        let tensor = outputs.get("last_hidden_state").ok_or_else(|| {
            OrtError::Shape("encoder missing output 'last_hidden_state'".to_owned())
        })?;
        let view = tensor
            .try_extract_array::<f32>()
            .map_err(|e| OrtError::Runtime(e.to_string()))?;
        view.into_dimensionality::<ndarray::Ix3>()
            .map(|v| v.to_owned())
            .map_err(|e| OrtError::Shape(e.to_string()))
    }

    fn run_span_head(
        &self,
        word_embs: ArrayView2<'_, f32>,
        p_emb: ArrayView2<'_, f32>,
        e_embs: ArrayView2<'_, f32>,
        shrink_arena: bool,
    ) -> Result<(Array3<f32>, Array2<f32>), OrtError> {
        let w_layout = word_embs.as_standard_layout();
        let p_layout = p_emb.as_standard_layout();
        let e_layout = e_embs.as_standard_layout();
        let w_val =
            TensorRef::from_array_view(&w_layout).map_err(|e| OrtError::Runtime(e.to_string()))?;
        let p_val =
            TensorRef::from_array_view(&p_layout).map_err(|e| OrtError::Runtime(e.to_string()))?;
        let e_val =
            TensorRef::from_array_view(&e_layout).map_err(|e| OrtError::Runtime(e.to_string()))?;
        let inputs = ort::inputs![
            "word_embs" => w_val,
            "p_emb" => p_val,
            "e_embs" => e_val,
        ];
        let mut session = self
            .span_head
            .lock()
            .map_err(|_| OrtError::Runtime("span_head session mutex poisoned".to_owned()))?;
        let outputs = if shrink_arena {
            session.run_with_options(inputs, &self.shrink_opts)
        } else {
            session.run(inputs)
        }
        .map_err(|e| OrtError::Runtime(e.to_string()))?;
        let scores_tensor = outputs
            .get("span_scores")
            .ok_or_else(|| OrtError::Shape("span_head missing output 'span_scores'".to_owned()))?;
        let count_tensor = outputs
            .get("count_logits")
            .ok_or_else(|| OrtError::Shape("span_head missing output 'count_logits'".to_owned()))?;
        let scores = scores_tensor
            .try_extract_array::<f32>()
            .map_err(|e| OrtError::Runtime(e.to_string()))?
            .into_dimensionality::<ndarray::Ix3>()
            .map(|v| v.to_owned())
            .map_err(|e| OrtError::Shape(e.to_string()))?;
        let count_logits = count_tensor
            .try_extract_array::<f32>()
            .map_err(|e| OrtError::Runtime(e.to_string()))?
            .into_dimensionality::<ndarray::Ix2>()
            .map(|v| v.to_owned())
            .map_err(|e| OrtError::Shape(e.to_string()))?;
        Ok((scores, count_logits))
    }

    fn after_request(&self) {
        trim_allocator();
    }
}

/// Generic GLiNER2 flat entity detector parameterized over backend and tokenizer.
pub struct Gliner2Detector<B, T> {
    manifest: OnnxManifest,
    backend: B,
    tokenizer: T,
}

impl<B: Gliner2Backend, T: PieceTokenizer> Gliner2Detector<B, T> {
    pub fn new(manifest: OnnxManifest, backend: B, tokenizer: T) -> Result<Self, OrtError> {
        manifest.validate()?;
        Ok(Self {
            manifest,
            backend,
            tokenizer,
        })
    }

    fn run_batch(
        &self,
        encoded: &[EncodedSample],
        idx_slice: &[usize],
        labels: &[&str],
        threshold: f32,
        shrink_arena: bool,
    ) -> Result<Vec<Vec<RawEntitySpan>>, OrtError> {
        let batch_size = idx_slice.len();
        let max_seq = idx_slice
            .iter()
            .map(|&idx| encoded[idx].input_ids.len())
            .max()
            .unwrap_or(0);
        let mut input_ids =
            Array2::<i64>::from_elem((batch_size, max_seq), self.manifest.tokenizer.pad_token_id);
        let mut attention_mask = Array2::<i64>::zeros((batch_size, max_seq));
        for (row, &orig_idx) in idx_slice.iter().enumerate() {
            for (col, &id) in encoded[orig_idx].input_ids.iter().enumerate() {
                input_ids[[row, col]] = id;
                attention_mask[[row, col]] = 1;
            }
        }

        let hidden_batch = self
            .backend
            .encode(&input_ids, &attention_mask, shrink_arena)?;
        let (hidden_batch_size, hidden_seq_len, dim) = hidden_batch.dim();
        if hidden_batch_size != batch_size || hidden_seq_len != max_seq || dim == 0 {
            return Err(OrtError::Shape(format!(
                "encoder hidden shape ({hidden_batch_size}, {hidden_seq_len}, {dim}) does not match expected ({batch_size}, {max_seq}, >0)"
            )));
        }
        let mut all_spans = Vec::with_capacity(batch_size);

        for (row, &orig_idx) in idx_slice.iter().enumerate() {
            let sample = &encoded[orig_idx];
            if sample.word_first_positions.is_empty() {
                all_spans.push(Vec::new());
                continue;
            }
            let hidden = hidden_batch.index_axis(Axis(0), row);
            let word_embs = pool_word_embeddings(
                hidden,
                &sample.word_first_positions,
                self.manifest.tokenizer.word_subword_pooling,
            )?;
            let p_emb = pool_word_embeddings(
                hidden,
                &[sample.p_token_pos],
                self.manifest.tokenizer.word_subword_pooling,
            )?;
            let e_embs = pool_word_embeddings(
                hidden,
                &sample.e_token_positions,
                self.manifest.tokenizer.word_subword_pooling,
            )?;

            let head_shrink = shrink_arena && row == batch_size - 1;
            let (span_scores, count_logits) = self.backend.run_span_head(
                word_embs.view(),
                p_emb.view(),
                e_embs.view(),
                head_shrink,
            )?;
            if count_logits.nrows() != 1 || count_logits.ncols() == 0 {
                return Err(OrtError::Shape(format!(
                    "count_logits shape ({}, {}) does not match expected (1, >=1)",
                    count_logits.nrows(),
                    count_logits.ncols()
                )));
            }
            let logits_row = count_logits.row(0);
            let logits_slice = logits_row
                .as_slice()
                .ok_or_else(|| OrtError::Shape("count_logits row must be contiguous".to_owned()))?;

            all_spans.push(decode_entity_spans(
                &sample.normalized_text,
                labels,
                span_scores.view(),
                logits_slice,
                &sample.word_char_spans,
                threshold,
                self.manifest.max_width,
            )?);
        }

        Ok(all_spans)
    }
}

impl<B: Gliner2Backend, T: PieceTokenizer> EntityDetector for Gliner2Detector<B, T> {
    fn model_id(&self) -> &str {
        &self.manifest.model_id
    }

    fn model_revision(&self) -> &str {
        &self.manifest.model_revision
    }

    fn count_word_subwords(&self, word: &str) -> usize {
        self.tokenizer
            .tokenize_piece(word)
            .map(|ids| ids.len())
            .unwrap_or_else(|_| word.chars().count())
    }

    fn detect_batch(
        &self,
        chunks: &[String],
        labels: &[&str],
        threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
        if chunks.is_empty() {
            return Ok(Vec::new());
        }
        let active_threshold = if (0.0..1.0).contains(&threshold) {
            threshold
        } else {
            self.manifest.decoding.default_threshold
        };
        let shrink_on_last = chunks.len() >= SHRINK_MIN_CHUNKS;
        // Request-scoped cache avoids re-tokenizing repeated words and overlapping chunks
        // without retaining user text after the call returns.
        let mut tok_cache: HashMap<String, Vec<u32>> = HashMap::new();
        let mut encoded = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let sample = encode_chunk_with_tokenizer(
                chunk,
                labels,
                &self.manifest.schema,
                &self.manifest.tokenizer,
                |piece| {
                    if let Some(ids) = tok_cache.get(piece) {
                        return Ok(ids.clone());
                    }
                    let ids = self.tokenizer.tokenize_piece(piece)?;
                    tok_cache.insert(piece.to_owned(), ids.clone());
                    Ok(ids)
                },
            )
            .map_err(|e| RedactionError::DetectorFailure(e.to_string()))?;
            encoded.push(sample);
        }
        drop(tok_cache);

        let mut order: Vec<usize> = (0..encoded.len()).collect();
        if encoded.len() > INFERENCE_BATCH_SIZE {
            order.sort_by_key(|&idx| Reverse(encoded[idx].input_ids.len()));
        }

        let mut out: Vec<Vec<RawEntitySpan>> = vec![Vec::new(); encoded.len()];
        let total_batches = order.len().div_ceil(INFERENCE_BATCH_SIZE);
        for (batch_idx, idx_slice) in order.chunks(INFERENCE_BATCH_SIZE).enumerate() {
            let shrink_arena = shrink_on_last && batch_idx + 1 == total_batches;
            let batch = self
                .run_batch(&encoded, idx_slice, labels, active_threshold, shrink_arena)
                .map_err(|e| RedactionError::DetectorFailure(e.to_string()))?;
            for (&orig_idx, spans) in idx_slice.iter().zip(batch) {
                out[orig_idx] = spans;
            }
        }
        drop(encoded);
        if shrink_on_last {
            self.backend.after_request();
        }
        Ok(out)
    }
}

/// Ready-to-serve native ONNX Runtime detector loaded from a directory bundle.
pub struct OrtDetector {
    variant: String,
    runtime_revision: String,
    inner: Gliner2Detector<OrtBackend, HfPieceTokenizer>,
}

impl OrtDetector {
    /// Load `onnx_manifest.json`, tokenizer, and ONNX graphs for `variant` from `dir`.
    pub fn from_dir(dir: &Path, variant: Option<&str>, threads: usize) -> Result<Self, OrtError> {
        let manifest = OnnxManifest::from_dir(dir)?;
        let (resolved_name, variant_spec) = manifest.resolve_variant(variant)?;
        let resolved_name = resolved_name.to_owned();
        let variant_spec = variant_spec.clone();
        let runtime_revision = manifest.runtime_revision(&resolved_name);
        let tokenizer_path = dir.join(&manifest.tokenizer.file);
        if !tokenizer_path.is_file() {
            return Err(OrtError::Tokenizer(format!(
                "missing tokenizer file {}",
                tokenizer_path.display()
            )));
        }
        let tokenizer = HfPieceTokenizer::from_file(&tokenizer_path)?;
        let backend = OrtBackend::load(dir, &variant_spec, threads)?;
        let inner = Gliner2Detector::new(manifest, backend, tokenizer)?;
        Ok(Self {
            variant: resolved_name,
            runtime_revision,
            inner,
        })
    }

    /// Return the resolved ONNX precision variant name (`fp32` or `int8`).
    pub fn variant(&self) -> &str {
        &self.variant
    }
}

impl EntityDetector for OrtDetector {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn model_revision(&self) -> &str {
        &self.runtime_revision
    }

    fn count_word_subwords(&self, word: &str) -> usize {
        self.inner.count_word_subwords(word)
    }

    fn detect_batch(
        &self,
        chunks: &[String],
        labels: &[&str],
        threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
        self.inner.detect_batch(chunks, labels, threshold)
    }
}
