use std::collections::BTreeMap;
use std::path::Path;

use ketum_core::{LABELS, MODEL_ID, MODEL_REVISION};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised while loading manifests, tokenizers, or running ONNX sessions.
#[derive(Debug, Error)]
pub enum OrtError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid manifest JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Invalid manifest: {0}")]
    InvalidManifest(String),
    #[error("Tokenizer error: {0}")]
    Tokenizer(String),
    #[error("ONNX Runtime error: {0}")]
    Runtime(String),
    #[error("Shape mismatch: {0}")]
    Shape(String),
}

/// Strategy for pooling subword embeddings into word-level embeddings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TokenPooling {
    #[default]
    First,
    Mean,
    Max,
}

/// Tokenizer configuration recorded in `onnx_manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerSpec {
    #[serde(default = "default_tokenizer_file")]
    pub file: String,
    #[serde(default)]
    pub pad_token_id: i64,
    #[serde(default = "default_true")]
    pub lowercase_before_split: bool,
    #[serde(default = "default_trailing_punctuation")]
    pub append_trailing_period_if_not_in: Vec<String>,
    #[serde(default = "default_empty_replacement")]
    pub empty_text_replacement: String,
    #[serde(default)]
    pub word_subword_pooling: TokenPooling,
    #[serde(default)]
    pub special_tokens: BTreeMap<String, i64>,
}

impl Default for TokenizerSpec {
    fn default() -> Self {
        Self {
            file: default_tokenizer_file(),
            pad_token_id: 0,
            lowercase_before_split: true,
            append_trailing_period_if_not_in: default_trailing_punctuation(),
            empty_text_replacement: default_empty_replacement(),
            word_subword_pooling: TokenPooling::First,
            special_tokens: BTreeMap::new(),
        }
    }
}

/// Precomputed schema prefix and special-token positions for flat entity extraction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaSpec {
    #[serde(default = "default_schema_task")]
    pub task: String,
    #[serde(default = "default_labels")]
    pub labels: Vec<String>,
    #[serde(default)]
    pub prefix_input_ids: Vec<i64>,
    #[serde(default)]
    pub p_token_index: usize,
    #[serde(default)]
    pub e_token_indices: Vec<usize>,
}

impl Default for SchemaSpec {
    fn default() -> Self {
        Self {
            task: default_schema_task(),
            labels: default_labels(),
            prefix_input_ids: Vec::new(),
            p_token_index: 1,
            e_token_indices: Vec::new(),
        }
    }
}

/// Decoding parameters recorded in `onnx_manifest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodingSpec {
    #[serde(default = "default_threshold")]
    pub default_threshold: f32,
    #[serde(default = "default_score_activation")]
    pub score_activation: String,
}

impl Default for DecodingSpec {
    fn default() -> Self {
        Self {
            default_threshold: default_threshold(),
            score_activation: default_score_activation(),
        }
    }
}

/// Tensor descriptor inside an ONNX file entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorSpec {
    pub name: String,
    #[serde(default)]
    pub dtype: String,
}

/// Descriptor for one exported ONNX subgraph file (`encoder` or `span_head`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OnnxFileSpec {
    pub file: String,
    #[serde(default)]
    pub sha256: String,
    #[serde(default)]
    pub inputs: Vec<TensorSpec>,
    #[serde(default)]
    pub outputs: Vec<TensorSpec>,
}

/// One exported precision variant inside `onnx_manifest.json` (`fp32` or `int8`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VariantSpec {
    pub encoder: OnnxFileSpec,
    pub span_head: OnnxFileSpec,
}

/// Top-level manifest schema (`onnx_manifest.json`) emitted by Alim `export_onnx.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnnxManifest {
    pub format_version: u32,
    #[serde(default = "default_model_id")]
    pub model_id: String,
    #[serde(default = "default_revision")]
    pub model_revision: String,
    #[serde(default = "default_architecture")]
    pub architecture: String,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_max_width")]
    pub max_width: usize,
    #[serde(default = "default_variant_name")]
    pub default_variant: String,
    #[serde(default)]
    pub tokenizer: TokenizerSpec,
    #[serde(default)]
    pub schema: SchemaSpec,
    #[serde(default)]
    pub decoding: DecodingSpec,
    pub variants: BTreeMap<String, VariantSpec>,
}

impl OnnxManifest {
    /// Load and validate `onnx_manifest.json` from a model bundle directory.
    pub fn from_dir(dir: &Path) -> Result<Self, OrtError> {
        let manifest_path = dir.join("onnx_manifest.json");
        let raw = std::fs::read_to_string(&manifest_path)?;
        Self::from_json(&raw)
    }

    /// Parse and validate a manifest JSON string.
    pub fn from_json(raw: &str) -> Result<Self, OrtError> {
        let manifest: Self = serde_json::from_str(raw)?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Enforce schema version, label, width, threshold, and variant requirements.
    pub fn validate(&self) -> Result<(), OrtError> {
        if self.format_version != 1 {
            return Err(OrtError::InvalidManifest(format!(
                "unsupported format_version {} (expected 1)",
                self.format_version
            )));
        }
        if self.schema.labels.is_empty() {
            return Err(OrtError::InvalidManifest(
                "schema.labels must not be empty".to_owned(),
            ));
        }
        if !self.schema.prefix_input_ids.is_empty()
            && self.schema.e_token_indices.len() != self.schema.labels.len()
        {
            return Err(OrtError::InvalidManifest(format!(
                "schema.e_token_indices len {} does not match schema.labels len {}",
                self.schema.e_token_indices.len(),
                self.schema.labels.len()
            )));
        }
        if self.max_width == 0 {
            return Err(OrtError::InvalidManifest(
                "max_width must be at least 1".to_owned(),
            ));
        }
        if !(self.decoding.default_threshold > 0.0 && self.decoding.default_threshold < 1.0) {
            return Err(OrtError::InvalidManifest(
                "decoding.default_threshold must be strictly between 0.0 and 1.0".to_owned(),
            ));
        }
        if self.variants.is_empty() {
            return Err(OrtError::InvalidManifest(
                "variants must not be empty".to_owned(),
            ));
        }
        for (name, spec) in &self.variants {
            if spec.encoder.file.trim().is_empty() || spec.span_head.file.trim().is_empty() {
                return Err(OrtError::InvalidManifest(format!(
                    "variant '{name}' must define encoder.file and span_head.file"
                )));
            }
        }
        Ok(())
    }

    /// Resolve a requested dtype/variant alias against `variants`, matching `onnx_runtime.py`.
    pub fn resolve_variant(
        &self,
        requested: Option<&str>,
    ) -> Result<(&str, &VariantSpec), OrtError> {
        let raw = requested.unwrap_or("auto").trim().to_ascii_lowercase();
        let canonical = match raw.as_str() {
            "" | "auto" => "auto",
            "fp32" | "float32" | "bf16" | "bfloat16" => "fp32",
            "int8" | "qint8" | "uint8" => "int8",
            other => {
                return Err(OrtError::InvalidManifest(format!(
                    "unsupported dtype '{other}'"
                )));
            }
        };
        let target = if canonical == "auto" {
            if self.variants.contains_key(&self.default_variant) {
                self.default_variant.as_str()
            } else if self.variants.contains_key("fp32") {
                "fp32"
            } else {
                self.variants
                    .keys()
                    .next()
                    .map(String::as_str)
                    .ok_or_else(|| {
                        OrtError::InvalidManifest("variants must not be empty".to_owned())
                    })?
            }
        } else {
            canonical
        };
        self.variants
            .get_key_value(target)
            .map(|(k, v)| (k.as_str(), v))
            .ok_or_else(|| {
                OrtError::InvalidManifest(format!(
                    "requested variant '{target}' is missing from manifest"
                ))
            })
    }

    /// Format a runtime revision embedding the variant name and ONNX artifact digest prefixes.
    pub fn runtime_revision(&self, variant: &str) -> String {
        if let Some(spec) = self.variants.get(variant) {
            let enc = spec.encoder.sha256.trim();
            let head = spec.span_head.sha256.trim();
            if enc.len() >= 8 && head.len() >= 8 && enc.is_ascii() && head.is_ascii() {
                return format!(
                    "{}:onnx-{variant}-{}-{}",
                    self.model_revision,
                    &enc[..8],
                    &head[..8]
                );
            }
        }
        format!("{}:onnx-{variant}", self.model_revision)
    }
}

fn default_architecture() -> String {
    "gliner2_flat_entities".to_owned()
}
fn default_model_id() -> String {
    MODEL_ID.to_owned()
}
fn default_revision() -> String {
    MODEL_REVISION.to_owned()
}
fn default_tokenizer_file() -> String {
    "tokenizer.json".to_owned()
}
fn default_hidden_size() -> usize {
    768
}
fn default_max_width() -> usize {
    8
}
fn default_variant_name() -> String {
    "fp32".to_owned()
}
fn default_schema_task() -> String {
    "entities".to_owned()
}
fn default_score_activation() -> String {
    "sigmoid_applied".to_owned()
}
fn default_threshold() -> f32 {
    0.5
}
fn default_labels() -> Vec<String> {
    LABELS.iter().map(|s| (*s).to_owned()).collect()
}
fn default_trailing_punctuation() -> Vec<String> {
    vec![".".to_owned(), "!".to_owned(), "?".to_owned()]
}
fn default_empty_replacement() -> String {
    ".".to_owned()
}
fn default_true() -> bool {
    true
}
