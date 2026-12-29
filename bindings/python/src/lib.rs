use std::collections::BTreeMap;
#[cfg(feature = "ort")]
use std::path::Path;
use std::sync::Arc;

use ketum_core::{
    BatchRedactResult, EntityDetector, RedactOptions, RedactResult, RulesOnlyDetector, redact,
    redact_batch,
};
#[cfg(feature = "ort")]
use ketum_ort::OrtDetector;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn single_to_dict(py: Python<'_>, res: RedactResult) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("text", res.text)?;
    dict.set_item("model", res.model)?;
    dict.set_item("revision", res.revision)?;
    dict.set_item("redacted_spans", res.redacted_spans)?;
    dict.set_item("placeholder_counts", res.placeholder_counts)?;
    dict.set_item("counters", res.counters)?;
    Ok(dict.unbind())
}

fn batch_to_dict(py: Python<'_>, res: BatchRedactResult) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("texts", res.texts)?;
    dict.set_item("model", res.model)?;
    dict.set_item("revision", res.revision)?;
    dict.set_item("redacted_spans", res.redacted_spans)?;
    dict.set_item("placeholder_counts", res.placeholder_counts)?;
    dict.set_item("counters", res.counters)?;
    Ok(dict.unbind())
}

fn map_err(err: ketum_core::RedactionError) -> PyErr {
    match err {
        ketum_core::RedactionError::InvalidInput(msg) => PyValueError::new_err(msg),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

fn run_single(
    py: Python<'_>,
    detector: &dyn EntityDetector,
    text: &str,
    identities: Option<Vec<String>>,
    counters: Option<BTreeMap<String, usize>>,
) -> PyResult<Py<PyDict>> {
    let opts = RedactOptions {
        identities,
        counters,
    };
    let res = py
        .detach(|| redact(text, detector, &opts))
        .map_err(map_err)?;
    single_to_dict(py, res)
}

fn run_batch(
    py: Python<'_>,
    detector: &dyn EntityDetector,
    texts: Vec<String>,
    identities: Option<Vec<String>>,
    counters: Option<BTreeMap<String, usize>>,
) -> PyResult<Py<PyDict>> {
    let opts = RedactOptions {
        identities,
        counters,
    };
    let res = py
        .detach(|| redact_batch(&texts, detector, &opts))
        .map_err(map_err)?;
    batch_to_dict(py, res)
}

/// Stateful redactor backed by either deterministic rules or a local ONNX Runtime bundle.
#[pyclass]
struct Redactor {
    detector: Arc<dyn EntityDetector>,
}

#[pymethods]
impl Redactor {
    #[staticmethod]
    fn from_rules_only() -> Self {
        Self {
            detector: Arc::new(RulesOnlyDetector),
        }
    }

    #[cfg(feature = "ort")]
    #[staticmethod]
    #[pyo3(signature = (model_path, threads=4, dtype=None))]
    fn from_onnx(model_path: &str, threads: usize, dtype: Option<&str>) -> PyResult<Self> {
        let detector = OrtDetector::from_dir(Path::new(model_path), dtype, threads)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            detector: Arc::new(detector),
        })
    }

    #[pyo3(signature = (text, identities=None, counters=None))]
    fn redact(
        &self,
        py: Python<'_>,
        text: &str,
        identities: Option<Vec<String>>,
        counters: Option<BTreeMap<String, usize>>,
    ) -> PyResult<Py<PyDict>> {
        run_single(py, self.detector.as_ref(), text, identities, counters)
    }

    #[pyo3(signature = (texts, identities=None, counters=None))]
    fn redact_batch(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        identities: Option<Vec<String>>,
        counters: Option<BTreeMap<String, usize>>,
    ) -> PyResult<Py<PyDict>> {
        run_batch(py, self.detector.as_ref(), texts, identities, counters)
    }
}

#[pyfunction]
#[pyo3(signature = (text, identities=None, counters=None))]
fn redact_rules_only(
    py: Python<'_>,
    text: &str,
    identities: Option<Vec<String>>,
    counters: Option<BTreeMap<String, usize>>,
) -> PyResult<Py<PyDict>> {
    run_single(py, &RulesOnlyDetector, text, identities, counters)
}

#[pyfunction]
#[pyo3(signature = (texts, identities=None, counters=None))]
fn redact_batch_rules_only(
    py: Python<'_>,
    texts: Vec<String>,
    identities: Option<Vec<String>>,
    counters: Option<BTreeMap<String, usize>>,
) -> PyResult<Py<PyDict>> {
    run_batch(py, &RulesOnlyDetector, texts, identities, counters)
}

#[pymodule]
fn ketum(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Redactor>()?;
    m.add_function(wrap_pyfunction!(redact_rules_only, m)?)?;
    m.add_function(wrap_pyfunction!(redact_batch_rules_only, m)?)?;
    Ok(())
}
