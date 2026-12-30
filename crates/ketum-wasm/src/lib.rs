use std::collections::BTreeMap;

use ketum_core::{
    BatchRedactResult, RedactOptions, RedactResult, RulesOnlyDetector, redact, redact_batch,
};
use serde_wasm_bindgen::Serializer;
use wasm_bindgen::prelude::*;

fn to_js_value<T: serde::Serialize>(value: &T) -> Result<JsValue, JsValue> {
    let serializer = Serializer::json_compatible();
    value
        .serialize(&serializer)
        .map_err(|_| JsValue::from_str("Failed to serialize redaction result"))
}

fn parse_options(options: JsValue) -> Result<RedactOptions, JsValue> {
    if options.is_undefined() || options.is_null() {
        return Ok(RedactOptions::default());
    }
    serde_wasm_bindgen::from_value(options)
        .map_err(|_| JsValue::from_str("Invalid redaction options"))
}

fn map_redaction_error(err: ketum_core::RedactionError) -> String {
    match err {
        ketum_core::RedactionError::InvalidInput(msg) => msg,
        _ => "Redaction unavailable".to_owned(),
    }
}

/// Pure Rust helper for rules-only single-text redaction.
pub fn redact_rules_only_inner(
    text: &str,
    options: &RedactOptions,
) -> Result<RedactResult, String> {
    redact(text, &RulesOnlyDetector, options).map_err(map_redaction_error)
}

/// Pure Rust helper for rules-only batch redaction.
pub fn redact_batch_rules_only_inner(
    texts: &[String],
    options: &RedactOptions,
) -> Result<BatchRedactResult, String> {
    redact_batch(texts, &RulesOnlyDetector, options).map_err(map_redaction_error)
}

/// Redact one string using deterministic `ketum-core` rules in WASM.
#[wasm_bindgen]
pub fn redact_rules_only(text: &str, options: JsValue) -> Result<JsValue, JsValue> {
    let opts = parse_options(options)?;
    let result = redact_rules_only_inner(text, &opts).map_err(|e| JsValue::from_str(&e))?;
    to_js_value(&result)
}

/// Redact a batch of strings independently with shared placeholders and counters in WASM.
#[wasm_bindgen]
pub fn redact_batch_rules_only(texts: JsValue, options: JsValue) -> Result<JsValue, JsValue> {
    let items: Vec<String> = serde_wasm_bindgen::from_value(texts)
        .map_err(|_| JsValue::from_str("Invalid redaction texts"))?;
    let opts = parse_options(options)?;
    let result = redact_batch_rules_only_inner(&items, &opts).map_err(|e| JsValue::from_str(&e))?;
    to_js_value(&result)
}

fn is_valid_mappings_container(value: &JsValue) -> bool {
    if !value.is_object()
        || value.is_null()
        || value.is_function()
        || js_sys::Array::is_array(value)
    {
        return false;
    }
    if value.is_instance_of::<js_sys::Map>() {
        return true;
    }
    match js_sys::Reflect::get_prototype_of(value) {
        Ok(proto) => {
            proto.is_null()
                || js_sys::Reflect::get_prototype_of(&js_sys::Object::new())
                    .map(|obj_proto| proto == obj_proto)
                    .unwrap_or(false)
        }
        Err(_) => false,
    }
}

/// Restore placeholder values in one pass.
#[wasm_bindgen]
pub fn restore(text: &str, mappings: JsValue) -> Result<String, JsValue> {
    if !is_valid_mappings_container(&mappings) {
        return Err(JsValue::from_str("Invalid mappings"));
    }
    let mappings: BTreeMap<String, String> = serde_wasm_bindgen::from_value(mappings)
        .map_err(|_| JsValue::from_str("Invalid mappings"))?;
    Ok(ketum_core::restore(text, &mappings))
}

#[cfg(test)]
mod tests {
    use ketum_core::MAX_COUNTER_SEED;

    use super::*;

    #[test]
    fn wasm_inner_helpers_redact_single_and_batch() {
        let opts = RedactOptions::default();
        let single = redact_rules_only_inner("api_key=sk-1234567890abcdef", &opts).unwrap();
        assert_eq!(single.text, "api_key=[SECRET_1]");
        assert_eq!(single.model, "ketum-rules-only");

        let batch = redact_batch_rules_only_inner(
            &[
                "IBAN DE89 3704 0044 0532 0130 00".to_owned(),
                "Repeat DE89370400440532013000".to_owned(),
            ],
            &opts,
        )
        .unwrap();
        assert_eq!(
            batch.texts,
            vec![
                "IBAN [ACCOUNT_1]".to_owned(),
                "Repeat [ACCOUNT_1]".to_owned()
            ]
        );
    }

    #[test]
    fn wasm_inner_redaction_mapping_restores_raw_value() {
        let text = "api_key=sk-1234567890abcdef";
        let opts = RedactOptions {
            include_mappings: true,
            ..RedactOptions::default()
        };
        let result = redact_rules_only_inner(text, &opts).unwrap();
        assert_eq!(result.text, "api_key=[SECRET_1]");
        assert_eq!(result.mappings["[SECRET_1]"], "sk-1234567890abcdef");
        assert_eq!(ketum_core::restore(&result.text, &result.mappings), text);
    }

    #[test]
    fn wasm_inner_errors_never_echo_caller_values() {
        let mut counters = BTreeMap::new();
        counters.insert("secret-key-value".to_owned(), MAX_COUNTER_SEED + 1);
        let opts = RedactOptions {
            counters: Some(counters),
            ..RedactOptions::default()
        };
        let err = redact_rules_only_inner("sensitive-body-value", &opts).unwrap_err();
        assert_eq!(err, "Invalid counters");
        assert!(!err.contains("secret-key-value"));
        assert!(!err.contains("sensitive-body-value"));
    }
}
