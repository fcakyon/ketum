use std::cell::Cell;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Once};
use std::time::Duration;

use axum::body::{Body, to_bytes};
use axum::extract::State;
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ketum_core::{
    EntityDetector, RedactOptions, RedactionError, redact_batch, validate_batch_input,
    validate_input,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

pub const PROTOCOL_VERSION: u32 = 3;
pub const SUPPORTED_PROFILES: [&str; 3] = ["default", "v2", "caption_v1"];
pub const MAX_BODY_BYTES: usize = 1_048_576;

struct WorkerJob {
    texts: Vec<String>,
    single: bool,
    options: RedactOptions,
    profile: Option<String>,
    reply: oneshot::Sender<Result<RedactHttpResponse, RedactionError>>,
}

/// Dedicated single-thread inference queue keeping `/health` non-blocking.
#[derive(Clone)]
pub struct InferenceWorker {
    tx: mpsc::Sender<WorkerJob>,
}

thread_local! {
    static SUPPRESS_PANIC_PAYLOAD: Cell<bool> = const { Cell::new(false) };
}

static PANIC_HOOK_INIT: Once = Once::new();

fn install_sanitized_worker_panic_hook() {
    PANIC_HOOK_INIT.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if SUPPRESS_PANIC_PAYLOAD.with(Cell::get) {
                let _ = std::io::stderr().write_all(b"ketum-infer: suppressed worker panic\n");
            } else {
                prev(info);
            }
        }));
    });
}

impl InferenceWorker {
    /// Spawn a dedicated OS worker thread owning `detector`.
    pub fn spawn(detector: Arc<dyn EntityDetector>) -> Self {
        install_sanitized_worker_panic_hook();
        let (tx, mut rx) = mpsc::channel::<WorkerJob>(256);
        std::thread::Builder::new()
            .name("ketum-infer".to_owned())
            .spawn(move || {
                SUPPRESS_PANIC_PAYLOAD.with(|f| f.set(true));
                while let Some(job) = rx.blocking_recv() {
                    let res = catch_unwind(AssertUnwindSafe(|| {
                        redact_batch(&job.texts, detector.as_ref(), &job.options)
                    }))
                    .unwrap_or_else(|_| {
                        Err(RedactionError::DetectorFailure(
                            "inference worker panic".to_owned(),
                        ))
                    })
                    .map(|mut r| {
                        let (text, texts) = if job.single {
                            (Some(r.texts.pop().unwrap_or_default()), None)
                        } else {
                            (None, Some(r.texts))
                        };
                        RedactHttpResponse {
                            text,
                            texts,
                            model: r.model,
                            revision: r.revision,
                            redacted_spans: r.redacted_spans,
                            placeholder_counts: r.placeholder_counts,
                            counters: r.counters,
                            protocol_version: PROTOCOL_VERSION,
                            profile: job.profile,
                        }
                    });
                    let _ = job.reply.send(res);
                }
            })
            .expect("failed to spawn ketum inference worker thread");
        Self { tx }
    }

    async fn run_job(
        &self,
        texts: Vec<String>,
        single: bool,
        options: RedactOptions,
        profile: Option<String>,
    ) -> Result<RedactHttpResponse, RedactionError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerJob {
                texts,
                single,
                options,
                profile,
                reply: reply_tx,
            })
            .await
            .map_err(|_| RedactionError::DetectorFailure("worker stopped".to_owned()))?;
        reply_rx
            .await
            .map_err(|_| RedactionError::DetectorFailure("worker dropped reply".to_owned()))?
    }
}

/// Shared state injected into Axum route handlers.
#[derive(Clone)]
pub struct AppState {
    pub worker: InferenceWorker,
    pub model: String,
    pub revision: String,
}

impl AppState {
    /// Construct server state and spawn the serialized inference worker for `detector`.
    pub fn from_detector(detector: Arc<dyn EntityDetector>) -> Self {
        let model = detector.model_id().to_owned();
        let revision = detector.model_revision().to_owned();
        let worker = InferenceWorker::spawn(detector);
        Self {
            worker,
            model,
            revision,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct HealthResponse {
    pub ready: bool,
    pub protocol_version: u32,
    pub profiles: Vec<String>,
    pub model: String,
    pub revision: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct RedactHttpResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub texts: Option<Vec<String>>,
    pub model: String,
    pub revision: String,
    pub redacted_spans: usize,
    pub placeholder_counts: BTreeMap<String, usize>,
    pub counters: BTreeMap<String, usize>,
    pub protocol_version: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
}

struct ParsedRequest {
    texts: Vec<String>,
    single: bool,
    options: RedactOptions,
    profile: Option<String>,
}

fn parse_optional_field<T: serde::de::DeserializeOwned>(
    value: Option<Value>,
) -> Result<Option<T>, ()> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v) => serde_json::from_value(v).map(Some).map_err(|_| ()),
    }
}

fn parse_profile(value: Option<Value>) -> Result<Option<String>, ()> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if s.is_empty() => Ok(None),
        Some(Value::String(s)) if SUPPORTED_PROFILES.contains(&s.as_str()) => Ok(Some(s)),
        _ => Err(()),
    }
}

fn parse_redact_request(bytes: &[u8]) -> Result<ParsedRequest, ()> {
    let Value::Object(mut obj) = serde_json::from_slice(bytes).map_err(|_| ())? else {
        return Err(());
    };
    let text_val = obj.remove("text");
    let texts_val = obj.remove("texts");
    if text_val.is_some() == texts_val.is_some() {
        return Err(());
    }
    let options = RedactOptions {
        identities: parse_optional_field(obj.remove("identities"))?,
        counters: parse_optional_field(obj.remove("counters"))?,
    };
    let profile = parse_profile(obj.remove("profile"))?;

    if let Some(raw_texts) = texts_val {
        let Value::Array(arr) = raw_texts else {
            return Err(());
        };
        let mut texts = Vec::with_capacity(arr.len());
        for item in arr {
            let Value::String(s) = item else {
                return Err(());
            };
            texts.push(s);
        }
        validate_batch_input(&texts, &options).map_err(|_| ())?;
        Ok(ParsedRequest {
            texts,
            single: false,
            options,
            profile,
        })
    } else {
        let Some(Value::String(text)) = text_val else {
            return Err(());
        };
        validate_input(&text, &options).map_err(|_| ())?;
        Ok(ParsedRequest {
            texts: vec![text],
            single: true,
            options,
            profile,
        })
    }
}

async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        ready: true,
        protocol_version: PROTOCOL_VERSION,
        profiles: SUPPORTED_PROFILES.iter().map(|s| (*s).to_owned()).collect(),
        model: state.model,
        revision: state.revision,
    })
}

async fn redact_handler(State(state): State<AppState>, headers: HeaderMap, body: Body) -> Response {
    let content_length = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<usize>().ok());
    match content_length {
        Some(n) if n > 0 && n <= MAX_BODY_BYTES => {}
        _ => {
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(json!({"error": "Request too large or missing length"})),
            )
                .into_response();
        }
    }

    let bytes = match to_bytes(body, MAX_BODY_BYTES).await {
        Ok(b) if !b.is_empty() && b.len() <= MAX_BODY_BYTES => b,
        _ => {
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(json!({"error": "Request too large or missing length"})),
            )
                .into_response();
        }
    };

    let req = match parse_redact_request(&bytes) {
        Ok(parsed) => parsed,
        Err(()) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": "Invalid redaction request"})),
            )
                .into_response();
        }
    };

    let result = state
        .worker
        .run_job(req.texts, req.single, req.options, req.profile)
        .await;

    match result {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "Local redaction unavailable"})),
        )
            .into_response(),
    }
}

async fn fallback_handler(method: Method) -> Response {
    if method == Method::GET {
        (StatusCode::NOT_FOUND, Json(json!({"ready": false}))).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "Unknown endpoint"})),
        )
            .into_response()
    }
}

/// Build the Axum HTTP router with zero request body logging.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/redact", post(redact_handler))
        .fallback(fallback_handler)
        .with_state(state)
}

/// Perform a lightweight TCP healthcheck against `/health` for container probes.
pub fn run_healthcheck(host: &str, port: u16) -> Result<(), String> {
    let target = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("resolve failed: {e}"))?
        .next()
        .ok_or_else(|| "no socket address".to_owned())?;
    let mut stream = TcpStream::connect_timeout(&target, Duration::from_secs(2))
        .map_err(|e| format!("connect failed: {e}"))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .map_err(|e| format!("set_read_timeout failed: {e}"))?;
    stream
        .set_write_timeout(Some(Duration::from_secs(2)))
        .map_err(|e| format!("set_write_timeout failed: {e}"))?;
    let req = format!("GET /health HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write failed: {e}"))?;
    let mut resp = String::new();
    stream
        .read_to_string(&mut resp)
        .map_err(|e| format!("read failed: {e}"))?;
    let first_line = resp.lines().next().unwrap_or("");
    if !first_line.contains(" 200 ") {
        return Err(format!("unexpected health status: {first_line}"));
    }
    let body = resp.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
    let parsed: Value =
        serde_json::from_str(body).map_err(|e| format!("invalid health JSON: {e}"))?;
    if parsed.get("ready").and_then(Value::as_bool) != Some(true) {
        return Err("health ready flag is not true".to_owned());
    }
    Ok(())
}
