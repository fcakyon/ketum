use std::collections::HashSet;
use std::net::SocketAddr;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;
use std::time::Duration;

use ketum_core::{
    EntityDetector, MAX_BATCH_ITEMS, MAX_COUNTER_SEED, MAX_TEXT_CHARS, RawEntitySpan,
    RedactionError, RulesOnlyDetector, StubMarkerDetector, restore,
};
use ketum_server::{AppState, MAX_BODY_BYTES, PROTOCOL_VERSION, RedactHttpResponse, build_router};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

struct TestServer {
    addr: SocketAddr,
    handle: tokio::task::JoinHandle<()>,
}

impl TestServer {
    async fn start(detector: Arc<dyn EntityDetector>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = build_router(AppState::from_detector(detector));
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Self { addr, handle }
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

async fn raw_http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let payload = body.unwrap_or(&[]);
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        payload.len()
    )
    .into_bytes();
    req.extend_from_slice(payload);
    stream.write_all(&req).await.unwrap();
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await.unwrap();
    let resp_str = String::from_utf8(resp).unwrap();
    let (head, body_str) = resp_str.split_once("\r\n\r\n").unwrap();
    let status = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u16>()
        .unwrap();
    (status, body_str.to_owned())
}

async fn post_redact(addr: SocketAddr, payload: &Value) -> (u16, Value) {
    let bytes = serde_json::to_vec(payload).unwrap();
    let (status, body) = raw_http_request(addr, "POST", "/redact", Some(&bytes)).await;
    (status, serde_json::from_str(&body).unwrap())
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
                    end: c.chars().count() + 10,
                }]
            })
            .collect())
    }
}

struct FailingDetector;

impl EntityDetector for FailingDetector {
    fn detect_batch(
        &self,
        _chunks: &[String],
        _labels: &[&str],
        _threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
        Err(RedactionError::DetectorFailure(
            "internal tokenizer error".to_owned(),
        ))
    }
}

struct GateState {
    entered: bool,
    released: bool,
    active: usize,
    max_active: usize,
    threads: HashSet<ThreadId>,
}

struct BlockingDetector {
    inner: StubMarkerDetector,
    gate: Arc<(Mutex<GateState>, Condvar)>,
}

impl BlockingDetector {
    fn new() -> (Self, Arc<(Mutex<GateState>, Condvar)>) {
        let gate = Arc::new((
            Mutex::new(GateState {
                entered: false,
                released: false,
                active: 0,
                max_active: 0,
                threads: HashSet::new(),
            }),
            Condvar::new(),
        ));
        (
            Self {
                inner: StubMarkerDetector::default(),
                gate: Arc::clone(&gate),
            },
            gate,
        )
    }
}

impl EntityDetector for BlockingDetector {
    fn detect_batch(
        &self,
        chunks: &[String],
        labels: &[&str],
        threshold: f32,
    ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
        let (lock, cvar) = &*self.gate;
        {
            let mut st = lock.lock().unwrap();
            st.active += 1;
            st.max_active = st.max_active.max(st.active);
            st.threads.insert(std::thread::current().id());
            st.entered = true;
            cvar.notify_all();
            let timeout_res = cvar
                .wait_timeout_while(st, Duration::from_secs(5), |s| !s.released)
                .unwrap();
            drop(timeout_res);
        }
        let res = self.inner.detect_batch(chunks, labels, threshold);
        {
            let mut st = lock.lock().unwrap();
            st.active -= 1;
        }
        res
    }
}

#[tokio::test]
async fn health_and_unknown_routes_match_v3_contract() {
    let server = TestServer::start(Arc::new(StubMarkerDetector::default())).await;
    let (status, body) = raw_http_request(server.addr, "GET", "/health", None).await;
    assert_eq!(status, 200);
    let json: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["ready"], true);
    assert_eq!(json["protocol_version"], PROTOCOL_VERSION);
    let profiles = json["profiles"].as_array().unwrap();
    assert!(profiles.iter().any(|p| p == "default"));
    assert!(profiles.iter().any(|p| p == "v2"));
    assert!(profiles.iter().any(|p| p == "caption_v1"));
    assert!(!json["model"].as_str().unwrap().is_empty());
    assert!(!json["revision"].as_str().unwrap().is_empty());

    let (get_404, get_body) = raw_http_request(server.addr, "GET", "/missing", None).await;
    assert_eq!(get_404, 404);
    assert_eq!(
        serde_json::from_str::<Value>(&get_body).unwrap()["ready"],
        false
    );

    let (post_404, post_body) =
        raw_http_request(server.addr, "POST", "/missing", Some(b"{}")).await;
    assert_eq!(post_404, 404);
    assert_eq!(
        serde_json::from_str::<Value>(&post_body).unwrap()["error"],
        "Unknown endpoint"
    );
}

#[tokio::test]
async fn single_batch_profiles_and_counter_continuation() {
    let server = TestServer::start(Arc::new(StubMarkerDetector::default())).await;

    let (s0, r0) = post_redact(server.addr, &json!({ "text": "api_key=chunk_one_secret" })).await;
    assert_eq!(s0, 200);
    assert_eq!(r0["protocol_version"], 3);
    assert!(r0.get("profile").is_none());
    assert_eq!(r0["text"], "api_key=[SECRET_1]");

    let (s1, r1) = post_redact(
        server.addr,
        &json!({
            "text": "password=chunk_two_secret",
            "counters": r0["counters"],
            "profile": "caption_v1",
        }),
    )
    .await;
    assert_eq!(s1, 200);
    assert_eq!(r1["profile"], "caption_v1");
    assert_eq!(r1["text"], "password=[SECRET_2]");

    let (sb, rb) = post_redact(
        server.addr,
        &json!({
            "texts": [
                "Header password",
                "Fatih ships code 00000001 and ACCT998877",
                "=== alim seg 00000001 ===\nDE89370400440532013000",
            ],
            "profile": "default",
        }),
    )
    .await;
    assert_eq!(sb, 200);
    assert_eq!(rb["protocol_version"], 3);
    assert_eq!(rb["profile"], "default");
    assert_eq!(rb["texts"][0], "Header password");
    assert!(rb["texts"][1].as_str().unwrap().contains("[ACCOUNT_1]"));
    assert_eq!(rb["texts"][2], "=== alim seg 00000001 ===\n[ACCOUNT_2]");
}

#[tokio::test]
async fn mappings_are_opt_in_and_restore_single_and_batch_texts() {
    let server = TestServer::start(Arc::new(RulesOnlyDetector)).await;
    let first = "IBAN DE89 3704 0044 0532 0130 00";
    let second = "api_key=sk-live-9f8a2c4e1b7d";

    for request in [
        json!({ "text": first }),
        json!({ "text": first, "include_mappings": false }),
        json!({ "texts": ["Sprint 6"], "include_mappings": true }),
    ] {
        let (status, body) = post_redact(server.addr, &request).await;
        assert_eq!(status, 200);
        assert!(body.get("mappings").is_none());
        assert!(
            serde_json::from_value::<RedactHttpResponse>(body)
                .unwrap()
                .mappings
                .is_empty()
        );
    }

    let (status, body) = post_redact(
        server.addr,
        &json!({ "text": first, "include_mappings": true }),
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(body["text"], "IBAN [ACCOUNT_1]");
    assert_eq!(
        body["mappings"],
        json!({ "[ACCOUNT_1]": "DE89 3704 0044 0532 0130 00" })
    );
    let result: RedactHttpResponse = serde_json::from_value(body).unwrap();
    assert_eq!(
        restore(result.text.as_deref().unwrap(), &result.mappings),
        first
    );

    let (status, body) = post_redact(
        server.addr,
        &json!({ "texts": [first, second, first], "include_mappings": true }),
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(
        body["texts"],
        json!(["IBAN [ACCOUNT_1]", "api_key=[SECRET_1]", "IBAN [ACCOUNT_1]"])
    );
    assert_eq!(body["mappings"]["[SECRET_1]"], "sk-live-9f8a2c4e1b7d");
    let result: RedactHttpResponse = serde_json::from_value(body).unwrap();
    let restored: Vec<_> = result
        .texts
        .unwrap()
        .iter()
        .map(|text| restore(text, &result.mappings))
        .collect();
    assert_eq!(restored, [first, second, first]);
}

#[tokio::test]
async fn health_stays_concurrent_while_redact_serializes_worker() {
    let (detector, gate) = BlockingDetector::new();
    let server = TestServer::start(Arc::new(detector)).await;
    let addr = server.addr;

    let first = tokio::spawn(async move {
        post_redact(addr, &json!({ "text": "Fatih ACCT998877 first" })).await
    });

    let entered = tokio::task::spawn_blocking({
        let gate = Arc::clone(&gate);
        move || {
            let (lock, cvar) = &*gate;
            let st = lock.lock().unwrap();
            let (st, _) = cvar
                .wait_timeout_while(st, Duration::from_secs(3), |s| !s.entered)
                .unwrap();
            st.entered
        }
    })
    .await
    .unwrap();
    assert!(entered);

    let (health_status, health_body) = raw_http_request(addr, "GET", "/health", None).await;
    assert_eq!(health_status, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&health_body).unwrap()["ready"],
        true
    );

    let second = tokio::spawn(async move {
        post_redact(addr, &json!({ "text": "Dana ACCT998877 second" })).await
    });

    {
        let (lock, cvar) = &*gate;
        let mut st = lock.lock().unwrap();
        st.released = true;
        cvar.notify_all();
    }

    let (s1, r1) = first.await.unwrap();
    let (s2, r2) = second.await.unwrap();
    assert_eq!(s1, 200);
    assert_eq!(s2, 200);
    assert!(r1["text"].as_str().unwrap().contains("[ACCOUNT_1]"));
    assert!(r2["text"].as_str().unwrap().contains("[ACCOUNT_1]"));

    let (lock, _) = &*gate;
    let st = lock.lock().unwrap();
    assert_eq!(st.max_active, 1);
    assert_eq!(st.threads.len(), 1);
}

#[tokio::test]
async fn validation_errors_oversized_and_failures_never_echo_input() {
    let stub_srv = TestServer::start(Arc::new(StubMarkerDetector::default())).await;

    let (malformed_status, malformed_body) =
        raw_http_request(stub_srv.addr, "POST", "/redact", Some(b"{not-json-secret")).await;
    assert_eq!(malformed_status, 400);
    assert!(!malformed_body.contains("not-json-secret"));

    let too_many_items: Vec<&str> = vec!["x"; MAX_BATCH_ITEMS + 1];
    let oversized_text = "x".repeat(MAX_TEXT_CHARS);
    for bad in [
        json!({}),
        json!({ "text": "a", "texts": ["a"] }),
        json!({ "texts": [] }),
        json!({ "texts": [123] }),
        json!({ "texts": too_many_items }),
        json!({ "texts": [oversized_text, "y"] }),
        json!({ "text": "secret-val", "profile": "unknown" }),
        json!({ "text": "secret-val", "include_mappings": "true" }),
        json!({ "text": "secret-val", "include_mappings": null }),
        json!({ "text": "secret-val", "include_mappings": 1 }),
        json!({ "text": "secret-val", "counters": { "SECRET": true } }),
        json!({ "text": "secret-val", "counters": { "SECRET": -1 } }),
        json!({ "text": "secret-val", "counters": { "SECRET": MAX_COUNTER_SEED + 1 } }),
        json!({ "text": "secret-val", "counters": { "SECRET": u64::MAX } }),
    ] {
        let (status, body) = post_redact(stub_srv.addr, &bad).await;
        assert_eq!(status, 400, "payload should return 400: {bad}");
        assert!(!body.to_string().contains("secret-val"));
    }

    let big_body = vec![b' '; MAX_BODY_BYTES + 1];
    let (status_413, _) = raw_http_request(stub_srv.addr, "POST", "/redact", Some(&big_body)).await;
    assert_eq!(status_413, 413);

    // Chunked POST /redact without Content-Length must be rejected with 413.
    let mut chunked_stream = TcpStream::connect(stub_srv.addr).await.unwrap();
    let chunk_body = b"{\"text\":\"hello\"}";
    let chunked_req = format!(
        "POST /redact HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
        chunk_body.len(),
        std::str::from_utf8(chunk_body).unwrap()
    );
    chunked_stream
        .write_all(chunked_req.as_bytes())
        .await
        .unwrap();
    let mut chunked_resp = Vec::new();
    chunked_stream.read_to_end(&mut chunked_resp).await.unwrap();
    let chunked_str = String::from_utf8(chunked_resp).unwrap();
    let chunked_status = chunked_str
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u16>()
        .unwrap();
    assert_eq!(chunked_status, 413);

    struct PanickingDetector;
    impl EntityDetector for PanickingDetector {
        fn detect_batch(
            &self,
            _chunks: &[String],
            _labels: &[&str],
            _threshold: f32,
        ) -> Result<Vec<Vec<RawEntitySpan>>, RedactionError> {
            panic!("secret-panic-payload-998877");
        }
    }

    for det in [
        Arc::new(BadSpanDetector) as Arc<dyn EntityDetector>,
        Arc::new(FailingDetector) as Arc<dyn EntityDetector>,
        Arc::new(PanickingDetector) as Arc<dyn EntityDetector>,
    ] {
        let fail_srv = TestServer::start(det).await;
        let (status_503, body_503) = post_redact(
            fail_srv.addr,
            &json!({ "text": "private synthetic payload" }),
        )
        .await;
        assert_eq!(status_503, 503);
        let body_text = body_503.to_string();
        assert!(!body_text.contains("private synthetic payload"));
        assert!(!body_text.contains("secret-panic-payload-998877"));
    }
}

#[test]
fn version_flag_prints_package_version() {
    let bin = env!("CARGO_BIN_EXE_ketum-server");
    for flag in ["--version", "-V"] {
        let output = std::process::Command::new(bin)
            .env("KETUM_MODE", "invalid")
            .arg(flag)
            .output()
            .unwrap();
        assert!(output.status.success(), "{flag} failed: {output:?}");
        assert_eq!(
            String::from_utf8(output.stdout).unwrap().trim(),
            format!("ketum-server {}", env!("CARGO_PKG_VERSION"))
        );
    }

    let bad = std::process::Command::new(bin)
        .args(["--host", "--version"])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));
}
