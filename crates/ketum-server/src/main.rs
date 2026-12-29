use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use ketum_core::{EntityDetector, RulesOnlyDetector, StubMarkerDetector};
use ketum_ort::OrtDetector;
use ketum_server::{AppState, build_router, run_healthcheck};
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ServerMode {
    Ort,
    RulesOnly,
    Stub,
}

struct CliConfig {
    mode: ServerMode,
    host: String,
    port: u16,
    model_path: PathBuf,
    dtype: String,
    threads: usize,
    healthcheck: bool,
}

fn env_first(keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

fn parse_mode(raw: &str) -> Result<ServerMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ort" | "model" => Ok(ServerMode::Ort),
        "rules" | "rules-only" | "rules_only" => Ok(ServerMode::RulesOnly),
        "stub" => Ok(ServerMode::Stub),
        other => Err(format!("unknown mode '{other}'")),
    }
}

fn parse_config() -> Result<CliConfig, String> {
    let mut mode = match env_first(&["KETUM_MODE"]) {
        Some(raw) => parse_mode(&raw)?,
        None => ServerMode::Ort,
    };
    let mut host = env_first(&["KETUM_HOST", "PII_HOST"]).unwrap_or_else(|| "0.0.0.0".to_owned());
    let mut port = env_first(&["KETUM_PORT", "PII_PORT"])
        .and_then(|v| v.parse::<u16>().ok())
        .unwrap_or(8092);
    let mut model_path = env_first(&["KETUM_MODEL_PATH", "PII_MODEL_PATH"])
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/models/pii"));
    let mut dtype = env_first(&["KETUM_DTYPE", "PII_DTYPE"]).unwrap_or_else(|| "auto".to_owned());
    let mut threads = env_first(&["KETUM_THREADS", "PII_THREADS"])
        .and_then(|v| v.parse::<usize>().ok())
        .map(|n| n.max(1))
        .unwrap_or(4);
    let mut healthcheck = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--rules-only" => mode = ServerMode::RulesOnly,
            "--stub" => mode = ServerMode::Stub,
            "--healthcheck" => healthcheck = true,
            "--host" => {
                host = args
                    .next()
                    .ok_or_else(|| "missing value for --host".to_owned())?;
            }
            "--port" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --port".to_owned())?;
                port = raw
                    .parse::<u16>()
                    .map_err(|_| format!("invalid port '{raw}'"))?;
            }
            "--model-path" => {
                model_path = PathBuf::from(
                    args.next()
                        .ok_or_else(|| "missing value for --model-path".to_owned())?,
                );
            }
            "--dtype" => {
                dtype = args
                    .next()
                    .ok_or_else(|| "missing value for --dtype".to_owned())?;
            }
            "--threads" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --threads".to_owned())?;
                threads = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid threads '{raw}'"))?
                    .max(1);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }

    Ok(CliConfig {
        mode,
        host,
        port,
        model_path,
        dtype,
        threads,
        healthcheck,
    })
}

fn build_detector(config: &CliConfig) -> Result<Arc<dyn EntityDetector>, String> {
    match config.mode {
        ServerMode::RulesOnly => Ok(Arc::new(RulesOnlyDetector)),
        ServerMode::Stub => Ok(Arc::new(StubMarkerDetector::default())),
        ServerMode::Ort => {
            let detector = OrtDetector::from_dir(
                &config.model_path,
                Some(config.dtype.as_str()),
                config.threads,
            )
            .map_err(|e| format!("failed to load ONNX model: {e}"))?;
            Ok(Arc::new(detector))
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
    }
}

fn main() {
    let config = match parse_config() {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("configuration error: {err}");
            std::process::exit(2);
        }
    };

    if config.healthcheck {
        let check_host = if config.host == "0.0.0.0" || config.host == "::" {
            "127.0.0.1"
        } else {
            config.host.as_str()
        };
        if let Err(err) = run_healthcheck(check_host, config.port) {
            eprintln!("healthcheck failed: {err}");
            std::process::exit(1);
        }
        return;
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")),
        )
        .init();

    let detector = match build_detector(&config) {
        Ok(d) => d,
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    };

    let addr: SocketAddr = match format!("{}:{}", config.host, config.port).parse() {
        Ok(a) => a,
        Err(err) => {
            eprintln!("invalid listen address: {err}");
            std::process::exit(2);
        }
    };

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("failed to create async runtime: {err}");
            std::process::exit(1);
        }
    };

    runtime.block_on(async move {
        let state = AppState::from_detector(detector);
        let router = build_router(state);
        let listener = match TcpListener::bind(addr).await {
            Ok(l) => l,
            Err(err) => {
                eprintln!("failed to bind {addr}: {err}");
                std::process::exit(1);
            }
        };

        if let Err(err) = axum::serve(listener, router)
            .with_graceful_shutdown(shutdown_signal())
            .await
        {
            eprintln!("server error: {err}");
            std::process::exit(1);
        }
    });
}
