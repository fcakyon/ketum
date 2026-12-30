use std::env;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;

fn resolve_compiler() -> OsString {
    println!("cargo:rerun-if-env-changed=TARGET");
    let mut keys = Vec::with_capacity(4);
    if let Ok(target) = env::var("TARGET")
        && !target.is_empty()
    {
        let exact = format!("CC_{target}");
        let underscored = format!("CC_{}", target.replace('-', "_"));
        if underscored != exact {
            keys.push(exact);
            keys.push(underscored);
        } else {
            keys.push(exact);
        }
    }
    keys.push("TARGET_CC".to_owned());
    keys.push("CC".to_owned());

    for key in &keys {
        println!("cargo:rerun-if-env-changed={key}");
    }
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");

    for key in &keys {
        if let Some(raw) = env::var_os(key) {
            match raw.to_str() {
                Some(text) if text.trim().is_empty() => continue,
                _ => return raw,
            }
        }
    }
    OsString::from("clang")
}

fn parse_compiler_command(raw: OsString) -> (OsString, Vec<OsString>) {
    let Some(text) = raw.to_str() else {
        return (raw, Vec::new());
    };
    let trimmed = text.trim();
    if Path::new(trimmed).is_file() {
        return (OsString::from(trimmed), Vec::new());
    }
    let mut parts = trimmed.split_ascii_whitespace();
    let program = parts
        .next()
        .map(OsString::from)
        .unwrap_or_else(|| OsString::from("clang"));
    let args = parts.map(OsString::from).collect();
    (program, args)
}

fn warn_probe_failure(program: &OsStr, message: &str) {
    println!("cargo:warning={message}");
    if !Path::new(program).is_absolute() {
        println!("cargo:rerun-if-env-changed=PATH");
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    // Work around pykeio/ort#681 and rust-lang/rust#164915 when thin LTO drops
    // std's ___isPlatformVersionAtLeast symbol referenced by CoreML objects.
    let (program, args) = parse_compiler_command(resolve_compiler());
    let display_program = program.to_string_lossy();
    let output = match Command::new(&program)
        .args(&args)
        .arg("-print-resource-dir")
        .output()
    {
        Ok(output) if output.status.success() => output,
        Ok(output) => {
            warn_probe_failure(
                &program,
                &format!(
                    "Could not resolve clang resource dir via {display_program} -print-resource-dir (status {})",
                    output.status
                ),
            );
            return;
        }
        Err(err) => {
            warn_probe_failure(
                &program,
                &format!(
                    "Could not invoke {display_program} -print-resource-dir for clang_rt.osx: {err}"
                ),
            );
            return;
        }
    };
    let resource_dir = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if resource_dir.is_empty() {
        warn_probe_failure(
            &program,
            &format!("Empty clang resource dir from {display_program} -print-resource-dir"),
        );
        return;
    }
    let darwin_dir = PathBuf::from(resource_dir).join("lib").join("darwin");
    let rt_lib = darwin_dir.join("libclang_rt.osx.a");
    if !rt_lib.is_file() {
        warn_probe_failure(
            &program,
            &format!("Expected libclang_rt.osx.a under {}", darwin_dir.display()),
        );
        return;
    }
    println!("cargo:rerun-if-changed={}", rt_lib.display());
    println!("cargo:rustc-link-search=native={}", darwin_dir.display());
    println!("cargo:rustc-link-lib=clang_rt.osx");
}
