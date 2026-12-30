#!/usr/bin/env bash
set -euo pipefail

# Build, archive, extract, and smoke-test ketum-server for a release target.
TAG="${1:?usage: package-server.sh <tag> <target>}"
TARGET="${2:?usage: package-server.sh <tag> <target>}"
EXPECTED_VERSION="ketum-server ${TAG#v}"

cargo build --release --locked --bin ketum-server

STAGE="dist/ketum-server-${TAG}-${TARGET}"
ARCHIVE="${STAGE}.tar.gz"
rm -rf "$STAGE" "$ARCHIVE"
mkdir -p "$STAGE"
cp target/release/ketum-server LICENSE "$STAGE/"
find target/release -maxdepth 1 \( -name 'libonnxruntime*.so*' -o -name 'libonnxruntime*.dylib*' \) -exec cp -P {} "$STAGE/" \;
tar -C dist -czf "$ARCHIVE" "ketum-server-${TAG}-${TARGET}"

TEST_DIR="$(mktemp -d)"
PID=""
cleanup() {
  if [ -n "$PID" ]; then
    kill "$PID" 2> /dev/null || true
    wait "$PID" 2> /dev/null || true
  fi
  rm -rf "$TEST_DIR"
}
trap cleanup EXIT

tar -C "$TEST_DIR" -xzf "$ARCHIVE"
BIN="${TEST_DIR}/ketum-server-${TAG}-${TARGET}/ketum-server"
ACTUAL="$("$BIN" --version)"
if [ "$ACTUAL" != "$EXPECTED_VERSION" ]; then
  echo "Unexpected version output: ${ACTUAL} (expected ${EXPECTED_VERSION})" >&2
  exit 1
fi

"$BIN" --rules-only --host 127.0.0.1 --port 18096 > "${TEST_DIR}/server.log" 2>&1 &
PID=$!
for _ in $(seq 1 50); do
  curl -sf http://127.0.0.1:18096/health > /dev/null && break
  sleep 0.1
done
curl -sf http://127.0.0.1:18096/health | grep -q '"protocol_version":3'
curl -sf http://127.0.0.1:18096/redact -H 'Content-Type: application/json' \
  -d '{"text":"api_key=sk-release-probe-123"}' | grep -q '\[SECRET_1\]'

echo "Packaged and verified ${ARCHIVE}"
