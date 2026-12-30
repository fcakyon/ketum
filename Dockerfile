FROM rust:1-slim-trixie AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    g++ \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN cargo build --release --locked --bin ketum-server \
    && mkdir -p /out/bin /out/lib \
    && cp target/release/ketum-server /out/bin/ketum-server \
    && find target/release -maxdepth 1 -name 'libonnxruntime*.so*' -exec cp -P {} /out/lib/ \;

FROM debian:trixie-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /out/bin/ketum-server /usr/local/bin/ketum-server
COPY --from=builder /out/lib/ /usr/local/lib/
RUN ldconfig

ENV MALLOC_ARENA_MAX=2
USER 65532:65532
EXPOSE 8092
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s CMD ["/usr/local/bin/ketum-server", "--healthcheck"]
ENTRYPOINT ["/usr/local/bin/ketum-server"]
