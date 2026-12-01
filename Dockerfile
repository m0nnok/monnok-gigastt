# Multi-stage build for gigastt
# Build: docker build -t gigastt .
# Run:   docker run -p 9876:9876 gigastt

# --- Builder stage ---
FROM rust:1.88-bookworm AS builder

# ONNX Runtime that `ort` 2.0.0-rc.12 links to (the 1.24 line).
ARG ORT_VERSION=1.24.2
# Where to fetch it. Empty = the official Microsoft.ML.OnnxRuntime package on
# NuGet. A mirror may serve either that .nupkg or a release-style .tgz
# (`<dir>/lib/libonnxruntime.so*`); the format is detected from the content.
ARG ORT_ARCHIVE_URL=
# SHA-256 of the downloaded file, always checked. The default is the NuGet
# package of ORT_VERSION; a different version or mirror must pass its own.
ARG ORT_ARCHIVE_SHA256=782564d3d68e87269ea1812cc94710ad06fe014faf093f01a6f89d0bd58719d3

# `prost-build` (via build.rs) requires `protoc` at compile time; without it
# the build aborts with "prost-build failed to compile proto/onnx.proto".
# `unzip` unpacks the NuGet package.
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl protobuf-compiler unzip && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Avoid ort-sys' CDN downloader during Docker builds: link against the official
# Microsoft build of ONNX Runtime instead. It used to come from the GitHub
# release archive, but the microsoft/onnxruntime repository has answered 404
# since late November 2026. NuGet ships the same libonnxruntime.so, byte for
# byte (1.24.2: sha256 ffc84d48…70ad in both). Stalled connections fail fast
# and retry; ORT_ARCHIVE_URL points at a mirror when NuGet is not reachable.
RUN set -eu; \
    archive_url="${ORT_ARCHIVE_URL:-https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ORT_VERSION}/microsoft.ml.onnxruntime.${ORT_VERSION}.nupkg}"; \
    curl -4 -fsSL \
      --connect-timeout 30 \
      --max-time 600 \
      --retry 8 \
      --retry-delay 5 \
      --retry-max-time 1800 \
      --retry-all-errors \
      --speed-limit 1024 \
      --speed-time 60 \
      "$archive_url" \
      -o /tmp/onnxruntime.pkg; \
    actual_sha256="$(sha256sum /tmp/onnxruntime.pkg | cut -d' ' -f1)"; \
    if [ "$actual_sha256" != "$ORT_ARCHIVE_SHA256" ]; then \
      echo "ONNX Runtime archive checksum mismatch for $archive_url" >&2; \
      echo "  expected $ORT_ARCHIVE_SHA256" >&2; \
      echo "  actual   $actual_sha256" >&2; \
      echo "Another version or mirror needs --build-arg ORT_ARCHIVE_SHA256=<its sha256>." >&2; \
      exit 1; \
    fi; \
    mkdir -p /opt/onnxruntime/lib; \
    if tar -tzf /tmp/onnxruntime.pkg >/dev/null 2>&1; then \
      tar -xzf /tmp/onnxruntime.pkg -C /opt/onnxruntime --strip-components=1; \
    else \
      unzip -q -j -o /tmp/onnxruntime.pkg 'runtimes/linux-x64/native/libonnxruntime.so' -d /opt/onnxruntime/lib; \
      unzip -q -o /tmp/onnxruntime.pkg 'build/native/include/*' -d /tmp/onnxruntime-nupkg; \
      mv /tmp/onnxruntime-nupkg/build/native/include /opt/onnxruntime/include; \
      ln -sf libonnxruntime.so /opt/onnxruntime/lib/libonnxruntime.so.1; \
    fi; \
    test -f /opt/onnxruntime/lib/libonnxruntime.so; \
    rm -rf /tmp/onnxruntime.pkg /tmp/onnxruntime-nupkg

ENV ORT_LIB_LOCATION=/opt/onnxruntime/lib
ENV ORT_PREFER_DYNAMIC_LINK=1

# Dependency-compilation cache: copy manifests + build.rs + proto/ first and
# compile a dummy binary so `cargo build` downloads + builds every transitive
# crate. Subsequent edits to src/ only invalidate the final compilation
# layer, cutting incremental rebuild time from minutes to seconds.
COPY Cargo.toml Cargo.lock build.rs ./
COPY proto/ proto/
COPY docs/openapi.yaml docs/openapi.yaml
RUN mkdir -p src tests && \
    echo 'fn main() {}' > src/main.rs && \
    touch src/lib.rs && \
    touch tests/benchmark.rs && \
    cargo build --release && \
    cargo clean -p gigastt --release && \
    rm -rf src

# Now bring in the actual source and build the real binary.
COPY src/ src/

RUN cargo build --release && \
    strip target/release/gigastt

# --- Model bake stage (runs only when GIGASTT_BAKE_MODEL=1) ---
FROM debian:bookworm-slim AS model-fetcher

ARG GIGASTT_BAKE_MODEL=0

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/target/release/gigastt /usr/local/bin/gigastt
COPY --from=builder /opt/onnxruntime/lib/libonnxruntime.so* /usr/local/lib/
RUN ldconfig

RUN mkdir -p /models && \
    if [ "$GIGASTT_BAKE_MODEL" = "1" ]; then \
        gigastt download --model-dir /models; \
    fi

# --- Runtime stage ---
FROM debian:bookworm-slim

ARG GIGASTT_BAKE_MODEL=0

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/target/release/gigastt /usr/local/bin/gigastt
COPY --from=builder /opt/onnxruntime/lib/libonnxruntime.so* /usr/local/lib/
RUN ldconfig

RUN groupadd -r gigastt && useradd -r -g gigastt gigastt && \
    mkdir -p /home/gigastt/.gigastt/models && chown -R gigastt:gigastt /home/gigastt

# Copy baked model files (only present when GIGASTT_BAKE_MODEL=1)
COPY --from=model-fetcher --chown=gigastt:gigastt /models/. /home/gigastt/.gigastt/models/

USER gigastt

ENV RUST_LOG=gigastt=info
ENV LD_LIBRARY_PATH=/usr/local/lib

EXPOSE 9876

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:9876/health || exit 1

# Download model if not present, then start server.
# `--bind-all` acknowledges that container networking requires listening on
# 0.0.0.0; outside Docker the default `127.0.0.1` bind stays in effect.
ENTRYPOINT ["gigastt"]
CMD ["serve", "--port", "9876", "--host", "0.0.0.0", "--bind-all"]
