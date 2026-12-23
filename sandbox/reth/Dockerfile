# syntax=docker/dockerfile:1
# Scoring image of the Reth client: eipbench/reth:alloy-<hash12> (eip_bench.clients.reth.IMAGE). Build with
# sandbox/reth/build.sh, which passes the five base trees (reth, evm2, alloy-hardforks, alloy, reth-core at their pins +
# scaffold patches, eip_bench.clients.source.export_repo) as the named build contexts "reth", "evm2", "alloy-hardforks",
# "alloy" and "reth-core", and the harness's cargo config (eip_bench.clients.reth.CARGO_CONFIG) as "cargo-config".
# Network is needed ONLY at build time (cargo fetch).
#
# The trees sit at /work/{reth,evm2,alloy-hardforks,alloy,reth-core} (reth's [patch] section points at ../evm2 and
# ../alloy-hardforks; /work/.cargo/config.toml patches crates.io's alloy-* and reth's reth-core crates with ../alloy and
# ../reth-core for every workspace under /work), and one target dir /opt/target is warmed with exactly what scoring
# builds (eip_bench.clients.reth):
#   release   cargo build --release -p reth -p eest-runner (node features, jit off)   -> direct, resource, attacks, Hive
#   gate      cargo test --no-run of the reth core crates, and of evm2 + evm2-eest (lib) in the evm2 workspace
# A candidate's gated trees are synced over /work with `rsync -c` (checksum: unchanged files keep their mtimes), so
# cargo rebuilds only what the patch changed and what depends on it.
# Debian bookworm on purpose: the binaries also run in the geth scoring image (golang:*-bookworm, glibc 2.36), which the
# shared resource scorer runs every fixture in.
FROM rust:1.96-bookworm

RUN apt-get update -qq \
 && apt-get install -y --no-install-recommends clang libclang-dev cmake m4 pkg-config git rsync jq ca-certificates \
 && rm -rf /var/lib/apt/lists/*

ENV CARGO_HOME=/usr/local/cargo \
    CARGO_TARGET_DIR=/opt/target \
    CARGO_INCREMENTAL=0 \
    CARGO_BUILD_JOBS=8 \
    CARGO_NET_GIT_FETCH_WITH_CLI=true \
    CARGO_TERM_COLOR=never \
    VERGEN_GIT_SHA=c09a02d4e03657d443d63ccdf2a50b2307fa5791 VERGEN_GIT_DESCRIBE=v2.11.0-eipbench VERGEN_GIT_DIRTY=false
# ^ reth-node-core's build script (vergen) needs git facts; the trees here are exports without .git

COPY --from=reth / /work/reth
COPY --from=evm2 / /work/evm2
COPY --from=alloy-hardforks / /work/alloy-hardforks
COPY --from=alloy / /work/alloy
COPY --from=reth-core / /work/reth-core

# The only networked steps: every crate the workspaces scoring builds in lock (reth, evm2, alloy-hardforks; alloy and
# reth-core are built only as reth's dependencies). reth's own lock first, as it stands (crates.io alloy, reth-core from
# git); then the cargo config, under which each workspace resolves again: path alloy / reth-core (their lock entries
# lose source and checksum), and the evm2 revision reth-core's manifest names, which cargo has to fetch to resolve that
# dependency to the patched ../evm2. evm2's lock gains its alloy-hardforks [patch] (resolved here once); alloy-hardforks
# has no lock of its own (not --locked after generating one: it records the config's patches its graph leaves unused).
# A candidate tree's lock is resolved the same way, offline, in each container.
# Not --locked: the protected scaffold patches add dependency edges to reth's test crates (#155's ef-tests engine check
# takes `workspace = true` crates that are already in the lock), which --locked refuses to record ("cannot update the
# lock file"). Recording them adds no crate and moves no version: the build stops if any locked package's name,
# version or source changed.
RUN cd /work/reth && grep -E '^(name|version|source) = ' Cargo.lock > /tmp/lock.base \
 && cargo fetch \
 && grep -E '^(name|version|source) = ' Cargo.lock > /tmp/lock.now \
 && { cmp -s /tmp/lock.base /tmp/lock.now || { echo "reth Cargo.lock: locked packages changed"; diff /tmp/lock.base /tmp/lock.now | head -40; exit 1; }; } \
 && rm /tmp/lock.base /tmp/lock.now
COPY --from=cargo-config config.toml /work/.cargo/config.toml
RUN cd /work/reth && cargo fetch \
 && cd /work/evm2 && cargo fetch \
 && cd /work/alloy-hardforks && cargo generate-lockfile && cargo fetch
ENV CARGO_NET_OFFLINE=true

# reth's default features minus jit (LLVM) and otlp/otlp-logs (telemetry): js-tracer stays, as in upstream reth and in
# geth, whose JS tracers are built in (2026-12-01: without it every `debug_trace*` call with a JS tracer failed with
# "JS Tracer is not enabled" on every Reth candidate: block-warm-sets' m10_trace_block_js_tracer)
ARG RETH_FEATURES="reth/jemalloc,reth/asm-keccak,reth/keccak-cache-global,reth/gmp,reth/min-trace-logs,reth/portable,reth/js-tracer"
ARG RETH_CORE="reth-chainspec reth-ethereum-forks reth-evm-ethereum reth-ethereum-consensus reth-payload-primitives reth-transaction-pool reth-rpc-engine-api reth-ethereum-payload-builder"
ENV RETH_FEATURES=${RETH_FEATURES} RETH_CORE=${RETH_CORE}

# release: the node and the fixture runner, one invocation (one feature resolution, shared artifacts)
RUN cd /work/reth && cargo build --release -p reth -p eest-runner --no-default-features --features "$RETH_FEATURES" \
 && mkdir -p /opt/stock && cp /opt/target/release/reth /opt/target/release/eest-runner /opt/stock/
# gate: the test binaries of the core set (dev profile), then evm2's own lib tests
RUN cd /work/reth && cargo test --no-run --tests $(printf -- '-p %s ' $RETH_CORE)
RUN cd /work/evm2 && cargo test --no-run -p evm2 -p evm2-eest --lib \
 && cd /work/alloy-hardforks && cargo test --no-run

RUN git config --system safe.directory '*'
WORKDIR /work/reth
