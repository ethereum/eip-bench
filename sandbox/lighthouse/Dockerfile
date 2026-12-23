# Lighthouse toolchain image (eipbench/lighthouse-toolchain:<rust>): the Rust version of the pin (lighthouse/Cargo.toml
# rust-version 1.91) plus what its build scripts need (clang for bindgen, cmake for leveldb/mdbx) and rsync (the scorer
# syncs a candidate tree into the warm one by content). sandbox/lighthouse/build.sh turns it into the scoring image
# eipbench/lighthouse:<pin12> (source + fetched crates + a warm target/), and Dockerfile.agent into the agent image.
ARG RUST_VERSION=1.91.0
FROM rust:${RUST_VERSION}-bookworm
RUN apt-get update \
 && apt-get install -y --no-install-recommends cmake libclang-dev clang rsync \
 && rm -rf /var/lib/apt/lists/*
# CARGO_INCREMENTAL=1 for release builds too: a candidate that touches `types` rebuilds most of the workspace, and
# incremental codegen makes that ~1-2 min instead of ~10 (measured in the scoping report).
ENV CARGO_NET_GIT_FETCH_WITH_CLI=true \
    CARGO_INCREMENTAL=1 \
    CARGO_TARGET_DIR=/target \
    CARGO_TERM_COLOR=never
# common/deposit_contract's build script downloads the deposit contract ABIs from GitHub unless these point at local
# copies (any build that reruns it - a feature set or profile not in the warm target - would fail offline)
COPY deposit_contract/ /opt/deposit_contract/
ENV LIGHTHOUSE_DEPOSIT_CONTRACT_SPEC_URL=file:///opt/deposit_contract/validator_registration.json \
    LIGHTHOUSE_DEPOSIT_CONTRACT_TESTNET_URL=file:///opt/deposit_contract/unsafe_validator_registration.json
WORKDIR /lighthouse
