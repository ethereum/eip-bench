# syntax=docker/dockerfile:1
# Agent + scoring image for the geth tasks. Native platform of the Docker host (build.sh picks it).
# Build with sandbox/build.sh, which exports the pinned geth commit (no .git, no junk) as the
# named build context "geth". Network is needed ONLY at build time.
FROM golang:1.25.14-bookworm

ENV GOTOOLCHAIN=local \
    GOFLAGS=-mod=readonly \
    GOPROXY=off \
    GONOSUMDB='*' GOSUMDB=off \
    GOCACHE=/opt/gocache \
    GOMODCACHE=/opt/gomod \
    CGO_ENABLED=1 \
    GIT_AUTHOR_NAME=bench GIT_AUTHOR_EMAIL=bench@example.invalid \
    GIT_COMMITTER_NAME=bench GIT_COMMITTER_EMAIL=bench@example.invalid

COPY --from=geth src /work/go-ethereum
WORKDIR /work/go-ethereum

# Module cache (the only networked step), then a baseline git commit so agent diffs are visible.
RUN GOPROXY=https://proxy.golang.org GOFLAGS=-mod=mod go mod download \
 && git init -q -b base . \
 && git add -A \
 && GIT_AUTHOR_DATE=2000-01-01T00:00:00Z GIT_COMMITTER_DATE=2000-01-01T00:00:00Z \
    git commit -q -m baseline \
 && git rev-parse HEAD > /opt/BASE_COMMIT \
 && cp -a .git /opt/base.git   # diff reference the agent's work tree does not control

# Warm the build cache with exactly what the gate builds, and compile (and, for the test cache,
# run) the gate's test packages so the scoring run is incremental. GATE_PKGS must match
# eip_bench.scorers.gate.DEFAULT_TEST_PKGS.
ARG GATE_PKGS="./..."
ARG GATE_EXCLUDE="^github.com/ethereum/go-ethereum/accounts/abi/abigen$"
RUN go build ./cmd/evm ./cmd/geth \
 && PKGS=$(go list ${GATE_PKGS} | grep -vE "${GATE_EXCLUDE}") \
 && go test -count=1 -run '^$' ${PKGS} \
 && (go test ${PKGS} > /opt/baseline-gotest.log 2>&1; grep -c '^ok' /opt/baseline-gotest.log; grep '^FAIL' /opt/baseline-gotest.log || true)

RUN mkdir -p /work/fixtures-visible
