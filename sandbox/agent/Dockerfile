# syntax=docker/dockerfile:1
# Agent image (Terminal-Bench style): one container per agent attempt, see src/eip_bench/runtime/agent_sandbox.py.
# Build with sandbox/build-agent.sh (native platform, host uid/gid, pinned CLI versions).
# Network is needed ONLY at build time. At run time the container sits on an internal Docker network whose only egress
# is the allowlist proxy (sandbox/agent-proxy), and Go works offline from the module/build caches baked in here.
ARG GO_VERSION=1.26.10
ARG NODE_VERSION=22.21.1
FROM node:${NODE_VERSION}-bookworm-slim AS node

FROM golang:${GO_VERSION}-bookworm
ARG AGENT_UID=1000
ARG AGENT_GID=1000
ARG CLAUDE_CODE_VERSION
ARG CODEX_VERSION

RUN apt-get update \
 && apt-get install -y --no-install-recommends tmux python3 procps psmisc less ripgrep jq file unzip xz-utils patch \
 && rm -rf /var/lib/apt/lists/*

COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
 && npm install -g --no-fund --no-audit "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" \
      ${CODEX_VERSION:+"@openai/codex@${CODEX_VERSION}"} \
 && npm cache clean --force \
 && claude --version

# Non-root agent user with the HOST's uid/gid (build-agent.sh passes them): files it creates on the bind-mounted run dir
# are owned by the harness user on native Linux Docker (Colima maps them to the host user anyway). Group may already
# exist (macOS gid 20 = Debian dialout): reuse it. Caches are created here, non-recursively, owned by the agent.
RUN test "$AGENT_UID" != 0 \
 && (getent group "$AGENT_GID" >/dev/null || groupadd -g "$AGENT_GID" agent) \
 && useradd -m -u "$AGENT_UID" -g "$AGENT_GID" -s /bin/bash agent \
 && mkdir -p /opt/gomod /opt/gocache /run/eipbench \
 && chown "$AGENT_UID:$AGENT_GID" /opt/gomod /opt/gocache \
 && git config --system safe.directory '*' \
 && git config --system user.name agent && git config --system user.email agent@example.invalid
# Login shells (Codex runs every command as `bash -lc`) reset PATH from /etc/profile, which dropped go, prysm-gen (and
# the derived images' cargo) so agents saw "go: command not found" / "cargo: command not found". Put the toolchains back for them.
RUN printf '%s\n' \
      'for d in /usr/local/go/bin /usr/local/cargo/bin /opt/prysm-gen/bin; do' \
      '  [ -d "$d" ] && case ":$PATH:" in *":$d:"*) ;; *) PATH="$d:$PATH" ;; esac' \
      'done' 'export PATH' > /etc/profile.d/zz-eipbench-toolchains.sh

ENV GOTOOLCHAIN=local \
    GOFLAGS=-mod=mod \
    GOPROXY=off \
    GOSUMDB=off GONOSUMDB='*' \
    GOMODCACHE=/opt/gomod \
    GOCACHE=/opt/gocache \
    CGO_ENABLED=1 \
    LANG=C.UTF-8 \
    DISABLE_AUTOUPDATER=1

USER agent
WORKDIR /home/agent

# Module caches for every geth / Prysm base commit of tasks/*/task.yaml (build context "mods": one go.mod + go.sum per
# distinct go.sum). The only networked step.
RUN --mount=type=bind,from=mods,target=/mods \
    for d in /mods/*/; do \
      echo "go mod download: $d"; \
      (cd "$d" && GOPROXY=https://proxy.golang.org GOFLAGS=-mod=mod go mod download) || exit 1; \
    done \
 && du -sh /opt/gomod

# Build cache: compile what agents build and test first (geth evm/geth + core tests, Prysm beacon-chain/validator + core
# tests) from the base trees (build context "warm", bind-mounted read-only, never copied into the image). Dependencies
# hit this cache from any checkout path; the main module's own packages are keyed by directory and rebuild once.
# (`-exec /bin/true`: compile and link the test binaries without running them.)
ARG WARM=1
RUN --mount=type=bind,from=warm,target=/warm \
    if [ "$WARM" = 1 ]; then \
      set -e; export GOFLAGS=-mod=readonly; \
      w() { "$@" > /tmp/warm.log 2>&1 || { tail -40 /tmp/warm.log; exit 1; }; }; \
      cd /warm/geth; w go build -o /tmp/warm-bin/ ./cmd/evm ./cmd/geth; \
      w go test -count=1 -exec /bin/true ./core/...; \
      cd /warm/prysm; w go build -o /tmp/warm-bin/ ./cmd/beacon-chain ./cmd/validator; \
      w go test -count=1 -exec /bin/true ./beacon-chain/core/... ./config/params/... ./consensus-types/...; \
      rm -rf /tmp/warm-bin /tmp/warm.log; du -sh /opt/gocache; \
    fi

# Prysm code generation, offline (`prysm-gen proto ssz` in the Prysm checkout = Prysm's own `make gen proto ssz`): build/gen
# of the stock BenchFork tree with prysm-gen-offline.patch, which only lets it take the two inputs it would otherwise
# fetch from env vars. Both are prepared here at exactly the pins build/gen/proto.go names: the googleapis protos
# (googleapisPin, checked against googleapisSHA256) and protoc-gen-go-cast (castPin) + protoc-gen-go (protobufGoVer), built
# as its buildProtoPlugins builds them. `go tool ssz` (methodical-ssz), `go tool mockgen` and goimports come from Prysm's
# go.mod (module cache above). The second step regenerates the whole stock tree with no network and fails the build
# unless the output is byte-identical to the checked-in .pb.go / .ssz.go files (it also warms the build cache).
USER root
RUN mkdir -p /opt/prysm-gen && chown "$AGENT_UID:$AGENT_GID" /opt/prysm-gen
USER agent
RUN --mount=type=bind,from=warm,target=/warm --mount=type=bind,source=prysm-gen-offline.patch,target=/tmp/prysm-gen-offline.patch \
    set -eu; g=/warm/prysm/build/gen/proto.go; \
    pin() { sed -n "s/^[[:space:]]*$1[[:space:]]*=[[:space:]]*\"\(.*\)\"/\1/p" "$g"; }; \
    cast=$(pin castPin); pb=$(pin protobufGoVer); gapi=$(pin googleapisPin); gsha=$(pin googleapisSHA256); \
    echo "prysm-gen pins: cast $cast protobuf-go $pb googleapis $gapi"; \
    test -n "$cast" && test -n "$pb" && test -n "$gapi" && test -n "$gsha"; \
    curl -fsSL -o /tmp/gapi.zip "https://github.com/googleapis/googleapis/archive/$gapi.zip"; \
    echo "$gsha  /tmp/gapi.zip" | sha256sum -c -; \
    unzip -q /tmp/gapi.zip "googleapis-$gapi/google/api/annotations.proto" "googleapis-$gapi/google/api/http.proto" -d /tmp/gapi; \
    mkdir -p /opt/prysm-gen/googleapis /opt/prysm-gen/bin; mv "/tmp/gapi/googleapis-$gapi/google" /opt/prysm-gen/googleapis/; \
    m=/tmp/pluginmod; mkdir -p $m; \
    printf 'module pluginbuild\ngo 1.23\nrequire github.com/prysmaticlabs/protoc-gen-go-cast %s\nrequire google.golang.org/protobuf %s\n' "$cast" "$pb" > $m/go.mod; \
    (cd $m && GOPROXY=https://proxy.golang.org go build -o /opt/prysm-gen/bin/protoc-gen-go-cast github.com/prysmaticlabs/protoc-gen-go-cast \
           && GOPROXY=https://proxy.golang.org go build -o /opt/prysm-gen/bin/protoc-gen-go google.golang.org/protobuf/cmd/protoc-gen-go); \
    s=/tmp/prysm-gen-src; mkdir -p $s/build $s/third_party; cp /warm/prysm/go.mod /warm/prysm/go.sum $s/; \
    cp -R /warm/prysm/third_party/go-bip39 $s/third_party/; cp -R /warm/prysm/build/gen $s/build/; rm -f $s/build/gen/*_test.go; \
    (cd $s && patch -p1 < /tmp/prysm-gen-offline.patch && go build -o /opt/prysm-gen/bin/prysm-gen ./build/gen); \
    rm -rf /tmp/gapi.zip /tmp/gapi $m $s
ENV PATH=/opt/prysm-gen/bin:$PATH \
    PRYSM_GEN_GOOGLEAPIS=/opt/prysm-gen/googleapis \
    PRYSM_GEN_PLUGINS=/opt/prysm-gen/bin
RUN --network=none --mount=type=bind,from=warm,target=/warm \
    set -eu; v=/tmp/prysm-gen-verify; cp -R /warm/prysm $v; cd $v; \
    git init -q && git add -A && git commit -qm stock; \
    prysm-gen --mode=force proto ssz > /tmp/prysm-gen.log 2>&1 || { tail -40 /tmp/prysm-gen.log; exit 1; }; \
    rm -f .gen-cache.json; \
    if [ -n "$(git status --porcelain)" ]; then git status --porcelain | head -20; echo "prysm-gen: output differs from the checked-in files" >&2; exit 1; fi; \
    cd / && rm -rf $v /tmp/prysm-gen.log

ENV HOME=/home/agent
CMD ["sleep", "infinity"]
