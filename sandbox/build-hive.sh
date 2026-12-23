#!/usr/bin/env bash
# Build the hive binary the Hive scorer uses, from upstream ethereum/hive at the vendor/hive submodule commit plus
# patches/hive/eip-bench.patch (client memory cap, pinned hiveproxy base images). The binary is named after that tree,
# the Hive base tree (eip_bench.workspace.base_trees.hive_tree(), whose name holds the pin and the patch hash):
# $EIPBENCH_WORK/bin/hive-<pin12>+<patch hash>, e.g. bin/hive-e1ad81006c63+73cc16259abc. The Hive scorer runs the binary
# of its own checkout's tree (eip_bench.hive.runner.hive_bin), so checkouts with other Hive bases on one host never
# replace each other's binary.
set -euo pipefail
cd "$(dirname "$0")/.."
W="${EIPBENCH_WORK:-$HOME/eip-bench-work}"
TREE="$(uv run python -c 'from eip_bench.workspace.base_trees import hive_tree; print(hive_tree())')"
BIN="$W/bin/$(basename "$TREE")"
mkdir -p "$W/bin"
(cd "$TREE" && go build -o "$BIN.tmp.$$" .)
mv "$BIN.tmp.$$" "$BIN"
echo "hive: $TREE -> $BIN"
