#!/bin/sh
# The cargo of the Reth + <cl> agent image when <cl> is a Rust client too (Lighthouse; Dockerfile.agent-pair fills in
# the @...@ values): each checkout builds as in its own client's agent image. Inside the <cl> checkout (a directory
# named @CHECKOUT@ that holds a Cargo.toml, as runs/<run>/@CHECKOUT@) cargo runs with <cl>'s setup: toolchain
# @TOOLCHAIN@ (its pin's), cargo home @CARGO_HOME@ (every crate of its lock), target dir @TARGET_DIR@ (its warm
# build; Reth's dir too unless <cl>'s image has another), CARGO_INCREMENTAL as in its image, no job cap. Anywhere else
# with Reth's (the image environment). The directory is the working directory, or the one --manifest-path / -C names.
# A variable the agent set itself (any value but the image's Reth one) is kept; `cargo +<toolchain>` still wins.
dir=$PWD prev=
for a in "$@"; do
  case $prev in
    --manifest-path) dir=$(dirname -- "$a") ;;
    -C) dir=$a ;;
  esac
  case $a in
    --) break ;;
    --manifest-path=*) dir=$(dirname -- "${a#--manifest-path=}") ;;
  esac
  prev=$a
done
case $dir in /*) ;; *) dir=$PWD/$dir ;; esac
d=$dir
while [ -n "$d" ]; do
  if [ "${d##*/}" = "@CHECKOUT@" ] && [ -f "$d/Cargo.toml" ]; then
    [ -n "${RUSTUP_TOOLCHAIN:-}" ] || export RUSTUP_TOOLCHAIN="@TOOLCHAIN@"
    [ "${CARGO_HOME:-}" != "@RETH_CARGO_HOME@" ] || export CARGO_HOME="@CARGO_HOME@"
    [ "${CARGO_TARGET_DIR:-}" != "@RETH_TARGET_DIR@" ] || export CARGO_TARGET_DIR="@TARGET_DIR@"
    if [ "${CARGO_INCREMENTAL-unset}" = "@RETH_INCREMENTAL@" ]; then
      if [ -n "@INCREMENTAL@" ]; then export CARGO_INCREMENTAL="@INCREMENTAL@"; else unset CARGO_INCREMENTAL; fi
    fi
    [ "${CARGO_BUILD_JOBS-unset}" != "@RETH_JOBS@" ] || unset CARGO_BUILD_JOBS
    break
  fi
  d=${d%/*}
done
exec "@CARGO@" "$@"
