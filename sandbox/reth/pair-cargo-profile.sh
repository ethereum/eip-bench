# /etc/profile.d of the Reth + <cl> agent image (Dockerfile.agent-pair): /etc/profile resets PATH in login shells
# (`bash -lc`) and zz-eipbench-toolchains.sh then puts rustup's cargo first, so put the pair cargo (pair-cargo.sh) back
# in front of it, as in the image environment.
case ":$PATH:" in
  ":/opt/eipbench/bin:"*) ;;
  *) PATH="/opt/eipbench/bin:$PATH" ;;
esac
export PATH
