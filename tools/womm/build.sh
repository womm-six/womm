#!/bin/bash
# Build womm's larp.exe from this source tree the way the release was built, so the result can be compared
# with the release's larp.exe (see "Verify it" in README.md).
#
# Needs: rustup (the toolchain in rust-toolchain.toml is picked up by itself), cargo-xwin 0.24.2, LLVM/clang
# with lld-link, and dxc (DirectX shader compiler) on the path. An identical larp.exe also needs the same
# versions as the release build: see WOMM-BUILD.txt in the release zip.
#
# Usage: tools/womm/build.sh            (from anywhere; the exe lands in target-womm/.../release/larp.exe)
set -euo pipefail
SRC=$(cd "$(dirname "$0")/../.." && pwd)
cd "$SRC"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$SRC/target-womm}
CARGO_HOME_DIR=${CARGO_HOME:-$HOME/.cargo}
RUSTUP_HOME_DIR=${RUSTUP_HOME:-$HOME/.rustup}
XWIN_DIR=${XWIN_CACHE_DIR:-$HOME/.cache/cargo-xwin}
# Paths that end up in the exe (panic messages, debug info) are rewritten to fixed ones, so where you
# build does not change the result. Later prefixes win over earlier ones.
REMAP="--remap-path-prefix=$HOME=/build"
REMAP="$REMAP --remap-path-prefix=$CARGO_TARGET_DIR=/build/target"
REMAP="$REMAP --remap-path-prefix=$SRC=/build/larp"
REMAP="$REMAP --remap-path-prefix=$CARGO_HOME_DIR/git/checkouts=/cargo/git"
REMAP="$REMAP --remap-path-prefix=$CARGO_HOME_DIR/registry/src=/cargo/registry"
for reg in "$CARGO_HOME_DIR"/registry/src/*/; do
  [[ -d $reg ]] && REMAP="$REMAP --remap-path-prefix=${reg%/}=/cargo/registry"
done
REMAP="$REMAP --remap-path-prefix=$RUSTUP_HOME_DIR/toolchains=/rustup/toolchains"
REMAP="$REMAP --remap-path-prefix=$XWIN_DIR=/xwin"
export RUSTFLAGS="-C target-cpu=x86-64-v3 -C link-arg=/Brepro $REMAP"
export CARGO_PROFILE_RELEASE_LTO=fat CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 LARP_BUILD_LTO=fat-cgu1
export LARP_BUILD=womm-rc3 LARP_COMMIT=womm-rc3
export SOURCE_DATE_EPOCH=1767225600 TZ=UTC
cargo xwin build --locked --profile release --target x86_64-pc-windows-msvc -p larp
EXE=$CARGO_TARGET_DIR/x86_64-pc-windows-msvc/release/larp.exe
echo
sha256sum "$EXE"
