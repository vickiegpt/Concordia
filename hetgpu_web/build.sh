#!/usr/bin/env bash
# Builds dist/ptx_wgsl_web.wasm (the PTX -> WGSL translator used by hetgpu.js).
# Needs the wasm32-unknown-unknown Rust target; runs wasm-opt when available.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
target=${CARGO_TARGET_DIR:-$root/target}
cargo build --release -p ptx_wgsl_web --target wasm32-unknown-unknown --manifest-path "$root/Cargo.toml"
mkdir -p "$here/dist"
out="$here/dist/ptx_wgsl_web.wasm"
if command -v wasm-opt >/dev/null; then
  wasm-opt -Oz --strip-debug "$target/wasm32-unknown-unknown/release/ptx_wgsl_web.wasm" -o "$out"
else
  cp "$target/wasm32-unknown-unknown/release/ptx_wgsl_web.wasm" "$out"
fi
cp "$here/hetgpu.js" "$here/dist/hetgpu.js"
ls -l "$here/dist"
