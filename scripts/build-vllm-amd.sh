#!/usr/bin/env bash
# Build on a gfx1151 host; all compilation runs inside the container build.
set -euo pipefail
recipe_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
readonly plugin_revision=631bf2a37e61f30b8865b9f3ba1ac933370c8e0d
readonly image=localhost/vllm-amd:631bf2a-vllm6fd5354-rocm103-20261203
command -v podman >/dev/null
command -v git >/dev/null
build_context="$(mktemp -d "${TMPDIR:-/tmp}/vllm-amd-build.XXXXXX")"
printf 'Retained build context: %s\n' "$build_context"
git -C "$build_context" init
git -C "$build_context" remote add origin https://github.com/charlie12345/vLLM-AMD.git
git -C "$build_context" fetch --depth 1 origin "$plugin_revision"
git -C "$build_context" checkout --detach FETCH_HEAD
test "$(git -C "$build_context" rev-parse HEAD)" = "$plugin_revision"
git -C "$build_context" apply --unidiff-zero --check "$recipe_root/patches/vllm-amd-launcher-json.patch"
git -C "$build_context" apply --unidiff-zero "$recipe_root/patches/vllm-amd-launcher-json.patch"
cp -- "$recipe_root/Dockerfile.vllm-amd" "$build_context/Containerfile.toolbox"
podman build --pull=missing --jobs=1 --build-arg INSTALL_VLLM_ERNIE=0 \
    --file "$build_context/Containerfile.toolbox" --tag "$image" "$build_context"
podman image inspect --format '{{.Id}}' "$image"
