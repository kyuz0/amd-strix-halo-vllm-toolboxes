# vLLM-AMD over two USB4 cables

This experimental recipe serves DeepSeek V4.1 Flash1017 on two gfx1151 Gorgon systems with 192 GB unified memory each. It uses the [vLLM-AMD plugin](https://github.com/charlie12345/vLLM-AMD/tree/631bf2a37e61f30b8865b9f3ba1ac933370c8e0d), native MXFP4/MXFP8 safetensors and adaptive DSpark with four draft tokens. AI Toolbox Cockpit provides the per-node checkpoint preparation, pinned Engram downloads and server controls.

## Host requirements

Use two USB4 cables and Linux's `thunderbolt_stream` driver, with four accessible stream character devices and a reachable Ethernet control interface. The pinned engine documents mainline support with `CONFIG_USB4_STREAM` and `CONFIG_USB4_CONFIGFS`; qualification here used Linux7.4-rc5 with the reviewed custom driver port. Ordinary USB networking does not supply this stream transport. Follow the [engine's pinned host setup guide](https://github.com/charlie12345/vLLM-AMD/blob/631bf2a37e61f30b8865b9f3ba1ac933370c8e0d/README.md#L342-L349) for kernel/configfs setup.

Generate the local layout on each node using the existing public read-only helper, as the account that runs Cockpit:

```bash
curl -fsSL https://raw.githubusercontent.com/hyukudan/strix-halo-usb4-driver/d5de947cb405d30db65f810c9248d825c1bcedc6/tools/lab/usb4stream_describe.py -o "$HOME/usb4stream_describe.py"
python3 "$HOME/usb4stream_describe.py" --output "$HOME/usb4-layout.json" --summary
```

Select that node's `~/usb4-layout.json` in Cockpit. An existing matching `/run/usb4stream-layout.json` is also accepted. The report must show two openable streams on each of two links; it reports the reason if device access or HopID allocation is missing. Each node keeps its own device mapping; the engine's handshake remaps crossed cables.

Podman must be able to use `/dev/kfd`, `/dev/dri`, all four selected stream devices, host networking and host IPC. The Cockpit server uses read-only prepared-model mounts and a separate writable runtime cache. Kernel/module setup is separate from the pulled image.

## Install the published toolbox

The dedicated [build-vllm-amd workflow](../.github/workflows/build-vllm-amd.yml) builds and publishes the experimental image to `docker.io/kyuz0/vllm-therock-gfx1151` under a separate `usb4-…` tag. Each build has a source-commit/run/attempt tag and manifest digest. The normal `vllm-therock-gfx1151:latest` and `:dev` channels are separate installations.

In Cockpit **Toolboxes**, select **vLLM-AMD USB4** and pull its published image on both nodes. Cockpit's entry selects the qualified published digest. Kernel/module setup is a host prerequisite; users do not compile this container themselves.

| Component | Recipe pin |
| --- | --- |
| Plugin | `631bf2a37e61f30b8865b9f3ba1ac933370c8e0d` |
| vLLM | `6fd5354d2ec7a258e84354bf98b892673476a641` |
| ROCm SDK | `10.3.0a20261202` |
| PyTorch | `2.17.0a0+rocm10.3.0a20261202` |
| AITER | `cfd296392661bee433a83e444faf9a52b8173153` |

ROCm/Torch are experimental nightlies. The image is built from the pinned plugin, JSON-launcher patch and `Dockerfile.vllm-amd`; compiler/runtime inventories are retained inside `/opt/provenance`. The optional `scripts/build-vllm-amd.sh` is a maintainer helper for inspecting the source-build path.

## Prepare models in Cockpit

Install or upgrade the normal Cockpit on each node:

```bash
pipx install git+https://github.com/kyuz0/ai-toolbox-cockpit.git
# Existing installation:
pipx upgrade ai-toolbox-cockpit
```

1. Select **AMD Strix Halo**, then **Models → Inference engine → vLLM-AMD USB4** and the DeepSeek V4.1 Flash1017 native checkpoint.
2. Choose **API node** on the coordinator and **Worker** on the other node. Leave shard placement empty for this preparation path. Select separate original-download and prepared-checkpoint directories on each node.
3. Use **Download / repair**, then **Prepare checkpoint** on both nodes. The API node downloads 46 original safetensors shards and five metadata files (307.24 GB), then prepares two native projection files (315 MB total). The worker downloads only five metadata files (13.86 MB) and prepares the peer metadata. Original weight files are reused through hardlinks; place the prepared directory on the same filesystem as the originals.
4. Use **Download Engram tables** on both nodes. Each downloads its own approximately 101.38 GB partition from [the prepared TP2 bundle](https://huggingface.co/kyuz0/DeepSeek-V4.1-Flash-1017-vllm-amd-engram-tp2/tree/c5c129b2c3a8335cb36a691495e9c9d2aa4a302d). Cockpit pins the complete revision and checks the selected partition. No full GGUF extraction input is needed.

Engram tables retain the stock row264 FP8-E4M3 data and E8M0 scales; inference weights remain native safetensors. The approximately 202.76 GB total Engram disk footprint is used through the engine's deferred NVMe path and is not an additional fully resident RAM allocation.

## Launch the pair

On each node, select **Server Mode → Inference engine → vLLM-AMD USB4**, its locally built image and that node's prepared checkpoint. Set **Node role**, the same **Coordinator address** and **Control port**, each node's **Local address**, **Control interface**, and its **USB4 layout file**. Use a persistent local **Runtime cache directory**.

The DeepSeek profile defaults to 262,144 context tokens, two **Concurrent requests**, 2 GiB KV cache per rank, and **Speculative decoding → DSpark** with four **Draft tokens**. Context remains editable. Choose **Disabled** for baseline decoding. The API bind address/port apply to the API node; use that address for clients after both nodes are ready. Keep both node launches running.

The tested pair completed actual 262,080-input + 64-output capacity checks in both modes. C1 speed curves covered nine history depths through 65,536 with 2,048 new input and 256 generated tokens; the server's two-request limit is not a C2 capacity measurement. The model owner's larger published context has not been qualified by this recipe.
