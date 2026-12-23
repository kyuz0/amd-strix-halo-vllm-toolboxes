# vLLM-AMD over two USB4 cables

This experimental recipe serves DeepSeek V4.1 Flash1017, full GLM5.3 REAP25, Qwen3.8 Flash Next FP8 and GLM5.3 Flash NVFP4 on two gfx1151 Gorgon systems with 192 GB unified memory each. It uses the [vLLM-AMD plugin](https://github.com/charlie12345/vLLM-AMD/tree/631bf2a37e61f30b8865b9f3ba1ac933370c8e0d), native safetensors and dual-USB4 tensor parallelism. AI Toolbox Cockpit provides model-specific acquisition, per-node preparation and baseline, DSpark and MTP controls.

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

## Prepare DeepSeek in Cockpit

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

## Prepare full GLM5.3 REAP25 in Cockpit

1. In **Models → Inference engine → vLLM-AMD USB4**, select **GLM5.3 REAP25 MLX 4-bit**. The main checkpoint is pinned to `pipenetwork/GLM-5.3-REAP25-MLX-4bit@7b0dbffaba27d46d7ce8d3b1d83fbeefe98da6a9`.
2. Choose **API node** or **Worker** on the corresponding machine. Leave **Shard placement file** empty to use the tested six-API-shard / 24-worker-shard split. Both nodes need the same placement definition if overriding it. The complete main snapshot is approximately 316.64 GB across the pair, with small metadata files present on both nodes.
3. Choose separate **Original snapshot directory** and **Prepared checkpoint directory** on the same filesystem. Use **Download / Repair**, then **Prepare checkpoint** on each node. Preparation reuses the original native weight files through hardlinks, adds the documented `quantization_config.quant_method=strix_mlx4` to a separate config and creates the peer references. Original config and weights remain intact.
4. Select **GLM5.3 REAP25 DSpark drafter (BF16)** in Models and use **Download / Repair** on both nodes. This separate bundle pins `RedHatAI/GLM-5.3-speculator.dspark@2c78becf7a5fd2128fb74284c850dc0ef2ce46ef` and needs approximately 2.50 GB per node. It contains one unindexed `model.safetensors`, `config.json` and `config.py`; no separate drafter tokenizer is needed.

REAP uses its native MLX 4-bit/group64 weights and the matching BF16 drafter. It does not use DeepSeek's Engram tables.

## Prepare Qwen3.8 Flash Next FP8 in Cockpit

1. In **Models → Inference engine → vLLM-AMD USB4**, select **Qwen3.8 Flash Next FP8**. The native checkpoint is pinned to `Qwen/Qwen3.8-Flash-Next-FP8@7fb48d708ca6cd8eeed8f4db0433be18af96984f`.
2. Choose **API node** or **Worker** on the corresponding machine. With the default placement, the API node stores all 131 native weight shards, approximately 185.52 GB. The worker downloads the ten runtime metadata files and receives its weights over USB4 during loading. An optional shard-placement JSON can distribute the original files between the nodes.
3. Choose separate **Original snapshot directory** and **Prepared checkpoint directory** on the same filesystem, then use **Download / Repair** and **Prepare checkpoint** on each node. Preparation preserves the original config/tokenizer/index, hardlinks locally stored shards and creates the peer references.

The checkpoint includes the vision encoder, PLE tables and embedded MTP weights. Keep all indexed shards; this model does not need a separate drafter or projector download.

## Prepare GLM5.3 Flash NVFP4 in Cockpit

1. In **Models → Inference engine → vLLM-AMD USB4**, select **GLM5.3 Flash NVFP4**. The native checkpoint is pinned to `RedHatAI/GLM-5.3-Flash-NVFP4@6550832d4233ac6159a42a851768349096d8f1ff`.
2. Choose **API node** or **Worker** on the corresponding machine. Default placement stores all eleven native safetensors files on the API node: ten target files plus the indexed `model_mtp.safetensors`. The complete original snapshot is 197,881,159,788 bytes. The worker needs runtime metadata and receives its weight data over USB4 during loading.
3. Choose separate **Original snapshot directory** and **Prepared checkpoint directory** on the same filesystem. Use **Download / Repair**, then **Prepare checkpoint** on each node. Preparation hardlinks local weight files and creates native peer references; it preserves the original checkpoint index and all MTP entries.

This checkpoint uses native NVFP4 target weights and its built-in FP8 MTP head. No separate drafter download is needed.

## Launch the pair

On each node, select **Server Mode → Inference engine → vLLM-AMD USB4**, its pulled image and that node's prepared checkpoint. Set **Node role**, the same **Coordinator address** and **Control port**, each node's **Local address**, **Control interface**, and its **USB4 layout file**. Use a persistent local **Runtime cache directory**.

The DeepSeek profile defaults to 262,144 context tokens, two **Concurrent requests**, 2 GiB KV cache per rank, and **Speculative decoding → DSpark** with four **Draft tokens**. Context remains editable. Choose **Disabled** for baseline decoding. The API bind address/port apply to the API node; use that address for clients after both nodes are ready. Keep both node launches running.

DeepSeek **Images per request** defaults to 128 in Cockpit; set it to 0 for text-only input. Existing explicit saved limits are retained. Both baseline and DSpark served a single image successfully; the configurable allowance is not a measured simultaneous-image capacity. Change the setting on both nodes and restart them to apply it to a running pair.

The tested pair completed actual 262,080-input + 64-output capacity checks in both modes. C1 speed curves covered nine history depths through 65,536 with 2,048 new input and 256 generated tokens; the server's two-request limit is not a C2 capacity measurement. The model owner's larger published context has not been qualified by this recipe.

For full REAP25, select its prepared main checkpoint on each node. Its profile defaults to 65,536 context tokens, two **Concurrent requests**, 7.3125 GiB KV cache per rank, 4,096 batched tokens and **Speculative decoding → DSpark** with eight **Draft tokens**. The separate **Drafter directory** is filled from the Models download; an explicit directory remains editable. Choose **Disabled** for baseline decoding. Both modes retain BF16 KV, sparse MLA attention and the model's `glm47` parsers.

Both REAP modes completed actual 65,280-input + 256-output capacity checks in the published image. REAP's published larger context is separate from this 65,536-window recipe. The 65,536-history speed point plus a new 2,048-token turn and 256-token output exceeds that window; the measured fitting curve ends at 57,344 history tokens. Speed tests use C1 with two repeats; a two-request server limit does not establish two simultaneous full-window requests. Context length remains editable.

For Qwen3.8 Flash Next, select its prepared checkpoint and **Speculative decoding → MTP** with five **Draft tokens**, or **Disabled** for baseline. Cockpit opens with a 262,144-token context, two **Concurrent requests**, 16 GiB KV per rank and 4,096 batched tokens. Both decoding modes completed a cold 261,888-input + 256-output capacity request, with one active client. The source speed recipe uses 131,072 context tokens; enter that value to reproduce the measured curves. **Images per request** defaults to 32; set it to 0 for text-only input. Video input is disabled by the source recipe.

To reproduce the concurrent-client configuration, set **Concurrent requests → 8** on both nodes and **Advanced → Report cache usage → Enabled**, retaining the 131,072-token benchmark context, KV allocation and draft count. Cache reporting adds cached-token counts to each API response. The benchmark clients use four or eight independent requests; the server limit remains eight for both curves.

The fixed-input benchmark uses the model's native thinking defaults and T1 / top-p0.95 / top-k20 / min-p0. Each request adds 2,048 tokens and generates 256, across nine history targets through 65,536 with two repeats. Per-request cache counts include any history suffix that the native cache must recompute.

Both Qwen decoding modes also passed an image-only request through the published image. This demonstrates single-image input; the configured 32-image allowance is not a measurement of 32 simultaneous images. Context and image limits remain editable.

For GLM5.3 Flash, select its prepared checkpoint and **Speculative decoding → MTP** with five **Draft tokens**, or **Disabled** for baseline. The measured source recipe uses 131,072 context tokens, two **Concurrent requests**, 16 GiB KV per rank and 2,048 batched tokens. Both modes retain BF16 compute/KV, sparse MLA attention and `glm47` parsers. Image and video input are disabled by this recipe.

Both GLM Flash modes completed actual 130,816-input + 256-output and cold 1,048,320-input + 256-output capacity requests. Cockpit defaults to the tested 1,048,576-token window. Enter 131,072 to reproduce the source speed recipe. Their matched C1 curves use nine history depths through 65,536, two repeats, exactly 2,048 new input tokens and 256 generated tokens, T1/top-p0.95 and the model's default maximum thinking. PP measures useful appended tokens per client TTFT and includes any native cache restoration or recomputed history; it is separate from cold full-history ingestion.

## 2 × 128 GB Strix Halo notes (Ubuntu 26.04 + GLM5.3 Flash NVFP4)

While the primary qualification above targets two 192 GB Gorgon Halo systems on Linux 7.4-rc5, the published `usb4-…` image also runs `RedHatAI/GLM-5.3-Flash-NVFP4` (`TP=2`, built-in FP8 MTP `k=5`) cleanly on **two 128 GB Strix Halo (`gfx1151`, Radeon 8060S)** nodes (tested on dual Minisforum MS-S1 MAX with rear dual 80 Gbps Intel Barlow Ridge USB4 v2 ports and direct 10GbE MTU 9000 control plane):

- **Ubuntu 26.04 stock kernel:** Official `resolute-updates` ships `linux-image-7.3.0-23-generic` with `CONFIG_USB4_STREAM=m` and `CONFIG_USB4_CONFIGFS=m` (no custom kernel build required). Configure GRUB with `iommu=pt ttm.pages_limit=29360128 ttm.page_pool_size=29360128 kho=off thunderbolt.clx=0` (112 GiB TTM with BIOS UMA at 1 GiB) and keep USB4 NHI PCI `power/control=on`.
- **Mainline Linux 7.3 configfs & Barlow Ridge tuning:** On Linux 7.3, `/sys/kernel/config/thunderbolt/stream/` starts empty; create `<svc>/data{0,1}` directories for each bound service under `/sys/bus/thunderbolt/drivers/thunderbolt_stream/*.*` and write `-1` to `in_hopid` and `out_hopid` to instantiate `/dev/tbstream0..3`. Setting `busy_poll=1` and `throttling=0` on all four channels plus `VLLM_STRIX_USB4_PROGRESS_CPU=15` eliminated ~60,000 Barlow Ridge MSI-X IRQs/s (`5.4M+` → `0` serving IRQs), yielding **`12.0 µs` 8 KiB / `21.2 µs` 48 KiB** in-graph all-reduce and **`9.96 GB/s`** full-duplex aggregate.
- **128 GB memory & launch flags (`GLM5.3 Flash NVFP4`):**
  - Weight footprint is **92.41 GiB/node**. Pass `--safetensors-load-strategy lazy` (avoids ~19 GiB `eager` shard-load RAM spikes) and `VLLM_STRIX_MEM_GUARD_MIN_GIB=3.0` on headless servers.
  - **`KV_CACHE_GB=12`** fits comfortably at `262,144` context (`829,808` BF16 KV tokens / `3.17×` @ `256K`), leaving ~7–10 GiB RAM free per node (`KV_CACHE_GB=8` leaves ~11–14 GiB free and is recommended for `Qwen3.8-Flash-Next-FP8` due to its Vision encoder and 51B PLE runtime footprint).
  - For explicit cable-first striping inside containers without mounting `/sys/kernel/config`, pass `VLLM_STRIX_USB4_DEVICES=/dev/tbstream0,/dev/tbstream2,/dev/tbstream1,/dev/tbstream3`.
  - When downloading checkpoints onto an active 128 GB serving node, set `HF_HUB_DISABLE_XET=1` (avoids `hf_xet`'s ~3.85 GiB RSS spike tripping `strix-mem-guard`).
  - Always stop Rank 0 (Head) first and let Rank 1 exit via the USB4 goodbye handshake to avoid Barlow Ridge `hop deactivation failed` errors.
- **Measured `2 × 128 GB` MS-S1 MAX performance (`RedHatAI/GLM-5.3-Flash-NVFP4`, `TP=2`, MTP `k=5`, `256K` ctx, greedy `T=0`):**
  - **Decode:** **`142.6–143.0 ms/step`** (`29.32 tok/s` code @ `4.20 tok/step`, `25.48 tok/s` math @ `3.64 tok/step`, `29.91 tok/s` post-9.5K decode; ~`33.7 tok/s` at `4.8 tok/step`), up **+25.7%** vs. untuned `busy_poll=0, throttling=8192` (`174.0 ms/step`).
  - **Prefill:** **`536.8 tok/s`** on a fresh 9.5K needle prompt (0% prefix cache hit, 100% exact retrieval).
  - **Compiler cache persistence:** Mounting `/root/.cache/comgr` alongside `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, and `AITER_JIT_DIR` under the persistent cache volume cuts container-recreate engine init from ~20 min cold to **15.7–20.1 s**.
