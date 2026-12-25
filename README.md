# Hy4.1-flash-NVFP4 on one DGX Spark

### v1: [RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4) on one box

One box, one model, three commands. [Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) is Tencent's 220B-total /
~12B-active hybrid MoE — 42 language layers (1 dense + 41 latent MoE, 512 routed experts top-16 + 1 shared), sparse
IndexPool MLA + 512-token SWA, Hyper-Connections, Engram n-gram tables, a SigLIP2 vision encoder, 1M-token context,
and a built-in 5-layer DFly2.1 drafter. The RadixArk checkpoint is ~211 GiB on disk; its built-in drafter, vision tower
and all non-expert weights stay in source precision.

```
git clone https://github.com/myllmbox/Hy4.1-flash-NVFP4-recipe
cd Hy4.1-flash-NVFP4-recipe
./run.sh
```

One DGX Spark (119 GB usable unified memory) with Docker is all it needs. The first run downloads the checkpoint
(~212 GB; accept the model license on Hugging Face and have a token via `HF_TOKEN` or `hf auth login`), then boots in
a few minutes. The 118 GiB Engram tables stay on disk and are read as lookups; only ~93 GiB of weights is GPU-resident.
API on `http://<box>:8000/v1`; `./stop.sh` stops, `./view.sh` follows the log.

## What is in the image

`myllmbox/hy41-flash-nvfp4-vllm:v1`
(`sha256:1e5809beadbca7e189c54dc8fe90f4444566351ff5760be3c93544607a15a27b`) — the official Hy4.1-flash vLLM image
(`vllm/vllm-openai:hy41-flash`, vLLM `0.1.dev28226+gfb3ddf7fb.d20261222`, torch 2.14 + CUDA 13.0) with our GB10 (SM121)
patches (Engram disk-offload, draft-depth and graph/kernel tuning). The details are compiled into the image and not
published.

## Measured

One DGX Spark, image v1, the shipped `recipe.yaml`:

| | v1 |
|---|---|
| thinking-on request (pasture), c=1: thinking / answer / peak | **27 / 50 / 60** tok/s |
| thinking-on request (pasture), c=2: per stream thinking / answer / peak | **14 / 45 / 32** tok/s (aggregate peak **64**) |
| code (TypeScript): c=1 / c=2 | **16 / 23** tok/s |
| mixed: c=1 / c=2 | **17 / 24** tok/s |
| max context per request | **400,000** tokens (model: 1,048,576) |
| KV pool | **594,651** tokens (1.5× 400k requests) |
| prefill, 8k-token prompt | **238** tok/s (35.3 s) |
| first token, 1k prompt | **1.60 s** warm · 5.93 s cold |
| same 8k prompt again (prefix cache) | **0.98 s** first token |

**Throughput** (tok/s; thinking off, every stream kept busy, 300-s windows, 3 runs each)

| prompt | c=1 | c=2 |
|---|---:|---:|
| mixed (code + explanation) | **17** | **24** |
| structured output (JSON schema, strict) | **19** | **27** |
| long prose (7,000-word story) | **13** | **20** |
| code (TypeScript, 93 assertions) | **16** | **23** |

Full thinking-on pasture requests run to their end: c=1 23,871 tokens in 800 s (23,871 tokens, acceptance 4.60); c=2
43,387 tokens total in 1,604 s (acceptance 3.20); both with zero repetition violations. The c=2 run followed c=1 with
the same prompt, so its first token benefits from a warm prefix cache.

## Tuning

- **Longer context**: raise `max-model-len` and `kv-cache-memory-bytes` together (the model's native window is 1M;
  1M tokens need about 11 GiB of KV). The Engram tables are disk-offloaded — keep `engram-config` at
  `{"disk_offload": true}` on a 119 GB box.
- **More seats**: raise `max-num-seqs` and add the request sizes to `decode_cudagraph_capture_request_sizes` in
  `compilation-config` (the shipped recipe captures c=1 and c=2); give KV memory accordingly.
- **Draft depth**: `MBX_DEPTH_MODE: "off"` always drafts 7.
- **Host**: `./tune-host.sh` sets `vm.compaction_proactiveness=0` (needs sudo, shows what it runs first): without it
  the kernel's page compactor stalls a Spark serve by 4–5 s every ~37 s and costs about 10 % throughput.

## License

The checkpoint is a derivative of [tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) and
inherits the [Tencent Hy License](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE). See the
[RadixArk model card](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4) for details and evaluation.

## Credits

Tencent (Hy4.1-flash and the model architecture) · RadixArk (the model checkpoint and DFly2.1 drafter) · vLLM ·
FlashInfer · NVIDIA Model Optimizer · recipe and GB10 patches by myllmbox.
