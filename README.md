# Hy4.1-flash-NVFP4 on one DGX Spark

### v1.1: [RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4) on one box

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

`myllmbox/hy41-flash-nvfp4-vllm:v1.1`
(`sha256:578fb70d19dc760c9f8ac402b7881f2f5960f5e46115f95e0b2d81d3c804dff1`) — the official Hy4.1-flash vLLM image
(`vllm/vllm-openai:hy41-flash`, vLLM `0.1.dev28226+gfb3ddf7fb.d20261222`, torch 2.14 + CUDA 13.0) with our GB10 (SM121)
patches (Engram disk-offload, dense-layer acceleration on by default, draft-depth and graph/kernel tuning). The
details are compiled into the image and not published.

## Measured

One DGX Spark, image v1.1, the shipped `recipe.yaml`:

| | v1.1 |
|---|---|
| thinking-on request (pasture), c=1: thinking / answer / peak | **21 / 52 / 66** tok/s |
| code (TypeScript): c=1 / c=2 | **16 / 23** tok/s* |
| mixed: c=1 / c=2 | **22 / 33** tok/s |
| max context per request | **400,000** tokens (model: 1,048,576) |
| KV pool | **638,451** tokens (1.6× 400k requests) |
| prefill, 256k-token prompt | **1,487** tok/s (176.3 s) |
| first token, 1k prompt | **0.86 s** warm · 1.82 s cold |
| same 256k prompt again (prefix cache) | **0.85 s** first token |

Full v1.1 thinking-on pasture, c=1: **35,240 tokens** (29,520 thinking + 5,719 answer) in **1,539 s**, average
**22.9 tok/s**, peak **66.5**, acceptance 2.56, zero repetition violations. Cold prefill scales flat to 256k
(256k prompt 176.3 s at 1,487 tok/s; cached first token 0.85 s; decode at 256k 20.5 tok/s).

**Throughput** (tok/s; thinking off, every stream kept busy, 300-s windows, 3 runs each)

| prompt | c=1 | c=2 |
|---|---:|---:|
| mixed (code + explanation) | **22** | **33** |
| structured output (JSON schema, strict) | **19**\* | **27**\* |
| long prose (7,000-word story) | **13**\* | **20**\* |
| code (TypeScript, 93 assertions) | **16**\* | **23**\* |

\* measured on v1; not yet re-run after v1.1. v1.1 full thinking-on pasture c=2 was not re-run (v1: 31.9 tok/s
aggregate / 15.9 per stream, acceptance 3.20).

## Tuning

- **Longer context**: raise `max-model-len` and `kv-cache-memory-bytes` together (the model's native window is 1M;
  1M tokens need about 10 GiB of KV). The Engram tables are disk-offloaded — keep `engram-config` at
  `{"disk_offload": true}` on a 119 GB box.
- **More seats**: raise `max-num-seqs` and add the request sizes to `decode_cudagraph_capture_request_sizes` in
  `compilation-config` (the shipped recipe captures c=1 and c=2); give KV memory accordingly.
- **Dense-layer acceleration**: on by default via `MBX_DENSE_QUANT`; set `"off"` for pure BF16.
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
