# Hy4.1-flash-NVFP4 on one DGX Spark

### v1: [RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4) on one box

One box, one model, three commands. [Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) is Tencent's 220B-total /
~12B-active hybrid MoE — 42 language layers (1 dense + 41 latent MoE, 512 routed experts top-16 + 1 shared), sparse
IndexPool MLA + 512-token SWA, Hyper-Connections, Engram n-gram tables, a SigLIP2 vision encoder, 1M-token context,
and a built-in 5-layer DFly2.1 drafter. The RadixArk checkpoint is NVFP4 W4A4 on the routed experts (~211 GiB on disk);
its built-in drafter, vision tower and all non-expert weights stay in source precision.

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
patches: disk-offloaded Engram tables through an async pinned-buffer reader in full CUDA graphs, the DFly2.1 drafter's
linears in NVFP4 W4A16, dynamic draft depth inside full decode graphs, and sparse-MLA / MoE tuning. The details are
compiled into the image and not published.

## Measured

One DGX Spark, image v1, the shipped `recipe.yaml` (6 GiB KV cap, `max-model-len` 100,000, `max-num-seqs` 2):

| | |
|---|---|
| full thinking-on pasture, to its end — **c=1** | **30.0 tok/s** average · 23,871 tokens (18,774 thinking + 5,097 answer) · 800 s · steps/s 6.5 · acceptance 4.60 · first token 5.17 s |
| full thinking-on pasture, to its end — **c=2** | **31.9 tok/s aggregate** · 15.9 tok/s per stream (decode 18.2 per stream) · 43,387 tokens total (21,694 / request) · 1,604 s · steps/s 5.0 · acceptance 3.20 · first token 1.04 s¹ |
| quick thinking-off pasture, final image, **c=1** | 22.9 tok/s · acceptance 3.47 · 2,613 tokens in a 100 s measured window |
| KV pool | 594,651 tokens in the 6 GiB KV cap |
| model weights | 211 GiB on disk · ~93 GiB GPU-resident · 118 GiB Engram tables disk-offloaded |
| context / seats | 100,000-token window configured (native 1,048,576) · up to 2 concurrent requests |

One full pasture request per concurrency level, thinking on, run to completion; both runs had zero repetition
violations. ¹ The c=2 run followed the c=1 run with the same prompt, so its first token benefits from a warm prefix
cache. A 100k-token request needs about 1 GiB of KV.

## Tuning

- **Longer context**: raise `max-model-len` and `kv-cache-memory-bytes` together (the model's native window is 1M;
  1M tokens need about 11 GiB of KV). The Engram tables are disk-offloaded — keep `engram-config` at
  `{"disk_offload": true}` on a 119 GB box.
- **More seats**: raise `max-num-seqs` and add the request sizes to `decode_cudagraph_capture_request_sizes` in
  `compilation-config` (the shipped recipe captures c=1 and c=2); give KV memory accordingly.
- **Draft depth / drafter**: `MBX_DEPTH_MODE: "off"` always drafts 7; `MBX_DFLASH_DRAFT_QUANT: "off"` keeps the
  drafter linears in BF16.
- **Host**: `./tune-host.sh` sets `vm.compaction_proactiveness=0` (needs sudo, shows what it runs first): without it
  the kernel's page compactor stalls a Spark serve by 4–5 s every ~37 s and costs about 10 % throughput.

## License

The checkpoint is a quantized derivative of [tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) and
inherits the [Tencent Hy License](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE). See the
[RadixArk model card](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4) for quantization details and evaluation.

## Credits

Tencent (Hy4.1-flash and the model architecture) · RadixArk (the NVFP4 checkpoint and DFly2.1 drafter) · vLLM ·
FlashInfer · NVIDIA Model Optimizer · recipe and GB10 patches by myllmbox.
