# Anvit More - ML Systems · GPU Kernels · Applied RL

ML engineer focused on the systems layer: how models run fast, how decisions get made under uncertainty, how inference holds up in production.

---

## What I build

**GPU kernel engineering** — custom Triton kernels for LLM primitives, benchmarked against PyTorch baselines on real hardware.

| Kernel | Speedup | Peak throughput |
|---|---|---|
| Fused Bias + GELU | **14.65×** | 172 GB/s |
| FlashAttention (T=2048) | **2.52×** | 11.4 GB/s |
| Fused AdamW (50M params) | **3.45×** | 177 GB/s |
| Inference attention (B=2) | **3.94×** | 95 GB/s |

→ [`triton-llm-kernels`](https://github.com/anviit/triton-llm-kernels) — RMSNorm, LayerNorm, FlashAttention, fused AdamW, inference attention. Every kernel validated against fp32 reference, benchmarked with `triton.testing.do_bench`.

---

**Quantised attention inference** — Triton causal attention + a fused INT8 dequant-GEMM kernel, profiled and measured on a 6 GB RTX 4050 Laptop.

| Result | Value |
|---|---|
| Attention vs PyTorch (B=1–2, H=4–8, T=128–512) | **2.0–4.9×** faster |
| INT8 linear at decode sizes (M=1–16) vs fp16 cuBLAS | **1.55–1.95×** faster (large-M prefill ≈ parity, 0.91–1.11×) |
| INT8 weight storage | **2×** smaller than fp16, <1% error |
| Mini transformer block (attention + INT8 linear) | **3.7×** faster, **38%** less peak VRAM |
| Phi-3 Mini decode vs HF `generate()` | 1.18× — attention is ~1% of CUDA time (7.6 GB of weights stream over PCIe on a 6 GB GPU) |

→ [`triton-int8-inference`](https://github.com/anviit/triton-int8-inference) · [`phi3-triton-decode`](https://github.com/anviit/phi3-triton-decode) — every figure is a `triton.testing.do_bench` median; the repos also document what *didn't* work (the unfused INT8 dequant is 2–7× slower than fp16 until fused; no gain on toy-scale nanoGPT).

---

**Production LLM inference** — async serving stack on a 6 GB GPU, built from first principles.

| Metric | Value |
|---|---|
| TTFT P50 | 28 ms |
| Decode speed | 39.4 tok/s (~45% of the memory-bandwidth ceiling) |
| Cache hit latency P50 | 2 ms |
| Cache hit rate | 81% |
| Success rate @ concurrency=10 | 100% |

→ [`llm-inference-serving`](https://github.com/anviit/llm-inference-serving) — FastAPI gateway → Redis cache → FP16 PyTorch (SDPA) → RTX 4050L. Asyncio-locked GPU access, fire-and-forget cache writes.

---

**Reinforcement learning for real-time decisions** — physics-informed simulation + PPO agent for F1 race strategy. The same architecture applies to ADAS planning, EV energy management, and hybrid powertrain arbitration.

| Agent | E[Position] | E[Points] |
|---|---|---|
| Rule-based baseline (1-stop M→H) | 3.09 | 15.8 |
| **PPO agent** | **1.00** | **25.0** |

+58% points vs baseline. Monte Carlo planner runs at 870 rollouts/second on a single CPU core.

→ [`autonomous-strategy-engine`](https://github.com/anviit/autonomous-strategy-engine) — physics-informed tyre/fuel/weather models, 10k–100k MC rollouts, PPO on 8-dim sensor observation, 27 passing tests.

---

## Stack

`Python` · `Triton` · `PyTorch` · `CUDA` · `FastAPI` · `Redis` · `Docker` · `Stable-Baselines3` · `NumPy` · `scikit-learn`

Production experience: `LoRA/QLoRA` fine-tuning · `Whisper` ASR · `RAG` (FAISS, Pinecone) · `Gemini Vision` · medical NLP

---

## Background

MSc Data Science — University of Edinburgh (2024)  
Currently: ML & AI Engineer @ Plus91 Technology, Pune  
Target: ML Systems / LLM Inference / Automotive AI — open to relocate to Germany, Switzerland, Poland, Norway, Finland

📧 anviit22@gmail.com · [LinkedIn](https://linkedin.com/in/anvit22)
