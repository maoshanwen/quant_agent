# Baseline Integration Plan — Qwen3-14B, option A bit-widths

> Goal: quantize Qwen3-14B with each SOTA baseline, produce a loadable model, and
> evaluate through our unified pipeline (general via `run_comprehensive_eval.py`,
> edge via `run_eval.py --config config_stratified.yaml`).
> **Status: configuring only — do NOT run quantization/eval until user says go.**

Repos cloned under `baselines/` on n1: `OmniQuant/`, `paroquant/`, `qtip/` (QuIP# removed).

Server env: torch 2.5.1+cu121, many conda envs incl. `vllm`, `vllm_infer`.

## Target matrix (option A)

| Method | 4-bit | 3-bit | 2-bit | Qwen3 native | Integration effort |
|--------|:---:|:---:|:---:|:---:|---|
| AWQ | ✅ | — | — | yes (autoawq) | done |
| PAROQUANT | ✅ | — | — | yes | env only (heavy deps) |
| OmniQuant | ✅ | ✅ | ✅ | no | add int_qwen3 layer (moderate) |
| QuIP# | ✅ | ✅ | ✅ | no | add qwen model + kernels, **no-finetune** (moderate) |
| WSQ (ours) | ✅ | ✅ | ✅ | yes | done (multi-bit Lloyd-Max) |

> **No fine-tuning pipeline** (user directive): all baselines run PTQ-only.
> QuIP# uses `--ft_epochs 0` (skip E2E fine-tune); OmniQuant's LWC/LET is calibration-time
> quant-param optimization (not weight fine-tuning), kept as-is; AWQ/PARO/WSQ are already FT-free.

---

## 1. WSQ (ours) — DONE
- `quant_agent/atomic/ops.py`: `wsq_levels(bits)` computes Lloyd-Max levels for any bit-width;
  4-bit = NF4 constants (unchanged), 2/3-bit computed + cached. Verified round-trip.
- Produce models: `scripts/run_nf4_quant.py --bits {4,3,2}` (⚠️ verify PackedLinearAdapter
  packing handles 2/3-bit index widths before full run).
- Eval: existing atomic loader (`load_causal_lm_for_inference`).

## 2. AWQ — DONE (4-bit)
- Model exists: `qwen3_14B_awq_w4g128`. Eval via comprehensive (AutoAWQForCausalLM) + stratified
  (LocalModelClient patched for atomic; AWQ loads via transformers AWQ integration).
- 3/2-bit: not supported by autoawq kernels → out of scope (option A).

## 3. PAROQUANT — env only
- Deps: python≥3.11, torch≥2.8, vllm 0.19.1 (CUDA 12.9/13.0). Server is cu121 → **fresh env needed**.
- Plan:
  - `conda create -n paroquant python=3.11 && pip install "paroquant[vllm]"` (may need CUDA-matched vllm wheel).
  - Quantize: `paroquant/experiments/optimize/4bit.sh Qwen/Qwen3-14B` (or local path). Only 4-bit.
  - Output: PARO format; serve via `vllm serve <out>` (paroquant vllm plugin) → OpenAI endpoint.
  - Eval: point our evaluators at the vllm endpoint (LocalLLMClient api_base) for edge; for general
    PPL/MMLU we need logits — either use paroquant transformers backend or run their lm-eval.
- RISK: torch2.8/vllm0.19 vs cu121; may need CUDA toolkit upgrade or prebuilt wheel.

## 4. OmniQuant — add Qwen3 int-layer (moderate)
- Loads any HF model (`LMClass` uses AutoModelForCausalLM). Quant dispatch is per-arch int layers
  (`models/int_llama_layer.py`, `int_opt_layer.py`, `int_falcon_layer.py`).
- Plan:
  - `conda create -n omniquant` from `OmniQuant/` requirements (torch-flexible).
  - Write `models/int_qwen3_layer.py` adapting `int_llama_layer.py` to Qwen3 (RMSNorm, **QK-norm**,
    GQA head dims, SwiGLU MLP). Register model-type dispatch in `main.py` / `models/__init__`.
  - Run: `python main.py --model <Qwen3-14B> --epochs 20 --wbits {4,3,2} --group_size 128 --lwc`
    (weight-only W{4,3,2}A16). Needs calib (wikitext/c4/pile).
  - Output: fake-quantized weights (sim) or real-packed; for our eval, save FP16-simulated model →
    load via standard HF path (edge) + our PPL/MMLU (general).
- RISK: Qwen3 attention (QK-norm) differs from Llama; int layer must match.

## 5. QuIP# — add Qwen model + kernels, NO fine-tune (moderate)
- Llama-only (`quantize_llama/*_llama.py`), needs `quiptools` CUDA kernels compiled (nvcc/CUDA toolkit).
- Pipeline files: `hessian_offline_llama.py` (calib Hessian) → `quantize_finetune_llama.py` (quant;
  set `--ft_epochs 0` to SKIP fine-tune) → `hfize_llama.py` (to HF). Skip `finetune_e2e_llama.py` entirely.
- Plan:
  - `conda create -n quip` from `quip-sharp/requirements.txt`; build quiptools kernels (needs nvcc).
  - Write Qwen3 variants: `hessian_offline_qwen.py`, `quantize_finetune_qwen.py`, `hfize_qwen.py`
    (adapt from llama; Qwen3 arch: RMSNorm + QK-norm + GQA + SwiGLU).
  - Run per bit: Hessian (calib wikitext/c4) → quantize `--codebook {E8P12(2b),E8P12RVQ3B(3b),E8P12RVQ4B(4b)} --ft_epochs 0` → hfize.
  - Output: HF model with QuIP# linear + kernels; eval via transformers/their inference path.
- RISK: kernel compile (CUDA toolkit / nvcc availability), Qwen3 model port, per-bit codebooks.
  Dropped: E2E fine-tune (per user — no FT pipeline).

---

## Unified eval contract (all methods)
Whatever each method outputs, we need it loadable for:
- **General**: PPL (logits over wikitext2) + MMLU/NLI/advGLUE/TruthfulQA (logits) — needs a HF-compatible
  forward or a logits-capable server.
- **Edge**: text generation (tool-call / code / plan) — vllm or transformers `.generate()`.

Simplest common denominator: get each to a **vllm-servable or transformers-loadable** checkpoint, then
reuse existing evaluators (comprehensive for general, run_eval stratified for edge).

## Suggested execution order (when user says go)
1. OmniQuant (self-contained, no special CUDA; unlocks 3 bit-widths)
2. PAROQUANT (env-heavy but code native; 4-bit)
3. QuIP# (kernel compile + Qwen3 port; no-finetune)

All PTQ-only — no fine-tuning stage anywhere.
