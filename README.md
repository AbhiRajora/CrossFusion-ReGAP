# Failure-Aware Automatic Program Repair (CrossFusion-ReGAP)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Backbone: CodeT5+ 770M](https://img.shields.io/badge/Backbone-CodeT5%2B%20770M-orange.svg)](https://huggingface.co/Salesforce/codet5p-770m)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Transformer-based Automated Program Repair (APR) for C/C++ security vulnerabilities built on **CodeT5+ (770M)**, combining hunk-to-context **cross-attention fusion**, **ReGAP** residual gated attention pooling with an auxiliary edit-type classifier, a **zero-gated failure-aware branch** (`[CWE-ID] <commit title>`), and **PPO reinforcement learning** with an edit-based reward.

On the **1,798 held-out MegaVul** test bugs (leak-free CVE/project split), the final **Failure-Aware + PPO** checkpoint achieves:
- **41.99% Plausible Fix Rate** (Best-of-8 sampled candidates — **755 / 1,798** bugs fixed)
- **10.29% Strict Top-1 Exact Match** (**185 / 1,798**, 95% CI `[8.90%, 11.63%]`)
- **11.01% Whitespace-Normalized EM** · **16.65% BLEU-4** · **0.6338 Character F1** · **1.76 Perplexity**

---

## Architecture

```mermaid
flowchart TD
    A["Buggy Function Context (up to 2048 tokens)"] --> E["Shared CodeT5+ 770M Encoder"]
    B["Repair Hunk (changed lines, up to 512 tokens)"] --> E
    C["Failure Signal (CWE + commit title, up to 256 tokens)"] --> E

    E --> HC["H_ctx"]
    E --> HH["H_hunk"]
    E --> HF["H_fail"]

    HH --> CA["Cross-Attention Fusion (16 heads, Query=H_hunk, K/V=H_ctx)"]
    HC --> CA
    CA --> FUSE["H_fuse = LayerNorm(H_hunk + A)"]

    FUSE --> FCA["Failure Cross-Attention (8 heads, Query=H_fuse, K/V=H_fail)"]
    HF --> FCA
    FCA --> FG["H_fuse += fail_gate * fail_ctx (fail_gate init = 0)"]

    FG --> REGAP["ReGAP Attention Pooling (gated mix of softmax attention + masked mean)"]
    REGAP --> CLS["4-Way Edit-Type Head (single-line / multi-line / insert / delete)"]
    REGAP --> CRITIC["PPO Value Head V(s)"]

    FG --> MEM["Decoder Memory [H_fuse ; H_ctx]"]
    HC --> MEM
    MEM --> DEC["CodeT5+ Decoder (beam search / PPO sampling, max 1024 tokens)"]
```

### Core Components (`src/crossfusion_regap/models.py`)
1. **`CrossFusionReGAPAPR` (`743,941,125` params):** Encodes full function context and changed repair hunk with shared CodeT5+ encoder weights, fuses them via 16-head cross-attention + residual `LayerNorm`, pools `H_fuse` through **ReGAP** (masked softmax attention + masked mean mixed by a learned sigmoid gate), and trains jointly with `0.7 * L_gen + 0.3 * L_cls` (class-weighted 4-class cross-entropy). Decoder memory concatenates `[H_fuse ; H_ctx]` so out-of-hunk identifiers remain accessible.
2. **`FailureAwareCrossFusionAPR` (`748,139,526` params):** Subclasses `CrossFusionReGAPAPR` so all pretrained baseline weights align strictly, and adds an 8-head cross-attention branch over encoded failure signals (`[CWE-ID] <commit title>`) scaled by a learnable scalar `fail_gate` initialized to `0.0`.
3. **`PPOActorCriticAPR` (`23.6M` trainable params during RL):** Adds a 2-layer `Tanh` value head over the ReGAP vector and optimizes clipped PPO (`eps=0.20`, `K=8` candidates per bug, temperature `0.70`, top-p `0.95`) with a hybrid SCST + critic advantage (`0.7 * (R - R_0) + 0.3 * (R - V(s))`), KL anchor (`beta=0.02`) against a frozen reference policy, and supervised anchor (`0.50 * L_sft`).

---

## Training & Data Pipeline

1. **Dataset Filtering (`MegaVul` C/C++):** Filters `353,873` raw MegaVul entries (`2.49 GB` JSON) strictly for `is_vul=True` with non-empty differing `func_before` / `func`, yielding **`17,975`** valid pairs (mean context `823` tokens, mean target `615` tokens).
2. **Hunk Extraction & Leak-Free Split:** Line-level `difflib.SequenceMatcher` isolates changed buggy/fixed hunks; records are partitioned by CVE/project key (`80 / 10 / 10`, seed `42`) into **`14,380` train / `1,797` val / `1,798` test** pairs with zero CVE overlap across splits.
3. **Training Stages (NVIDIA A100-PCIE 40 GB, PyTorch 2.5.0, CUDA 12.4, Transformers 4.46.3):**
   - **Stage 1–2:** CrossFusion-ReGAP supervised training + fine-tuning on MegaVul (batch size `4`, grad accum `4`, effective batch `16`, gradient checkpointing, `5%` linear warmup + decay, early stopping patience `3`).
   - **Stage 3 (Frozen vs. Full FT):** Failure-aware branch evaluated both with frozen backbone (`6.3M` trainable params, `0.84%`) and full fine-tuning (`748.1M` params).
   - **Stage 4 (PPO RL):** `200` steps × `2` epochs (`lr=1e-6`) with edit-based reward (`3.00` strict EM, `2.50` ws-EM, `-1.50` invalid syntax, `-1.00` verbatim copy, `0.25 * token_F1 + 0.80 * fix_region_match`).

---

## Verified Experimental Results

### 1. MegaVul In-Domain Ablation (`1,798` Held-Out Bugs)

| Stage / Variant | Strict Top-1 EM | ws-EM | Plausible EM (Best-of-8) | BLEU-4 | Char F1 | Edit CLS Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fine-tuned CrossFusion-ReGAP | 6.28% | 6.95% | — | 14.11% | 62.47% | 88.38% |
| Failure-Aware (Frozen Backbone, 6.3M) | 5.95% | 6.84% | — | 13.44% | 62.03% | 88.26% |
| Failure-Aware (Full Fine-Tune, 748.1M) | 10.29% | 11.01% | — | 16.65% | 63.38% | 88.88% |
| **Failure-Aware + PPO (23.6M RL)** | **10.29%** (185/1,798) | **11.01%** | **41.99%** (755/1,798) | **16.65%** | **63.38%** | — |

<p align="center">
  <img src="assets/stage1_training_curves.png" alt="Stage 1 Training and Validation Curves" width="760"/>
</p>

<p align="center">
  <img src="assets/flower_diagram_apr_pipeline.png" alt="Repair Overlap Across Stages" width="520"/>
  <img src="assets/plausible_em_all_datasets_bar.png" alt="Plausible EM Across Datasets" width="520"/>
</p>

### 2. Cross-Dataset Generalization (C/C++ OOD Benchmarks, PPO Checkpoint)

| Dataset | Domain | Samples | Strict EM | ws-EM | BLEU-4 | PPL | Char F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MegaVul | In-Domain | 1,798 | 10.29% | 11.01% | 16.65% | 1.76 | 0.634 |
| Big-Vul | Out-of-Distribution | 1,798 | 0.44% | 2.06% | 9.75% | 1.11 | 0.245 |
| VulRD | Out-of-Distribution | 1,706 | 0.00% | 0.00% | 5.28% | 4.25 | 0.243 |
| BugsC++ | Out-of-Distribution | 845 | 0.36% | 0.36% | 1.16% | 3.71 | 0.271 |
| **Combined** | All 4 C/C++ Sets | **6,147** | **3.19%** | **3.87%** | **9.35%** | **1.42** | **0.362** |

![Cross-Dataset EM and BLEU-4](assets/cross_dataset_em_bleu.png)

### 3. Cross-Language Zero-Shot Transfer (Trained on C/C++ Only)

| Benchmark | Language | Samples | Strict EM | Plausible EM (Top-8) | Char F1 | BLEU-4 | PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MegaVul | C / C++ (In-Domain) | 1,798 | 10.29% | 41.99% | 0.6338 | 16.65% | 1.76 |
| Defects4J | Java (OOD) | 500 | 0.20% | 8.00% | 0.2720 | 0.93% | 6.02 |
| BugsInPy | Python (OOD) | 500 | 0.00% | 16.80% | 0.4769 | 0.89% | 4.52 |

![Cross-Language Benchmark Comparison](assets/cross_language_defects4j_bugsinpy_bars.png)

---

## Repository Structure

```text
CrossFusion-ReGAP/
├── assets/                               # Evaluation charts from notebook runs
├── datasets/                             # Held-out & OOD JSON benchmark datasets
│   ├── megavul_test.json                 # 1,798 MegaVul C/C++ test pairs
│   ├── bigvul_test.json                  # 1,798 Big-Vul C/C++ OOD test pairs
│   ├── vulrd_test.json                   # 1,706 VulRD C/C++ OOD test pairs
│   ├── bugscpp_test.json                 # 845 BugsC++ C/C++ OOD test pairs
│   ├── defects4j_test.json               # 1,967 Defects4J Java benchmark entries
│   └── bugsinpy_test.json                # 1,206 BugsInPy Python benchmark entries
├── docs/
│   ├── Project_Report.pdf                # Full 17-page technical project report
│   └── Project_Poster.docx               # Research poster summary
├── notebooks/
│   └── CrossFusion_ReGAP_MegaVul.ipynb   # Executed 125-cell experiment notebook
├── results/                              # Saved cross-dataset & cross-language metrics
│   ├── benchmark_cross_dataset_results.json
│   └── cross_language_defects4j_bugsinpy_results.json
├── src/crossfusion_regap/
│   ├── __init__.py
│   ├── data_utils.py                     # Hunk extraction, edit classification, CVE split
│   ├── metrics.py                        # EM, ws-EM, char F1, syntax check, PPO reward
│   └── models.py                         # CrossFusionReGAPAPR, FailureAware, PPOActorCritic
├── tests/
│   └── test_metrics_and_data.py          # Unit tests for metrics, parsing, and artifacts
├── LICENSE
├── pyproject.toml
├── README.md
└── requirements.txt
```

---

## Getting Started

```bash
git clone https://github.com/AbhiRajora/CrossFusion-ReGAP.git
cd CrossFusion-ReGAP
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run Unit Tests (No GPU / Dataset Required)
```bash
python -m unittest discover -s tests -v
```

### Included Benchmark Datasets & Reproducing Training
- All six held-out and out-of-distribution JSON test benchmarks (`megavul_test.json`, `bigvul_test.json`, `vulrd_test.json`, `bugscpp_test.json`, `defects4j_test.json`, `bugsinpy_test.json`) are included directly in [`datasets/`](datasets), and the recorded evaluation metrics are in [`results/`](results).
- For full training from scratch, place the full raw MegaVul C/C++ JSON (`megavul.json` / `megavul_simple.json`, omitted from Git because it exceeds GitHub's 100 MB file limit) at `./megavul/c_cpp/megavul.json` or set `MEGAVUL_PATH`.
- Optionally configure `APR_WORK_DIR`, `APR_DATASETS_DIR`, and `APR_OUTPUT_DIR`, then run `notebooks/CrossFusion_ReGAP_MegaVul.ipynb` on a GPU with ≥ 40 GB VRAM (e.g., NVIDIA A100):
   - Blocks `1–8`: Dataset ingestion, hunk extraction, and leak-free CVE split
   - Blocks `25–36` & `90–94`: CrossFusion-ReGAP supervised training & fine-tuning
   - Blocks `95–110`: Failure-aware frozen & full fine-tuning variants
   - Blocks `112–118`: PPO reinforcement learning
   - Blocks `119–124`: Cross-dataset & cross-language evaluations and charts

---

## Scope & Limitations
- Evaluation measures match against reference patches (and whitespace-normalized / top-8 variants) rather than executing downstream project test suites or compilers.
- Failure signals use CVE/CWE labels and commit titles; replacing post-fix commit titles with compiler/sanitizer diagnostics is a planned next step.
- Out-of-distribution strict exact match drops near zero outside MegaVul, reflecting project-specific conventions and naming sensitivity.

---

## Author & License
**Kartik Rajora** — B.Tech CSE, IIIT Guwahati ([GitHub: AbhiRajora](https://github.com/AbhiRajora))  
Released under the [MIT License](LICENSE).
