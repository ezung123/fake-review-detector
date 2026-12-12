# Submission Guide Fixes, Speaker Notes & Viva Q&A Cheat Sheet

All quantitative results, dataset counts, and architectural decisions below are taken directly from [`ml/reports/RESULTS.md`](../ml/reports/RESULTS.md) and [`docs/decisions.md`](./decisions.md).

---

## 1. Revised Abstract & Keywords

### Abstract
Online review ecosystems face two distinct integrity threats that are frequently conflated: **synthetic authorship** (LLM-generated vs. human-written text) and **deceptive intent** (fraudulent promotional or sabotage reviews vs. genuine customer experiences). We present an end-to-end **Next.js 15 and Python FastAPI web application** that models Authorship and Deception independently across a unified schema (`authorship_label`, `deception_label`) and maps their outputs into a 2×2 verdict matrix (`genuine_human`, `deceptive_human`, `ai_genuine`, `ai_deceptive`) with inline token/sentence explanations and explicit domain-scope warnings. Using a shared deterministic text-cleaning pipeline (`clean_text()`, removing `<br>` HTML tags present in 71.5% of RAID human rows and LLM chat preambles) and `source_id`-grouped train/validation/test splits across Salminen et al. (`N=40,405` unique), RAID reviews (`N=2,829` sampled), and Ott et al. (`N=1,596` unique, held out from authorship training), a fine-tuned `distilbert-base-uncased` (`full_train`, `N=34,531`) authorship classifier achieves `0.9713` validation Macro F1, `0.9767` Salminen test Macro F1 (`95% CI [0.9720, 0.9814]`), and `0.8833` RAID test Macro F1 (`95% CI [0.8423, 0.9182]`). On 5-fold cross-validated Ott et al. hotel deception detection, a 30-term `[ENTITY]`-masked TF-IDF + Logistic Regression model (`deception_masked_lr_v2`) achieves `0.8935` Macro F1 without memorizing Chicago hotel names while providing exact additive token attribution (`sum(c_i * x_i) + b == decision_function`). Controlled out-of-distribution stress tests (`synthetic_hotel_ai.csv`, `synthetic_hotel_plain.csv`, and `ai_polished_ott.csv`) transparently document two key failure modes—0%–2% AI recall on hotel-domain LLM reviews and 11.5%–15.5% deception label flips under LLM paraphrasing—which are surfaced directly in the web interface alongside automatic `"stub"` fallback safety.

### Keywords
Fake Review Detection, AI-Generated Text Detection, Deceptive Opinion Spam, DistilBERT, Entity-Masked TF-IDF, Next.js, FastAPI, Explainable AI (XAI), Domain Shift.

---

## 2. Problem Statement & Motivation

- **Problem Statement:** Existing fake-review systems conflate AI authorship with deceptive intent or leak prompt/hotel-entity shortcuts across random splits, leaving users without independent, interpretable predictions or transparent failure boundaries.
- **Motivation:** E-commerce trust-and-safety teams and consumers need a deployed Next.js + FastAPI tool that separates authorship from deception, explains word/sentence evidence on the review text, and explicitly warns when inputs fall outside validated domains.

---

## 3. Literature Review & Explicit Research Gap

### Literature Summary (Anchored to Project Corpora & Baselines)
1. **Deceptive Opinion Spam (`Ott et al., 2011`):** Crowd-sourced deceptive vs. TripAdvisor truthful Chicago hotel reviews (`1,596` unique rows). Prior n-gram and linear classifiers perform strongly in-domain (`0.8941`–`0.9028` 5-fold CV Macro F1 in our v2 baselines) but can exploit hotel entity names (`Conrad`, `Palmer House`, `Chicago`) unless masked.
2. **GPT-2 Synthetic Product Reviews (`Salminen et al., 2022`):** `40,405` unique e-commerce/product reviews (`OR` human vs. `CG` GPT-2). High separability (`0.9364` TF-IDF SVC, `0.9767` DistilBERT Macro F1) reflects both generator style and dataset-specific distribution.
3. **Multi-Generator Benchmark (`RAID`):** Reviews-domain human vs. 11 non-adversarial LLM generators (`N=2,829` sampled across `754/94/95` `source_id` groups in train/val/test). Without `clean_text()`, `<br>` HTML tags in `71.49%` of RAID train human rows vs. `0%` in AI rows create spurious formatting shortcuts.
4. **Perplexity & Transformer Baselines:** Adding GPT-2 perplexity (`mean_log_prob`, `perplexity`, `std_log_prob`) improved classical models on Salminen (`+0.0205`–`+0.1462` Macro F1) and RAID (`+0.0469`–`+0.4466` Macro F1), though GPT-2 perplexity by construction favors GPT-2-generated Salminen text and failed to detect modern LLM hotel reviews (`9.0%` recall on `synthetic_hotel_plain.csv`).

### Explicit Research Gap (No Overclaims)
1. **Axis Conflation:** Benchmarks evaluate authorship (`Salminen`, `RAID`) or deception (`Ott`) in isolation; treating AI-written as synonymous with deceptive (`deception_label = unknown` for Salminen/RAID) introduces false equivalence.
2. **Leakage & Artifact Shortcuts:** Random row splitting on `RAID` leaks paired `source_id` prompts across splits (`ADR 006`), uncleaned HTML tags create trivial shortcuts (`ADR 009`), and unmasked hotel names inflate deception cues (`ADR 010`).
3. **Undocumented Domain-Shift & Rewrite Blind Spots:** Models trained on Salminen + RAID exhibit `0%–2%` AI recall on out-of-distribution hotel LLM reviews (`synthetic_hotel_ai.csv`, `synthetic_hotel_plain.csv`), and human-trained deception models suffer `11.5%–15.5%` label flips on LLM-paraphrased reviews (`ai_polished_ott.csv`). Our system directly measures and exposes these limits in both evaluation reports and live UI warnings.

---

## 4. Slide-by-Slide PPT Speaker Notes

| Slide | Focus | Key Talking Points (Verified Figures Only) |
| :--- | :--- | :--- |
| **1. Title & Team** | Project Introduction | *Detection of Fake and AI-Generated Reviews: A Combined Approach for E-Commerce Trust and Safety* — Next.js 15 + FastAPI hybrid web system. |
| **2. Problem & Motivation** | Why Separate Two Axes? | A review can be human & deceptive (paid spam), AI & genuine (LLM-assisted phrasing of real feedback), or AI & deceptive. Conflating axes misleads moderators. |
| **3. System Architecture** | 5-Layer Pipeline | Walk through [layered_architecture.png](./layered_architecture.png): Next.js UI → FastAPI guardrails (`clean_text()`, 20/min rate limit, 60s timeout) → Dual inference (`authorship_distilbert_v2` + `deception_masked_lr_v2`) → Combiner + XAI → Offline `api/models/`. |
| **4. Datasets & Leakage Prevention** | Unified Schema & Splits | `train.csv` (`34,531`), `val.csv` (`4,365`), `test.csv` (`5,934`), `ott_deception_5fold.csv` (`1,596`). Emphasize `source_id` grouping on RAID (`0` overlap), Ott exclusion from authorship training (`0` in train/val), and `clean_text()` removing `<br>` tags (`71.5%` in RAID human). |
| **5. Authorship Results** | Classical vs. Perplexity vs. DistilBERT | `DistilBERT full_train` selected strictly on `val.csv` Macro F1 (`0.9713` vs. `0.9556` `balanced_4k`). Test Macro F1: `0.9767` on Salminen (`N=4,041`), `0.8833` on RAID (`N=297`, 95% CI `[0.8423, 0.9182]`), and only `2.07%` (`33/1,596`) false-positive AI flags on held-out human Ott reviews. |
| **6. Deception & Entity Masking** | 5-Fold CV on Ott (`N=1,596`) | 30-term `[ENTITY]`-masked TF-IDF LR achieves `0.8935` 5-fold CV Macro F1 (vs. `0.8941` unmasked, `0.8819` masked DistilBERT) while preventing hotel-name memorization and delivering exact additive token weights (`sum(c_i * x_i) + b == decision_function`). |
| **7. Stress Tests & Limitations** | Honest Failure Analysis | Hotel OOD controls (`0%` on `synthetic_hotel_ai` N=200, `0%` on `ai_polished_ott` N=200, `2%` on `synthetic_hotel_plain` N=100); `ai_polished_ott` caused `11.5%–15.5%` deception flip rates and compressed length (`151.63 -> 108.48` mean words). INT8 ONNX was evaluated and rejected (`decision: keep_pytorch`) because RAID F1 dropped `-0.0136` (`> 0.005` gate). |
| **8. Live Demo & Conclusion** | End-to-End Web App | Show live `http://localhost:3000` in `"hybrid"` mode: 2×2 Verdict Card, bipolar red/green token highlights, mandatory domain-scope warnings, and 3rd conditional AI-deception warning when `P(AI) >= 0.5`. |

---

## 5. Viva Q&A Cheat Sheet

1. **Q: Why didn't you train a single 4-class classifier?**  
   **A:** (`ADR 001`, `ADR 004`, `ADR 005`) No public benchmark has ground-truth labels for both axes simultaneously: Salminen (`40,405`) and RAID (`2,829`) have authorship labels only (`deception_label = unknown`), while Ott (`1,596`) has deception labels only (`authorship_label = human`). Keeping independent classifiers avoids artificial label imputation.

2. **Q: Why did you hold Ott out of authorship training?**  
   **A:** (`ADR 007`) Every Ott row is a human-written Chicago hotel review. Including it in authorship training would teach the model a "hotel = human" domain shortcut instead of exposing the real `0%–2%` hotel-domain AI recall gap.

3. **Q: Why did you pick `deception_masked_lr_v2` over DistilBERT for production deception?**  
   **A:** (`ADR 010`) On 5-fold Ott CV (`N=1,596`), name-masked TF-IDF LR achieved `0.8935` Macro F1—outperforming name-masked DistilBERT (`0.8819`)—runs in milliseconds on CPU, masks 30 Chicago hotel terms (`[ENTITY]`), and gives exact additive linear token weights (`max |sum(c_i*x_i) + b - decision_function| < 1e-5`).

4. **Q: Why keep PyTorch FP32 instead of ONNX INT8 quantization?**  
   **A:** (`ml/reports/onnx_int8_benchmark_v2.json`) Although INT8 shrunk size (`255.54 MB -> 64.25 MB`) and CPU latency (`0.9583s -> 0.0926s`), RAID Test Macro F1 dropped by `-0.0136` (`0.8833 -> 0.8697`), failing our `<= 0.005` quality gate (`decision: "keep_pytorch"`).

5. **Q: Why does `clean_text()` matter?**  
   **A:** (`ADR 009`, `cleaning_audit_v2.json`) `71.49%` of RAID train human reviews contained `<br>` HTML tags vs. `0.0%` of RAID AI reviews, and `0.89%` of RAID AI rows had LLM chat preambles. Stripping both via shared `clean_text()` across training and `/analyze` prevents HTML-tag shortcuts.

6. **Q: What happens if a review is written by an LLM (`P(AI) >= 0.5`)—can we trust the deception score?**  
   **A:** Our `ai_polished_ott.csv` (`N=200`) stress test showed `11.5%–15.5%` deception label flips under LLM rewriting, so whenever `authorship.ai_probability >= 0.5`, the API automatically appends a third warning: `"Deception score not validated for AI-written text"`.

7. **Q: Why did you use `source_id` grouping for RAID?**  
   **A:** (`ADR 006`) Multiple LLM generations share the same human `source_id` prompt/title. Grouping by `source_id` guarantees `0` overlap across `train.csv` (`754` sources), `val.csv` (`94`), and `test.csv` (`95`).

---

## 6. Project Timeline / Gantt Chart Placeholder

| Phase | Deliverable | Timeline |
| :--- | :--- | :--- |
| **Phase 1** | Problem Formulation, Unified Schema & `source_id`-Grouped Splits (`build_datasets.py`) | `[INSERT ACTUAL REVA UNIVERSITY SUBMISSION DATES]` |
| **Phase 2** | Shared `clean_text()`, Classical v2 & Perplexity Baselines (`train_classical_v2.py`, `train_perplexity_v2.py`) | `[INSERT ACTUAL REVA UNIVERSITY SUBMISSION DATES]` |
| **Phase 3** | DistilBERT Authorship (`full_train` vs. `balanced_4k`), 30-Term Entity Masking & OOD Stress Tests | `[INSERT ACTUAL REVA UNIVERSITY SUBMISSION DATES]` |
| **Phase 4** | FastAPI Hybrid Backend, Next.js 15 Frontend, Docker Container & Pytest Verification | `[INSERT ACTUAL REVA UNIVERSITY SUBMISSION DATES]` |
| **Phase 5** | Minor Project Report, Architecture Diagram, PPT & Final Viva | `[INSERT ACTUAL REVA UNIVERSITY SUBMISSION DATES]` |
