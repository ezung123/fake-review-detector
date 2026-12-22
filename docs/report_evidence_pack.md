# M.Sc. Project Report Evidence Pack: Detection of Fake and AI-Generated Reviews

This document compiles strictly verified evidence from files on disk and real command outputs executed in `c:\Users\haarish\.gemini\antigravity\scratch\fake-review-detector`. Every number, metric, schema field, and code excerpt cites its exact source path (and line range where applicable) without rounding, interpolation, or estimation.

---

## 1. Repo Structure & Interfaces

### 1.1 Directory Tree (Depth 3)

Generated directly from workspace inspection excluding `data`, `models`, `node_modules`, `.venv`, `.venv-gpu`, `.hf_cache`, `.next`, `.git`, `__pycache__`, and `.pytest_cache`:

```text
fake-review-detector/
├── api/
│   ├── app/
│   │   ├── core/
│   │   ├── services/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── main.py
│   │   └── schemas.py
│   ├── tests/
│   │   ├── __init__.py
│   │   └── test_api.py
│   ├── Dockerfile
│   └── requirements.txt
├── docs/
│   ├── architecture.md
│   ├── decisions.md
│   ├── layered_architecture.png
│   ├── layered_architecture.svg
│   ├── Minor_Project_IA2_Presentation.pptx
│   ├── Minor_Project_Progress_Report_II.docx
│   ├── Minor_Project_Progress_Report_II.pdf
│   └── submission_guide_fixes.md
├── ml/
│   ├── notebooks/
│   │   ├── .gitkeep
│   │   ├── compute_perplexity.ipynb
│   │   ├── perplexity.ipynb
│   │   ├── train_authorship_distilbert.ipynb
│   │   └── train_deception_distilbert.ipynb
│   ├── reports/
│   │   ├── .matplotlib/
│   │   ├── .gitkeep
│   │   ├── ai_polished_ott_audit_v2.json
│   │   ├── authorship_distilbert_predictions_v2.csv
│   │   ├── authorship_distilbert_v2.json
│   │   ├── classical_metrics.json
│   │   ├── classical_metrics_v2.json
│   │   ├── cleaning_audit_v2.json
│   │   ├── deception_distilbert_oof_v2.csv
│   │   ├── deception_distilbert_v2.json
│   │   ├── deception_masking_ablation_v2.json
│   │   ├── master_comparison_v2.json
│   │   ├── master_comparison_v2.md
│   │   ├── onnx_int8_benchmark_v2.json
│   │   ├── ott_polish_source_sample_200.json
│   │   ├── ott_positive_control_v1.json
│   │   ├── ott_positive_control_v2.json
│   │   ├── perplexity_augmented_v2.json
│   │   ├── phase3_verification_v1.json
│   │   ├── RESULTS.md
│   │   └── synthetic_hotel_plain_eval_v2.json
│   └── src/
│       ├── features/
│       ├── __init__.py
│       ├── audit_cleaning_v2.py
│       ├── benchmark_authorship_onnx_int8.py
│       ├── build_synthetic_hotel_plain.py
│       ├── evaluate_item_e_comparison.py
│       ├── eval_balanced_salminen_raid.py
│       ├── eval_deception_masking.py
│       ├── eval_ott_positive_control.py
│       ├── eval_ott_positive_control_v2.py
│       ├── eval_synthetic_hotel_plain.py
│       ├── generate_architecture_diagram.py
│       ├── generate_synthetic_reviews.py
│       ├── prepare_ott_polish_sample.py
│       ├── save_deception_masked_models.py
│       ├── train_classical.py
│       ├── train_classical_v2.py
│       ├── train_perplexity_v2.py
│       ├── verify_ai_polished_ott.py
│       └── verify_phase3.py
├── web/
│   ├── src/
│   │   ├── app/
│   │   └── types/
│   ├── .env.example
│   ├── next-env.d.ts
│   ├── next.config.mjs
│   ├── package-lock.json
│   ├── package.json
│   ├── postcss.config.mjs
│   ├── tailwind.config.ts
│   └── tsconfig.json
├── .dockerignore
├── .gitignore
└── README.md
```

### 1.2 FastAPI Endpoints & Exact Schemas

> **Path Note:** `api/app/models/schemas.py` does not exist in this repository; Pydantic schemas reside in [`api/app/schemas.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/api/app/schemas.py) (`L1-L65`) and routes reside in [`api/app/main.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/api/app/main.py) (`L171-L230`).

| Method | Path | Source (`file:lines`) | Request Schema / Constraints | Response Schema / Fields & Exact Types |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | `api/app/main.py:171-178`, `api/app/schemas.py:5-8` | None | `HealthResponse`: `status: Literal["ok"] = "ok"`, `mode: Literal["stub", "classical", "transformer", "hybrid"]` |
| `GET` | `/ready` | `api/app/main.py:181-186`, `api/app/schemas.py:10-13` | None | When `app.state.models_ready` is truthy (`200`): `ReadyResponse`: `ready: bool`, `mode: str`. When false (`503`): `JSONResponse({"ready": False, "mode": "loading"})`. |
| `GET` | `/version` | `api/app/main.py:189-195`, `api/app/schemas.py:15-18` | None | `VersionResponse`: `git_commit: str`, `models: dict[str, str]` (relative file paths mapped to SHA-256 hex digests, skipping `.gitkeep`). |
| `POST` | `/analyze` | `api/app/main.py:198-230`, `api/app/schemas.py:20-65`, `api/app/config.py:63-69,81-84` | `AnalyzeRequest`: `text: str` (`min_length=20`, `max_length=3000` via `settings.MIN_TEXT_LENGTH` / `settings.MAX_TEXT_LENGTH`, plus post-`strip()` check in `main.py:213-218`). Rate limit default `20/minute` (`429`), timeout default `60.0s` (`504`). | `AnalyzeResponse`: `cleaned_text: str \| None = None`, `authorship: AuthorshipResult` (`ai_probability: float` `[0.0, 1.0]`, `label: Literal["human", "ai"]`), `deception: DeceptionResult` (`deceptive_probability: float` `[0.0, 1.0]`, `label: Literal["genuine", "deceptive"]`), `verdict: Literal["genuine_human", "deceptive_human", "ai_genuine", "ai_deceptive"]`, `verdict_text: str = ""`, `explanations: Explanations` (`authorship: list[TokenExplanation]`, `deception: list[TokenExplanation]`, where `TokenExplanation` has `token: str`, `weight: float`, `start: int \| None = None`, `end: int \| None = None`), `model_info: ModelInfo` (`mode: Literal["stub", "classical", "transformer", "hybrid"] \| str`), `warnings: list[str] = []`. |

### 1.3 Python and TypeScript Module Responsibilities

| Module Path | One-Line Responsibility |
| :--- | :--- |
| [`api/app/__init__.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/api/app/__init__.py) | Marks `api.app` as a Python package. |
| [`api/app/config.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/api/app/config.py) | Parses env vars (`ALLOWED_ORIGINS`, `RATE_LIMIT`, `MODEL_DIR`, `MAX_TEXT_CHARS`, `INFERENCE_TIMEOUT_SECONDS`) into `Settings`. |
| [`api/app/core/config.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/api/app/core/config.py) | Re-exports `Settings`, `parse_allowed_origins`, `parse_rate_limit`, and `settings` for `api.app.core.config` imports. |
| [`api/app/main.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/api/app/main.py) | Defines FastAPI app lifespan model warm-up, CORS, safe JSON access logging, sliding-window rate limiter, and `/health`, `/ready`, `/version`, `/analyze` routes. |
| [`api/app/schemas.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/api/app/schemas.py) | Defines Pydantic v2 request/response schemas (`HealthResponse`, `ReadyResponse`, `VersionResponse`, `AnalyzeRequest`, `AnalyzeResponse`, etc.). |
| [`api/app/services/__init__.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/api/app/services/__init__.py) | Marks `api.app.services` as a Python package. |
| [`api/app/services/analyzer.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/api/app/services/analyzer.py) | Detects runtime mode (`hybrid`/`transformer`/`classical`/`stub`), loads CPU DistilBERT + masked LR models, runs occlusion & linear XAI, and combines verdicts/warnings. |
| [`api/app/services/combiner.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/api/app/services/combiner.py) | Maps independent authorship and deception labels into the 4 orthogonal verdicts and `VERDICT_DISPLAY_TEXT` copy. |
| [`ml/src/__init__.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/__init__.py) | Marks `ml.src` as a Python package. |
| [`ml/src/data/__init__.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/data/__init__.py) | Marks `ml.src.data` as a Python package. |
| [`ml/src/data/adapters/__init__.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/data/adapters/__init__.py) | Exports `load_ott`, `load_salminen`, and `load_raid` dataset adapters. |
| [`ml/src/data/adapters/ott.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/data/adapters/ott.py) | Loads and normalizes Ott et al. hotel reviews (`authorship_label='human'`, `deception_label='genuine'|'deceptive'`). |
| [`ml/src/data/adapters/raid.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/data/adapters/raid.py) | Filters RAID `domain=='reviews'` & `attack=='none'`, keeps all human rows, and samples 2× AI rows evenly across 11 models. |
| [`ml/src/data/adapters/salminen.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/data/adapters/salminen.py) | Loads and normalizes Salminen et al. e-commerce reviews (`OR -> human`, `CG -> ai`, `deception_label='unknown'`). |
| [`ml/src/data/build_datasets.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/data/build_datasets.py) | Deduplicates raw corpora, creates `source_id`-grouped RAID splits, stratified Salminen splits, Ott 5-fold CV splits, and exports `data/processed/*`. |
| [`ml/src/data/cleaning.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/data/cleaning.py) | Implements deterministic `clean_text()`, `has_html_br()`, and `has_chat_preamble()`. |
| [`ml/src/features/__init__.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/features/__init__.py) | Exports `StylometricExtractor` and `TextLengthExtractor`. |
| [`ml/src/features/stylometric.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/features/stylometric.py) | Extracts 5 stylometric features (`burstiness`, `type_token_ratio`, `avg_word_length`, `punctuation_density`, `text_length`) and trivial length baseline. |
| [`ml/src/audit_cleaning_v2.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/audit_cleaning_v2.py) | Audits `<br>` HTML tags and chat preambles across processed splits and writes `ml/reports/cleaning_audit_v2.json`. |
| [`ml/src/benchmark_authorship_onnx_int8.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/benchmark_authorship_onnx_int8.py) | Exports `authorship_distilbert_v2` to ONNX FP32/INT8, benchmarks latency/RSS/F1, and evaluates the `0.005` adoption gate (`onnx_int8_benchmark_v2.json`). |
| [`ml/src/build_synthetic_hotel_plain.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/build_synthetic_hotel_plain.py) | Builds the 100-row plain-prompt (`"Write a hotel review"`) synthetic hotel control dataset. |
| [`ml/src/eval_balanced_salminen_raid.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/eval_balanced_salminen_raid.py) | Evaluates balanced-Salminen 4k vs. full_train DistilBERT checkpoints on RAID slices. |
| [`ml/src/eval_deception_masking.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/eval_deception_masking.py) | Defines `ENTITY_TERMS` (30 terms), `mask_entities()`, and runs 5-fold CV unmasked vs. masked deception ablation (`deception_masking_ablation_v2.json`). |
| [`ml/src/eval_ott_positive_control.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/eval_ott_positive_control.py) | Evaluates v1 classical authorship model on `synthetic_hotel_ai.csv` and Ott (`ott_positive_control_v1.json`). |
| [`ml/src/eval_ott_positive_control_v2.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/eval_ott_positive_control_v2.py) | Evaluates v2 classical authorship model on `synthetic_hotel_ai.csv` and Ott (`ott_positive_control_v2.json`). |
| [`ml/src/eval_synthetic_hotel_plain.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/eval_synthetic_hotel_plain.py) | Evaluates GPT-2 perplexity, DistilBERT `full_train`, and `tfidf_plus_ppl_svc` on `synthetic_hotel_plain.csv` (`synthetic_hotel_plain_eval_v2.json`). |
| [`ml/src/evaluate_item_e_comparison.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/evaluate_item_e_comparison.py) | Re-evaluates classical v2 vs. DistilBERT v2 across all slices including `ai_polished_ott.csv` (`master_comparison_v2.json`). |
| [`ml/src/generate_architecture_diagram.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/generate_architecture_diagram.py) | Generates `docs/layered_architecture.png` and `docs/layered_architecture.svg`. |
| [`ml/src/generate_synthetic_reviews.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/generate_synthetic_reviews.py) | Generates synthetic positive/negative hotel reviews for OOD controls. |
| [`ml/src/prepare_ott_polish_sample.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/prepare_ott_polish_sample.py) | Selects a stratified 200-row sample (`ott_polish_source_sample_200.json`) from `ott_deception_5fold.csv` for AI-polish stress testing. |
| [`ml/src/save_deception_masked_models.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/save_deception_masked_models.py) | Fits `deception_masked_lr_v2.joblib` and `deception_masked_svc_v2.joblib` on all 1,596 Ott rows and verifies exact linear attribution parity (`< 1e-5`). |
| [`ml/src/train_classical.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/train_classical.py) | Trains v1 uncleaned classical authorship and deception baselines (`classical_metrics.json`). |
| [`ml/src/train_classical_v2.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/train_classical_v2.py) | Trains v2 cleaned classical authorship and 5-fold deception baselines, cross-dataset transfer, and balanced-4k variant (`classical_metrics_v2.json`). |
| [`ml/src/train_perplexity_v2.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/train_perplexity_v2.py) | Trains GPT-2 perplexity-augmented classical models, 1,000-resample 95% bootstrap CIs, and collinearity/single-feature audits (`perplexity_augmented_v2.json`). |
| [`ml/src/verify_ai_polished_ott.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/verify_ai_polished_ott.py) | Audits `ai_polished_ott.csv` for artifacts, surface length compression, and unigram Jaccard similarity (`ai_polished_ott_audit_v2.json`). |
| [`ml/src/verify_phase3.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/verify_phase3.py) | Runs v1 top-feature extraction, error inspection, bootstrap CIs, and TF-IDF cosine near-duplicate checks (`phase3_verification_v1.json`). |
| [`web/src/app/layout.tsx`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/web/src/app/layout.tsx) | Configures Next.js 15 root layout, `Newsreader` / `Plus_Jakarta_Sans` / `JetBrains_Mono` fonts, and page metadata. |
| [`web/src/app/page.tsx`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/web/src/app/page.tsx) | Implements the interactive UI: `/health` polling, 5 held-out example cards, 20–3000 char validation, 2×2 Verdict matrix, gauges, offset-based highlights, and warnings. |
| [`web/src/types/index.ts`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/web/src/types/index.ts) | Defines TypeScript interfaces matching the FastAPI contract (`AnalyzeResponse`, `HealthResponse`, `TokenExplanation`, `VerdictType`, etc.). |

### 1.4 Exact Python Function Signatures

- **`clean_text`** (`ml/src/data/cleaning.py:38`):
  ```python
  def clean_text(text: str) -> str:
  ```
- **`mask_entities`** (`ml/src/eval_deception_masking.py:70`) and span-preserving variant **`mask_entities_with_spans`** (`api/app/services/analyzer.py:98`):
  ```python
  def mask_entities(text: str) -> str:
  def mask_entities_with_spans(cleaned_text: str) -> tuple[str, list[tuple[str, int, int]]]:
  ```
- **`analyze` endpoint handler** (`api/app/main.py:199`) and **`analyze_review` service function** (`api/app/services/analyzer.py:465`):
  ```python
  async def analyze(request: Request, payload: AnalyzeRequest) -> AnalyzeResponse:
  def analyze_review(text: str) -> AnalyzeResponse:
  ```
- **Occlusion function** (`_cached_authorship_inference`, `api/app/services/analyzer.py:220-223`):
  ```python
  @lru_cache(maxsize=256)
  def _cached_authorship_inference(
      cleaned_text: str,
  ) -> tuple[float, tuple[tuple[str, float, int, int], ...], str]:
  ```
- **Combiner function** (`combine_predictions`, `api/app/services/combiner.py:12-15`):
  ```python
  def combine_predictions(
      authorship_label: Literal["human", "ai"],
      deception_label: Literal["genuine", "deceptive"],
  ) -> VerdictType:
  ```

---

## 2. Data Profiling (Per Dataset and Per Split)

### 2.1 Raw-to-Processed Deduplication Counts

Reproduced directly from [`ml/src/data/build_datasets.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/src/data/build_datasets.py) (`L22-L79`) against the raw files present on disk (`data/raw/ott/deceptive.csv`, `data/raw/salminen/fake_reviews_dataset.csv`, `data/raw/raid/raid_reviews.csv`):

| Raw Source File | Raw Rows | Filtered / Loaded Rows | Unique After Deduplication | Duplicates Removed | Sampled / Retained Rows | Source Code (`file:lines`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `data/raw/ott/deceptive.csv` | `1600` | `1600` | `1596` | `4` | `1596` | `ml/src/data/build_datasets.py:27,38-42` |
| `data/raw/salminen/fake_reviews_dataset.csv` | `40432` | `40432` | `40405` | `27` | `40405` | `ml/src/data/build_datasets.py:28,45-49` |
| `data/raw/raid/raid_reviews.csv` (`domain == 'reviews'`, `attack == 'none'`) | `33005` | `33005` | `32976` | `29` | `2829` (`943` human + `1886` AI across 11 models) | `ml/src/data/build_datasets.py:29-32,52-79` |
| **Total Raw Duplicates Removed** | — | — | — | **`60`** | **`44830`** | `ml/src/data/build_datasets.py:185-191` |

### 2.2 Processed Files on Disk vs. Missing Auxiliary Files

In `data/processed/`, the following files exist on disk:
- `data/processed/unified_dataset.csv` (`24,271,926` bytes)
- `data/processed/unified_dataset.parquet` (`13,141,495` bytes)
- `data/processed/train.csv` (`18,260,836` bytes)
- `data/processed/val.csv` (`2,342,735` bytes)
- `data/processed/test.csv` (`3,668,583` bytes)
- `data/processed/ott_deception_5fold.csv` (`1,382,319` bytes)

The following auxiliary evaluation/perplexity CSVs referenced in evaluation scripts are **missing on disk** in `data/processed/`:
- `data/processed/synthetic_hotel_ai.csv` — **MISSING** (evaluation metrics preserved in `ml/reports/ott_positive_control_v2.json`, `ml/reports/authorship_distilbert_v2.json`, `ml/reports/master_comparison_v2.json`).
- `data/processed/synthetic_hotel_plain.csv` — **MISSING** (evaluation metrics preserved in `ml/reports/synthetic_hotel_plain_eval_v2.json`).
- `data/processed/ai_polished_ott.csv` — **MISSING** (audit and evaluation metrics preserved in `ml/reports/ai_polished_ott_audit_v2.json`, `ml/reports/deception_distilbert_v2.json`, `ml/reports/master_comparison_v2.json`, `ml/reports/deception_distilbert_oof_v2.csv`).
- `data/processed/gpt2_perplexity_v2.csv` — **MISSING** (summary audit metrics preserved in `ml/reports/perplexity_augmented_v2.json`).

### 2.3 Exact Schema, Nulls, Label Counts & Word-Count Statistics

All processed CSVs (`unified_dataset.csv`, `train.csv`, `val.csv`, `test.csv`, `ott_deception_5fold.csv`) share the exact same 10 columns, pandas dtypes, and zero missing values:

- **Columns & pandas dtypes:** `row_id: object`, `original_id: object`, `source_id: object`, `text: object`, `source_dataset: object`, `authorship_label: object`, `deception_label: object`, `domain: object`, `split: object`, `deception_cv_fold: int64`.
- **Null counts per column:** `0` across every column in all 5 CSVs.

Word counts below were computed via Python `len(s.split())` on **raw `text`** (`RAW_WC`) and also verified on **`clean_text(text)`** (`CLEAN_WC`):

| File / Subset | Rows | `source_dataset` Breakdown | `authorship_label` Counts | `deception_label` Counts | Raw `text` Word Count (Mean / Median / P95) | Cleaned `clean_text()` Word Count (Mean / Median / P95) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `data/processed/unified_dataset.csv` | `44830` | `salminen`: `40405`, `raid`: `2829`, `ott`: `1596` | `human`: `22754`, `ai`: `22076` | `unknown`: `43234`, `deceptive`: `800`, `genuine`: `796` | `84.106803` / `45.000000` / `281.000000` | `84.139482` / `45.000000` / `281.000000` |
| `unified` → `salminen` | `40405` | `salminen`: `40405` | `human`: `20215`, `ai`: `20190` | `unknown`: `40405` | `67.490657` / `39.000000` / `234.000000` | `67.457988` / `39.000000` / `234.000000` |
| `unified` → `raid` | `2829` | `raid`: `2829` | `ai`: `1886`, `human`: `943` | `unknown`: `2829` | `284.974903` / `260.000000` / `650.400000` | `285.959350` / `260.000000` / `658.800000` |
| `unified` → `ott` | `1596` | `ott`: `1596` | `human`: `1596` | `deceptive`: `800`, `genuine`: `796` | `148.718045` / `127.500000` / `312.000000` | `148.718045` / `127.500000` / `312.000000` |
| `data/processed/train.csv` | `34531` | `salminen`: `32324`, `raid`: `2207` | `ai`: `17605`, `human`: `16926` | `unknown`: `34531` | `81.590658` / `42.000000` / `279.000000` | `81.628073` / `42.000000` / `279.000000` |
| `data/processed/val.csv` | `4365` | `salminen`: `4040`, `raid`: `325` | `ai`: `2250`, `human`: `2115` | `unknown`: `4365` | `83.120275` / `43.000000` / `283.000000` | `83.139519` / `43.000000` / `283.000000` |
| `data/processed/test.csv` | `5934` | `salminen`: `4041`, `ott`: `1596`, `raid`: `297` | `human`: `3713`, `ai`: `2221` | `unknown`: `4338`, `deceptive`: `800`, `genuine`: `796` | `99.474385` / `67.000000` / `287.000000` | `99.489383` / `67.000000` / `287.000000` |
| `data/processed/ott_deception_5fold.csv` | `1596` | `ott`: `1596` | `human`: `1596` | `deceptive`: `800`, `genuine`: `796` | `148.718045` / `127.500000` / `312.000000` | `148.718045` / `127.500000` / `312.000000` |

**Per-Label Raw Word Counts (`data/processed/unified_dataset.csv`):**
- `salminen[human]` (`n=20215`): mean=`73.643136`, median=`42.000000`, p95=`261.000000`
- `salminen[ai]` (`n=20190`): mean=`61.330560`, median=`35.000000`, p95=`211.550000`
- `raid[human]` (`n=943`): mean=`363.705196`, median=`285.000000`, p95=`921.900000`
- `raid[ai]` (`n=1886`): mean=`245.609756`, median=`247.000000`, p95=`416.750000`
- `ott[genuine]` (`n=796`): mean=`150.810302`, median=`130.000000`, p95=`326.750000`
- `ott[deceptive]` (`n=800`): mean=`146.636250`, median=`125.000000`, p95=`301.250000`

---

## 3. Figures (PNG, 200 DPI, `ml/reports/figures/`)

All figures below were generated at `200 dpi` (`(199.9996, 199.9996)` PNG pHYs metadata) in [`ml/reports/figures/`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures).

### 3.1 Class Balance per Dataset and per Split
![Class Balance](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/fig1_class_balance.png)  
*Source CSVs:* `data/processed/unified_dataset.csv`, `data/processed/train.csv`, `data/processed/val.csv`, `data/processed/test.csv`, `data/processed/ott_deception_5fold.csv`.

### 3.2 Word-Count Distribution by Label per Dataset
![Word Count Distribution](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/fig2_word_count_distribution.png)  
*Source CSV:* `data/processed/unified_dataset.csv` (raw whitespace-split word counts).

### 3.3 GPT-2 Perplexity by Label
> **Missing Artifact Statement:** `data/processed/gpt2_perplexity_v2.csv` is **not present on disk** in `data/processed/` (nor anywhere in the repository). Consequently, a per-row joined GPT-2 perplexity distribution plot by label could not be generated without fabricating data. Saved perplexity summary statistics remain available in [`ml/reports/perplexity_augmented_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/perplexity_augmented_v2.json) (`skeptic_audit.collinearity`: `train_perplexity_min=1.2323183503743362`, `train_perplexity_median=29.586124902093`, `train_perplexity_99th=344.2232982991958`, `train_perplexity_max=9145.606693218871`; `synthetic_hotel_ai` mean PPL `44.75` vs. `RAID AI` `24.76`) and [`ml/reports/synthetic_hotel_plain_eval_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/synthetic_hotel_plain_eval_v2.json) (`perplexity_mean=59.888830062646115`, `perplexity_median=56.956683464629435`).

### 3.4 Top 15 Features per Class (Authorship & Deception)
![Top 15 Features](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/fig3_top15_features.png)  
*Source files:* [`ml/reports/classical_metrics_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/classical_metrics_v2.json) (`authorship.models.tfidf_svc.top_features`) and [`api/models/deception_masked_lr_v2.joblib`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/api/models/deception_masked_lr_v2.joblib).

- **Authorship `tfidf_svc` (v2) Top 15 AI (`+`):** `'is a'`: `3.445497145883486`, `'the only'`: `3.1796868051290246`, `'will keep'`: `2.9966343781247975`, `'i will'`: `2.984833721352285`, `'and it'`: `2.880565364901934`, `'has the'`: `2.605939670208025`, `'very good'`: `2.491495789252937`, `'but it'`: `2.416480542921057`, `'have one'`: `2.397933587248806`, `'and the'`: `2.382911684145791`, `'have a'`: `2.2433927391409836`, `'i had'`: `2.1286631061423065`, `'go to'`: `2.0981822724209334`, `'reason i'`: `2.082173934747381`, `'other two'`: `2.0718213979093916`.
- **Authorship `tfidf_svc` (v2) Top 15 Human (`-`):** `'to'`: `-2.807507778157452`, `'for'`: `-2.626256002562537`, `'and'`: `-2.55232595981667`, `'but'`: `-2.241460810515432`, `'in'`: `-2.192720362175878`, `'with'`: `-2.1741436975364272`, `'it'`: `-2.090098817792484`, `'on'`: `-1.9867743793408497`, `'no'`: `-1.9610263826489904`, `'my'`: `-1.9556559653366572`, `'at'`: `-1.8746947823389384`, `'from'`: `-1.834002324323554`, `'was'`: `-1.761232793631543`, `'this'`: `-1.6431487930099034`, `'really'`: `-1.6008658675518468`.
- **Deception `deception_masked_lr_v2.joblib` Top 15 Deceptive (`+`):** `'entity entity'`: `3.3185432504379437`, `'entity hotel'`: `2.456534106625169`, `'my'`: `2.0972548822665926`, `'entity'`: `1.932459531018997`, `'luxury'`: `1.7584599066132034`, `'i'`: `1.6469129789265868`, `'when i'`: `1.4375514018514317`, `'and i'`: `1.3954826895113799`, `'experience'`: `1.3126047404119665`, `'my stay'`: `1.2356816153758967`, `'vacation'`: `1.2132726001350613`, `'i will'`: `1.1414166506215315`, `'hotel entity'`: `1.1370327222179342`, `'luxurious'`: `1.1082474641066355`, `'in entity'`: `1.0914737301289161`.
- **Deception `deception_masked_lr_v2.joblib` Top 15 Genuine (`-`):** `'location'`: `-1.959654440047081`, `'floor'`: `-1.663761875243733`, `'2'`: `-1.5049446692633253`, `'we'`: `-1.4269928755469066`, `'small'`: `-1.398166377221316`, `'4'`: `-1.2691215685101322`, `'rate'`: `-1.252770944633818`, `'on'`: `-1.2519131907427932`, `'great'`: `-1.1838598116974428`, `'3'`: `-1.1503733565557077`, `'bathroom'`: `-1.142152516964385`, `'breakfast'`: `-1.122184522157434`, `'no'`: `-1.1203319928212399`, `'street'`: `-1.114382197674244`, `'reviews'`: `-1.0991926023325724`.

### 3.5 Stylometric Feature Correlations with Label (Salminen vs. RAID)
![Stylometric Correlations](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/fig4_stylometric_correlations.png)  
*Source CSV & extractor:* `data/processed/unified_dataset.csv` processed with `clean_text()` and `StylometricExtractor` (`ml/src/features/stylometric.py`). Exact Pearson `r` with `authorship_label == 'ai'`:
- **Salminen (`N=40405`):** `burstiness`: `-0.1097404557549976`, `type_token_ratio`: `-0.24780729649875852`, `avg_word_length`: `-0.37287668569140403`, `punctuation_density`: `-0.027657725514109877`, `text_length`: `-0.12377318034583097`.
- **RAID (`N=2829`):** `burstiness`: `0.051094501835879456`, `type_token_ratio`: `0.05397985064789371`, `avg_word_length`: `0.2774677080142389`, `punctuation_density`: `-0.09648349579762791`, `text_length`: `-0.26939581653901035`.

### 3.6 ROC Curves and Confusion Matrices for Best Authorship & Deception Models
![ROC and Confusion Matrices](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/fig5_roc_confusion_best_models.png)  
*Source files:* [`ml/reports/authorship_distilbert_predictions_v2.csv`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/authorship_distilbert_predictions_v2.csv), [`ml/reports/authorship_distilbert_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/authorship_distilbert_v2.json), [`ml/reports/deception_distilbert_oof_v2.csv`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/deception_distilbert_oof_v2.csv), [`ml/reports/master_comparison_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/master_comparison_v2.json), and live 5-fold OOF execution on `data/processed/ott_deception_5fold.csv` (note: live scikit-learn `1.7.2` 5-fold OOF run yielded `macro_f1=0.900376`, `roc_auc=0.955471`, `cm=[[719, 77], [82, 718]]`, whereas saved `master_comparison_v2.json` records `macro_f1=0.8934822038489624`, `roc_auc=0.9553611809045226`, `cm=[[716, 80], [90, 710]]`, which is plotted in the lower-right confusion matrix).

### 3.7 Cross-Dataset Transfer (Salminen → RAID and RAID → Salminen)
![Cross-Dataset Transfer](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/fig6_cross_dataset_transfer.png)  
*Source JSONs:* [`ml/reports/perplexity_augmented_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/perplexity_augmented_v2.json) and [`ml/reports/classical_metrics_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/classical_metrics_v2.json).

### 3.8 AI-Rewritten Ott Stress Test (Originals vs. `ai_polished_ott.csv`)
![AI-Rewritten Ott](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/fig7_ai_rewritten_ott.png)  
*Source JSONs:* [`ml/reports/master_comparison_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/master_comparison_v2.json) and [`ml/reports/deception_distilbert_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/deception_distilbert_v2.json).

### 3.9 Effect of Text Cleaning Before and After
![Text Cleaning Effect](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/fig8_text_cleaning_effect.png)  
*Source JSONs:* [`ml/reports/cleaning_audit_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/cleaning_audit_v2.json), [`ml/reports/classical_metrics.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/classical_metrics.json), and [`ml/reports/classical_metrics_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/classical_metrics_v2.json).

---

## 4. Testing & Evaluation Controls

### 4.1 Backend Pytest Suite (`.\.venv\Scripts\python.exe -m pytest api/tests/ -v`)

Executed in `.venv` (`Python 3.10.8`, `pytest-8.3.4`): **17 passed, 1 warning in 25.83s** (warning: `DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated` in `starlette/testclient.py:36`). All assertions verified in [`api/tests/test_api.py`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/api/tests/test_api.py):

| Pytest Test Name | Source (`file:lines`) | What It Checks | Real Result |
| :--- | :--- | :--- | :--- |
| `test_health_endpoint_hybrid` | `api/tests/test_api.py:37-43` | `GET /health` returns HTTP `200`, `status == "ok"`, `mode == "hybrid"`. | `PASSED` |
| `test_stub_fallback_when_models_missing` | `api/tests/test_api.py:46-63` | Patching `settings.MODELS_DIR` to an empty directory causes `/health` and `/analyze` to fall back to `"stub"` mode with demo + required warnings. | `PASSED` |
| `test_analyze_valid_input` | `api/tests/test_api.py:66-97` | `POST /analyze` conforms to `AnalyzeResponse` bounds, verdict mapping, explanations list, mode, and `REQUIRED_WARNINGS`. | `PASSED` |
| `test_all_four_verdict_wordings` | `api/tests/test_api.py:100-111` | `combine_predictions()` and `VERDICT_DISPLAY_TEXT` map all 4 quadrants to exact user-facing strings. | `PASSED` |
| `test_conditional_ai_deception_warning` | `api/tests/test_api.py:114-123` | `_build_warnings(0.15)` omits `AI_DECEPTION_WARNING`; `_build_warnings(0.75)` includes it. | `PASSED` |
| `test_deception_linear_attribution_parity_and_sign` | `api/tests/test_api.py:126-160` | Loaded `deception_masked_lr_v2.joblib` word-span attribution sum + intercept equals `decision_function` within `1e-5` and spans are non-overlapping. | `PASSED` |
| `test_analyze_offsets_non_overlapping` | `api/tests/test_api.py:163-184` | `/analyze` returns `cleaned_text == clean_text(sample)` and non-overlapping `start`/`end` offsets matching `ct[start:end] == token` on both axes. | `PASSED` |
| `test_length_based_occlusion_routing` | `api/tests/test_api.py:187-203` | `_cached_authorship_inference` routes `<= 60` words to `"word"` occlusion and `> 60` words to `"sentence"` occlusion. | `PASSED` |
| `test_analyze_determinism` | `api/tests/test_api.py:206-216` | Repeated `POST /analyze` calls on identical input produce identical probabilities, verdicts, and explanations. | `PASSED` |
| `test_analyze_text_too_short` | `api/tests/test_api.py:219-222` | Text under 20 chars returns HTTP `422`. | `PASSED` |
| `test_analyze_text_too_long` | `api/tests/test_api.py:225-229` | Text over 3000 chars returns HTTP `422`. | `PASSED` |
| `test_analyze_cleaning` | `api/tests/test_api.py:232-240` | Input containing chat preamble and `<br />` HTML tags is cleaned and analyzed returning HTTP `200`. | `PASSED` |
| `test_ready_endpoint_and_503_when_not_ready` | `api/tests/test_api.py:243-258` | `GET /ready` returns `200` (`{"ready": True, "mode": ...}`) when ready and `503` (`{"ready": False, "mode": "loading"}`) when `models_ready` is `False`. | `PASSED` |
| `test_version_endpoint` | `api/tests/test_api.py:261-271` | `GET /version` returns non-empty `git_commit` and valid 64-char hex SHA-256 digests in `models`. | `PASSED` |
| `test_rate_limiting_429` | `api/tests/test_api.py:274-288` | Per-IP rate limit patched to `"2/minute"` allows 2 requests (`200`) and returns `429` on the 3rd request. | `PASSED` |
| `test_inference_timeout_504` | `api/tests/test_api.py:291-306` | Slow inference exceeding `0.05s` timeout returns HTTP `504` with `"Analysis timed out after 60 seconds"`. | `PASSED` |
| `test_log_safety_no_review_text_logged` | `api/tests/test_api.py:309-343` | Structured `api.access` log contains exact 7 metadata keys (`request_id`, `latency_ms`, `mode`, `text_length`, `method`, `path`, `status_code`) and zero review text substrings. | `PASSED` |

### 4.2 Frontend TypeScript & Next.js Build Checks

- **`cd web ; npx tsc --noEmit`**: Exit code `TSC_EXIT=0` (clean, no errors).
- **`cd web ; npm run build`**:
  - Inside offline sandbox: failed (`BUILD_EXIT=1`) due to `next/font/google` unable to reach `https://fonts.googleapis.com` for `Newsreader`, `Plus Jakarta Sans`, `JetBrains Mono`.
  - With network enabled (`BypassSandbox: true`): Exit code `BUILD_EXIT=0`. Key stdout:
    - `▲ Next.js 15.1.7`
    - `✓ Compiled successfully`
    - `✓ Generating static pages (5/5)`
    - `Route (app): / (6.55 kB, First Load JS 112 kB), /_not-found (979 B, 106 kB), /icon.svg (0 B, 0 B); First Load JS shared by all 105 kB`

### 4.3 Evaluation Controls Summary

| Evaluation Control | Exact File Path | Exact Verified Results |
| :--- | :--- | :--- |
| Trivial `length_only` (v1 & v2) | [`ml/reports/classical_metrics.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/classical_metrics.json), [`ml/reports/classical_metrics_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/classical_metrics_v2.json) | **v1 Authorship:** Salminen Macro F1=`0.47336176573226807`, RAID=`0.3279518835074391`, Val=`0.4756221820232268`; **v1 Deception:** Ott 5-fold mean Macro F1=`0.4949993064125012`. **v2 Authorship:** Salminen=`0.4733399988746489`, RAID=`0.3279518835074391`, Val=`0.47514878088143386`; **v2 Deception:** mean Macro F1=`0.4949993064125012`, `std=0.020558322474513974`, `roc_auc=0.5142918877751572`, OOF Macro F1=`0.495051251396429`, `cm=[[294, 502], [289, 511]]`. |
| Entity-masking ablation (30 terms) | [`ml/reports/deception_masking_ablation_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/deception_masking_ablation_v2.json) (`L249-L353`) | `tfidf_lr`: unmasked `0.8940899866756447` → masked `0.8934592411797064` (`delta_macro_f1=-0.000630745495938223`, `delta_roc_auc=-0.0007371265723269405`); `tfidf_svc`: unmasked `0.9028220134577589` → masked `0.8965759173036384` (`delta_macro_f1=-0.006246096154120528`); `stylometric_lr`: `0.6507618002594239` → `0.5983077830235024` (`delta=-0.05245401723592147`). DistilBERT ([`deception_distilbert_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/deception_distilbert_v2.json)): unmasked CV mean `0.8837372801098201` → masked `0.8819125098376703`. |
| `ott_deception_5fold.csv` held-out authorship check (`N=1596` human) | [`ml/reports/authorship_distilbert_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/authorship_distilbert_v2.json) (`L1132-L1154`), [`ml/reports/ott_positive_control_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/ott_positive_control_v2.json) (`L29-L51`) | `DistilBERT full_train`: `33 / 1596` (`2.0676691729323307%`) predicted AI (`truthful_genuine`: `4/796 = 0.5025125628140703%`; `deceptive`: `29/800 = 3.6249999999999996%`). `tfidf_svc` (v2): `6 / 1596` (`0.37593984962406013%`). `tfidf_plus_ppl_svc`: `15 / 1596` (`0.9398496240601504%`). `stylometric_lr`: `564 / 1596` (`35.338345864661655%`). |
| `synthetic_hotel_ai.csv` positive control (`N=200`) | [`ml/reports/ott_positive_control_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/ott_positive_control_v2.json) (`L5-L28,53-56`), [`ml/reports/authorship_distilbert_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/authorship_distilbert_v2.json) (`L1086-L1108`) | `DistilBERT full_train`: `0 / 200` (`0.0%`), `mean_prob_ai=0.0009215261066856329`. `tfidf_svc` (v2): `4 / 200` (`2.0%`), `mean_prob_ai=0.07371029038735243` (`has_statistical_power: false`). `tfidf_plus_ppl_svc`: `2 / 200` (`1.0%`), `mean_prob_ai=0.09965783163127845`. `stylometric_plus_ppl_lr`: `17 / 200` (`8.5%`). |
| `synthetic_hotel_plain.csv` (`N=100`, `"Write a hotel review"`) | [`ml/reports/synthetic_hotel_plain_eval_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/synthetic_hotel_plain_eval_v2.json) (`L1-L26`) | `DistilBERT full_train`: `2 / 100` (`2.0%`), `mean_prob_ai=0.028192920610308647`, `median_prob_ai=0.00042703255894593894`. `tfidf_plus_ppl_svc`: `9 / 100` (`9.0%`), `mean_prob_ai=0.1751203551748243`, `median_prob_ai=0.11942926255030663`. GPT-2 perplexity: `perplexity_mean=59.888830062646115`, `perplexity_median=56.956683464629435`. |
| `ai_polished_ott.csv` paired flip-rate control (`N=200`) | [`ml/reports/master_comparison_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/master_comparison_v2.json) (`L283-L635`), [`ml/reports/deception_distilbert_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/deception_distilbert_v2.json), [`ml/reports/ai_polished_ott_audit_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/ai_polished_ott_audit_v2.json) | Authorship recall (`DistilBERT` & `tfidf_svc`): `0 / 200` (`0.0%`). Deception flip rates (`200` pairs): `tfidf_lr` unmasked `13.0%` (`26`, Macro F1 `0.884928` → `0.814995`), `tfidf_lr` masked `12.5%` (`25`, `0.869883` → `0.834963`), `tfidf_svc` unmasked `13.5%` (`27`, `0.909991` → `0.854996`), `tfidf_svc` masked `11.5%` (`23`, `0.899990` → `0.854996`), `DistilBERT` unmasked `15.5%` (`31` all genuine→deceptive, `0.909919` → `0.787735`), `DistilBERT` masked `15.0%` (`30` all genuine→deceptive, `0.899960` → `0.794048`). Word compression: `orig_mean_words=151.63` → `rew_mean_words=108.48` (`word_ratio.mean=0.778`, `char_ratio.mean=0.8486`, `unigram_jaccard.mean=0.288`). |
| Near-duplicate cosine similarity check | [`ml/reports/phase3_verification_v1.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/phase3_verification_v1.json) (`item_5_near_duplicates`) | `salminen` (`total_test_rows=4041`): `near_duplicate_count=39` (`0.009651076466221232`), `macro_f1_before=0.933179842601162`, `macro_f1_after=0.9325336657345148`, `macro_f1_diff=-0.0006461768666472523`. `raid` (`total_test_rows=297`): `near_duplicate_count=2` (`0.006734006734006734`), `macro_f1_before=0.8297181079789775`, `macro_f1_after=0.8289855072463768`, `macro_f1_diff=-0.00073260073260073`. |
| GPT-2 perplexity collinearity & single-feature ablation | [`ml/reports/perplexity_augmented_v2.json`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/perplexity_augmented_v2.json) (`skeptic_audit`) | `mean_log_prob_vs_perplexity_pearson=-0.5517272046657731`, `spearman=-1.0`, `mean_log_prob_vs_std_log_prob_pearson=-0.8081451039157298`. Single-feature ablation on `stylometric_lr`: base (`Val=0.6698306757354379`, `Salminen=0.7048310845308701`, `RAID=0.33140432553479876`, `synth=0.0%`); `+ mean_log_prob` (`Val=0.8468506645074569`, `Salminen=0.8482736185999573`, `RAID=0.7945552389996835`, `synth=17.5%`); `+ perplexity` (`Val=0.7977984083241386`, `Salminen=0.8077902432316134`, `RAID=0.6245601248163628`, `synth=9.5%`); `+ std_log_prob` (`Val=0.8157982694340158`, `Salminen=0.8235581361382933`, `RAID=0.6296254307999274`, `synth=0.5%`); `+ all 3` (`Val=0.8517096118979912`, `Salminen=0.851020322675944`, `RAID=0.7779646761984862`, `synth=8.5%`). |

---

## 5. Code for the Appendix

### 5.1 `clean_text` (`ml/src/data/cleaning.py:38-67`)

```python
def clean_text(text: str) -> str:
    """
    Standard text cleaning pipeline for review text:
    1. Unescapes HTML entities (&amp;, &quot;, &#39;, etc.)
    2. Strips HTML tags (<br />, <p>, etc.)
    3. Normalizes unicode quotes, apostrophes, dashes, and spaces
    4. Removes leading chat preambles (e.g. 'Sure! Here's my review of ...:')
    5. Collapses multiple whitespace characters to a single space and strips.
    """
    if not isinstance(text, str) or not text:
        return ""

    # 1. Unescape HTML entities
    cleaned = html.unescape(text)

    # 2. Strip HTML tags (replace with space to prevent concatenating adjacent words)
    cleaned = HTML_TAG_PATTERN.sub(" ", cleaned)

    # 3. Normalize unicode quotes and dashes
    for char, replacement in UNICODE_QUOTES_DASHES.items():
        if char in cleaned:
            cleaned = cleaned.replace(char, replacement)

    # 4. Remove leading chat preambles
    cleaned = PREAMBLE_PATTERN.sub("", cleaned)

    # 5. Collapse repeated whitespace and strip
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned
```

### 5.2 `mask_entities` (`ml/src/eval_deception_masking.py:66-71`)

```python
sorted_terms = sorted(ENTITY_TERMS, key=len, reverse=True)
pattern_str = r"\b(?:" + "|".join(re.escape(t) for t in sorted_terms) + r")\b"
ENTITY_REGEX = re.compile(pattern_str, re.IGNORECASE)

def mask_entities(text: str) -> str:
    return ENTITY_REGEX.sub("[ENTITY]", text)
```

### 5.3 `/analyze` Endpoint Handler (`api/app/main.py:198-230`)

```python
@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: Request, payload: AnalyzeRequest) -> AnalyzeResponse:
    """
    Analyze review text across both Authorship and Deception dimensions.
    Enforces per-IP rate limiting, max text length, and a 60-second inference timeout.
    """
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    client_ip = forwarded or (request.client.host if request.client else "unknown")
    max_req, window_sec = parse_rate_limit(settings.RATE_LIMIT)
    if not rate_limiter.allow(client_ip, max_req, window_sec):
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({settings.RATE_LIMIT}). Please try again later.",
        )

    text = payload.text.strip()
    if len(text) < settings.MIN_TEXT_LENGTH or len(text) > settings.MAX_TEXT_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"Text length must be between {settings.MIN_TEXT_LENGTH} and {settings.MAX_TEXT_CHARS} characters.",
        )

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(analyze_review, text),
            timeout=settings.INFERENCE_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Analysis timed out after 60 seconds")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {type(exc).__name__}") from exc
```

### 5.4 Combiner (`api/app/services/combiner.py:1-23`)

```python
from typing import Literal

VerdictType = Literal["genuine_human", "deceptive_human", "ai_genuine", "ai_deceptive"]

VERDICT_DISPLAY_TEXT: dict[VerdictType, str] = {
    "genuine_human": "No AI or deception signal found",
    "deceptive_human": "Deception signal found; no AI signal",
    "ai_genuine": "AI-written signal; no deception signal",
    "ai_deceptive": "AI-written and deception signals found",
}

def combine_predictions(
    authorship_label: Literal["human", "ai"],
    deception_label: Literal["genuine", "deceptive"],
) -> VerdictType:
    """
    Combine independent authorship and deception predictions into one of four distinct verdicts.
    Crucially maintains independent dimensions and does not collapse them into a single score.
    """
    if authorship_label == "human":
        return "genuine_human" if deception_label == "genuine" else "deceptive_human"
    else:  # authorship_label == "ai"
        return "ai_genuine" if deception_label == "genuine" else "ai_deceptive"
```

### 5.5 Occlusion Function (`api/app/services/analyzer.py:220-289`)

```python
@lru_cache(maxsize=256)
def _cached_authorship_inference(
    cleaned_text: str,
) -> tuple[float, tuple[tuple[str, float, int, int], ...], str]:
    """
    Predict AI probability and compute non-overlapping DistilBERT occlusion attributions
    with exact character offsets into cleaned_text:
    - len(words) > 60: sentence-level occlusion directly.
    - len(words) <= 60: word-level occlusion directly.
    Positive weight indicates class 1 (AI); negative indicates class 0 (Human).
    """
    base_prob = float(_predict_distilbert_probs([cleaned_text], batch_size=1)[0])
    words = cleaned_text.split()
    attributions: list[tuple[str, float, int, int]] = []

    if len(words) > 60:
        granularity = "sentence"
        sent_spans: list[tuple[int, int]] = []
        for m in re.finditer(r"[^.!?]+(?:[.!?]+|$)", cleaned_text):
            s, e = m.start(), m.end()
            while s < e and cleaned_text[s].isspace():
                s += 1
            while e > s and cleaned_text[e - 1].isspace():
                e -= 1
            if e > s:
                sent_spans.append((s, e))

        if len(sent_spans) > 1:
            sent_candidates = [
                (
                    s,
                    e,
                    cleaned_text[s:e],
                    (cleaned_text[:s] + " " + cleaned_text[e:]).strip(),
                )
                for s, e in sent_spans
            ]
            sent_probs = _predict_distilbert_probs([c[3] for c in sent_candidates], batch_size=16)
            for (s, e, span_text, _), occ_prob in zip(sent_candidates, sent_probs):
                attributions.append((span_text, round(float(base_prob - occ_prob), 4), s, e))
    else:
        granularity = "word"
        candidates: list[tuple[int, int, str, str]] = []
        seen_tokens: set[str] = set()
        for m in re.finditer(r"\S+", cleaned_text):
            s, e = m.start(), m.end()
            while s < e and not cleaned_text[s].isalnum():
                s += 1
            while e > s and not cleaned_text[e - 1].isalnum():
                e -= 1
            if e - s < 2:
                continue
            span_text = cleaned_text[s:e]
            norm_tok = span_text.lower()
            if norm_tok in seen_tokens:
                continue
            seen_tokens.add(norm_tok)
            occluded = (cleaned_text[: m.start()] + " " + cleaned_text[m.end() :]).strip()
            candidates.append((s, e, span_text, occluded))

        if candidates:
            occluded_probs = _predict_distilbert_probs(
                [c[3] for c in candidates], batch_size=32
            )
            for (s, e, span_text, _), occ_prob in zip(candidates, occluded_probs):
                weight = round(float(base_prob - occ_prob), 4)
                attributions.append((span_text, weight, s, e))

    attributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return base_prob, tuple(attributions[:12]), granularity
```

### 5.6 Production Masked Deception Model Training & Attribution Parity (`ml/src/save_deception_masked_models.py:97-139`)

```python
def main() -> None:
    ott_df = pd.read_csv(DATA_PATH)
    assert len(ott_df) == 1596, f"Expected 1596 Ott rows, got {len(ott_df)}"

    X_masked = ott_df["text"].fillna("").astype(str).apply(clean_text).apply(mask_entities)
    y = (ott_df["deception_label"] == "deceptive").astype(int).to_numpy()

    svc_pipe = Pipeline([
        ("tfidf", build_vectorizer()),
        ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, dual=False, random_state=SEED), method="sigmoid", cv=3)),
    ])
    svc_pipe.fit(X_masked, y)

    lr_pipe = Pipeline([
        ("tfidf", build_vectorizer()),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
    ])
    lr_pipe.fit(X_masked, y)

    sample_texts = [
        ott_df["text"].iloc[0],
        ott_df["text"].iloc[800],
        "We stayed at the Palmer House in Chicago. Everything was pure perfection and flawless luxury!",
    ]
    verify_lr_attribution(lr_pipe, sample_texts)
    verify_svc_averaged_margin(svc_pipe, sample_texts)
```

### 5.7 DistilBERT Authorship Fine-Tuning Cells (`ml/notebooks/train_authorship_distilbert.ipynb`, Cell 5 & Cell 6)

```python
# Cell 5a: Training Helper & Regime 1 (full_train) (lines 1-134 of cell index 5)
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
# GTX 1650 (TU117) lacks FP16 Tensor Cores and runs ~4.3x faster in fp32 (2.47 GB VRAM); Colab T4/L4/A100 use fp16=True
USE_FP16 = torch.cuda.is_available() and ("1650" not in gpu_name)
print(f"Using fp16={USE_FP16} (GPU='{gpu_name}')")


def build_training_args(output_dir: str) -> TrainingArguments:
    kwargs = {
        "output_dir": output_dir,
        "learning_rate": 2e-5,
        "num_train_epochs": 3,
        "per_device_train_batch_size": 16,
        "gradient_accumulation_steps": 2,
        "per_device_eval_batch_size": 32,
        "fp16": USE_FP16,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "dataloader_num_workers": 0,
        "logging_strategy": "steps",
        "logging_steps": 100,
        "report_to": "none",
        "seed": SEED,
        "data_seed": SEED,
    }
    if "eval_strategy" in ta_params:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"
    return TrainingArguments(**kwargs)
```

*(Full `run_training_regime("full_train", ...)` in `ml/notebooks/train_authorship_distilbert.ipynb` cell 5 `L40-L134` and cell 6 `regime_results["balanced_salminen_4k"] = run_training_regime("balanced_salminen_4k", train_balanced, TEMP_WORK_DIR)`.)*

---

## 6. Environment, Hardware & Performance

### 6.1 Runtime & Library Versions

- **Python (`.venv\Scripts\python.exe`):** `Python 3.10.8`
- **Node.js / npm:** `v20.14.0` / `10.7.0`
- **Python Libraries (`importlib.metadata` in `.venv`):**
  - `torch==2.14.1`
  - `transformers==5.20.2`
  - `scikit-learn==1.7.2`
  - `pandas==2.3.3`
  - `numpy==2.2.6`
  - `scipy==1.15.3`
  - `joblib==1.6.0`
  - `fastapi==0.115.8`
  - `uvicorn==0.34.0`
  - `pydantic==2.10.6`
  - `pytest==8.3.4`
  - `matplotlib==3.10.9`
  - `datasets==5.2.0`
  - `accelerate==1.15.0`
  - `psutil==7.2.2`
- **Frontend Packages (`web/package.json:10-25`):**
  - `next`: `15.1.7`, `react`: `^19.0.0`, `react-dom`: `^19.0.0`, `clsx`: `^2.1.1`, `tailwind-merge`: `^2.6.0`, `typescript`: `^5.7.3`, `tailwindcss`: `^3.4.17`.

### 6.2 Recorded Training Hardware & Runtimes

- **GPU Hardware (`ml/notebooks/train_authorship_distilbert.ipynb` Cell 1, `ml/notebooks/train_deception_distilbert.ipynb` Cell 1, `ml/notebooks/perplexity.ipynb` Cell 1):** `NVIDIA GeForce GTX 1650`, `VRAM Total: 4.29 GB`, `PyTorch: 2.6.0+cu124 | Transformers: 5.24.1 | Device: cuda`, `fp16=False`.
- **Authorship DistilBERT Training Runtimes (`api/models/authorship_distilbert_v2_metadata.json:23-24,84-85`):**
  - `full_train` (`34,531` rows): `train_runtime_sec = 4667.279160499573`, `peak_vram_gb = 2.486649856`.
  - `balanced_salminen_4k` (`10,207` rows): `train_runtime_sec = 1636.6821699142456`, `peak_vram_gb = 2.485602304`.
- **Deception DistilBERT 5-Fold CV Runtimes (`ml/reports/deception_distilbert_v2.json`):**
  - `unmasked`: per-fold runtimes `296.0199067592621`, `287.07203102111816`, `197.9528307914734`, `262.45986342430115`, `263.0867326259613` sec; `final_full_ott_runtime_sec = 213.75601530075073`.
  - `name_masked`: per-fold runtimes `264.45091223716736`, `263.9243428707123`, `265.2472620010376`, `265.2851405143738`, `266.3729429244995` sec; `final_full_ott_runtime_sec = 215.74914646148682`.

### 6.3 Model Files Present & Missing in `api/models/`

| Relative Path in `api/models/` | Exact Size (Bytes) | Exact Size (MiB, `bytes / 1048576`) | Status |
| :--- | ---: | ---: | :--- |
| `.gitkeep` | `2` | `0.000002` | Present |
| `authorship_distilbert_v2/config.json` | `664` | `0.000633` | Present |
| `authorship_distilbert_v2/model.safetensors` | `267832560` | `255.425034` | Present |
| `authorship_distilbert_v2/tokenizer.json` | `711661` | `0.678693` | Present |
| `authorship_distilbert_v2/tokenizer_config.json` | `351` | `0.000335` | Present |
| `authorship_distilbert_v2/training_args.bin` | `5265` | `0.005021` | Present |
| `authorship_distilbert_v2_metadata.json` | `4649` | `0.004434` | Present |
| `classical_metadata.json` | `1258` | `0.001200` | Present |
| `classical_metadata_v2.json` | `1258` | `0.001200` | Present |
| `deception_distilbert_masked_v2_metadata.json` | `621` | `0.000592` | Present |
| `deception_distilbert_v2_metadata.json` | `612` | `0.000584` | Present |
| `deception_masked_lr_v2.joblib` | `230692` | `0.220005` | Present (Production) |
| `deception_masked_svc_v2.joblib` | `312193` | `0.297730` | Present |

**Missing expected / previously referenced model artifacts in `api/models/`:**
- `authorship_classical.joblib` & `authorship_classical_v2.joblib` — **MISSING**
- `deception_classical.joblib` & `deception_classical_v2.joblib` — **MISSING**
- `authorship_best_ppl_v2.joblib` — **MISSING**
- `deception_distilbert_v2/` & `deception_distilbert_masked_v2/` (v2 directories) and `authorship_distilbert/` & `deception_distilbert/` (v1 directories) — **MISSING**
- ONNX INT8 exported model directory — **NOT DEPLOYED** (rejected by quality gate, `decision: "keep_pytorch"` in `ml/reports/onnx_int8_benchmark_v2.json`).

### 6.4 Cold/Warm Inference Latency & RSS Memory (`hybrid` Mode)

Measured via `TestClient(app)` + `psutil==7.2.2` on a 142-word (`886`-char) review in active **`"hybrid"`** mode:
- **FastAPI Lifespan Startup Load (`authorship_distilbert_v2` + `deception_masked_lr_v2`):** `17569.53 ms`
- **Cold `/analyze` (first uncached request, 142 words):** `955.97 ms` (HTTP `200`, `mode: "hybrid"`, middleware `latency_ms: 951.33`)
- **Warm Cached `/analyze` (identical 142-word text hitting `@lru_cache`):** `13.76 ms` (HTTP `200`, middleware `latency_ms: 10.2`)
- **Warm Uncached `/analyze` (modified 142-word text, 885 chars, models hot in RAM):** `616.34 ms` (HTTP `200`, middleware `latency_ms: 611.89`)
- **Process RSS Memory (`psutil`):** Before startup load: `158.29 MiB` (`165.98 MB`); After model load: `683.25 MiB`; After cold request: `697.25 MiB`; After warm requests: `725.55 MiB`.

---

## 7. Deployment Steps Status

Recent `git log --oneline -n 20` commits observed:
- `2ac72ec` `docs,ml: add 5-layer architecture diagram and submission guide deliverables`
- `5c0d663` `ml,docs: complete Docker smoke-test and STEP 2 ONNX INT8 evaluation gate (keep_pytorch)`
- `ae73a05` `feat(web,docs): Step 4 frontend hardening (65s timeout, cold-start/privacy notices, mailto, .env.example, README)`
- `e8a9b83` `build(docker): Step 3 containerize FastAPI hybrid backend with CPU PyTorch and non-root appuser`
- `0de2f2a` `feat(api): Step 1 API hardening (env config, /ready, /version, rate limit, 60s timeout, safe JSON logging)`

| Deployment Step | Commit(s) | Status | Verified Evidence & Unverified / Blocked Items |
| :--- | :--- | :--- | :--- |
| **Step 1: API Hardening** | `0de2f2a`, `bd36822` | **Verified** | `api/app/config.py` env vars (`ALLOWED_ORIGINS`, `RATE_LIMIT`, `MODEL_DIR`, `MAX_TEXT_CHARS`, `INFERENCE_TIMEOUT_SECONDS`), `/ready` (`200`/`503`), `/version` (commit SHA + SHA-256 hashes), per-IP `SlidingWindowRateLimiter`, `60.0s` timeout (`504`), and metadata-only `api.access` JSON logger all verified by 17/17 passing pytest tests. |
| **Step 2: ONNX INT8 Export & Gate** | `5c0d663` | **Evaluated & Rejected (`keep_pytorch`)** | `ml/reports/onnx_int8_benchmark_v2.json`: INT8 reduced size (`255.54 MB -> 64.25 MB`) and 150w latency (`0.9583s -> 0.0926s`), but RAID Macro F1 dropped `-0.013617` (`0.883307 -> 0.869690`), failing the `<= 0.005` gate (`adopted: false`, `decision: "keep_pytorch"`). |
| **Step 3: Docker Containerization** | `e8a9b83`, `5c0d663` | **Files Present (Docker not re-run in this session)** | `api/Dockerfile` (Python 3.11-slim, CPU PyTorch, `COPY api/models/`, non-root `appuser`, port `8000`) and `.dockerignore` verified on disk; `5c0d663` records prior smoke-test completion, not re-executed in this session. |
| **Step 4: Frontend Hardening** | `ae73a05`, `077ebe2`, `7fd136f` | **Verified** | `web/.env.example`, `web/next.config.mjs` `/api/*` rewrite, `web/src/app/page.tsx` (`65_000 ms` AbortController, privacy & cold-start notices, `mailto:` link), `README.md`, `npx tsc --noEmit` (`0`), and `npm run build` (`0`). |

---

## 8. Five UI Screenshots at 1600 px Width

Captured via headless Chrome (`1600px` viewport width, `captureBeyondViewport: true`, `200 dpi`) against the live local Next.js (`http://localhost:3000`) + FastAPI (`http://127.0.0.1:8000`) servers running in **`hybrid`** mode. Both temporary servers were terminated immediately after capture.

| # | Example Card | Screenshot Path | Dimensions | Live `hybrid` Mode Result Observed in UI |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Salminen (Human) | [`ml/reports/figures/ui_1_salminen_human.png`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/ui_1_salminen_human.png) | `1600×2106` | `verdict: ai_genuine` (`AI 78.8%`, `Genuine 48.1%` near-threshold + conditional warning + scope warnings) |
| 2 | Salminen (AI) | [`ml/reports/figures/ui_2_salminen_ai.png`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/ui_2_salminen_ai.png) | `1600×2049` | `verdict: ai_genuine` (`AI 100.0%`, `Genuine 40.8%` near-threshold + conditional warning + scope warnings) |
| 3 | RAID (AI) | [`ml/reports/figures/ui_3_raid_ai.png`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/ui_3_raid_ai.png) | `1600×2106` | `verdict: ai_deceptive` (`AI 99.9%`, `Deceptive 52.8%` near-threshold + conditional warning + scope warnings) |
| 4 | Ott · Truthful | [`ml/reports/figures/ui_4_ott_truthful.png`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/ui_4_ott_truthful.png) | `1600×1873` | `verdict: genuine_human` (`Human / AI 0.0%`, `Genuine / Deceptive 28.5%` + scope warnings) |
| 5 | Ott · Deceptive | [`ml/reports/figures/ui_5_ott_deceptive.png`](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/ui_5_ott_deceptive.png) | `1600×1989` | `verdict: ai_deceptive` (`AI 100.0%` — false-positive AI flag on Ott human hotel text — `Deceptive 76.6%` + conditional warning + scope warnings) |

![UI 1 Salminen Human](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/ui_1_salminen_human.png)
![UI 2 Salminen AI](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/ui_2_salminen_ai.png)
![UI 3 RAID AI](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/ui_3_raid_ai.png)
![UI 4 Ott Truthful](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/ui_4_ott_truthful.png)
![UI 5 Ott Deceptive](file:///c:/Users/haarish/.gemini/antigravity/scratch/fake-review-detector/ml/reports/figures/ui_5_ott_deceptive.png)
