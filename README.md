# Detection of Fake and AI-Generated Reviews: A Combined Approach for E-Commerce Trust and Safety

**Degree:** M.Sc. Data Science Minor Project  
**Operating System:** Windows  
**Architecture:** Next.js 15 (App Router, TypeScript, Tailwind CSS) + FastAPI (Python 3.10+)

---

## 1. Project Overview

Online reviews suffer from two distinct integrity threats that must not be conflated:
1. **Authorship Risk:** Synthetic vs. Human origin (LLM-generated text vs. human-written text).
2. **Deception Risk:** Fraudulent vs. Truthful intent (paid promotional spam or deceptive reviews vs. authentic customer experience).

This system evaluates both dimensions independently, feeds them into a 2D combiner matrix, and delivers one of four actionable verdicts:
- `genuine_human`: `"No AI or deception signal found"`
- `deceptive_human`: `"Deception signal found; no AI signal"`
- `ai_genuine`: `"AI-written signal; no deception signal"`
- `ai_deceptive`: `"AI-written and deception signals found"`

Along with the verdict, an explanation service highlights the specific tokens or sentences pushing each judgment (`+` = AI / Deceptive, `-` = Human / Genuine), and surfaces domain-scope warnings.

---

## 2. Directory Structure

```text
fake-review-detector/
  README.md
  .gitignore
  docs/
    architecture.md          # Full layered architecture and flow diagram
    decisions.md             # Architectural decision records (ADR 001 - ADR 010)
  web/                       # Next.js 15 App Router Frontend
    package.json
    tsconfig.json
    src/
      app/                   # Layout, page, styling
      types/                 # TypeScript API contract definitions
  api/                       # FastAPI Backend Service
    app/
      main.py                # FastAPI routes (/health, /analyze, CORS)
      config.py              # Decision thresholds & configuration
      schemas.py             # Pydantic v2 schemas and validation
      services/
        analyzer.py          # Hybrid predictor (DistilBERT + Masked LR) + stub fallback
        combiner.py          # Orthogonal combiner mapping
    models/                  # Trained checkpoints & metadata (git-ignored binaries)
    tests/
      test_api.py            # Pytest test suite
    requirements.txt         # Pinned backend dependencies
  ml/                        # Offline Training & Evaluation Pipeline
    notebooks/
      perplexity.ipynb               # GPT-2 perplexity feature extraction (Colab & local GPU)
      train_authorship_distilbert.ipynb  # DistilBERT authorship training (full_train vs balanced)
      train_deception_distilbert.ipynb   # DistilBERT 5-fold CV deception (unmasked & masked)
    src/
      data/                  # Cleaning & dataset adapters (Ott, Salminen, RAID)
      train_classical_v2.py  # Classical TF-IDF / stylometric v2 baselines
      train_perplexity_v2.py # Perplexity-augmented classical v2 + bootstrap CIs
      eval_deception_masking.py      # 30-term entity masking ablation
      save_deception_masked_models.py# Export production masked LR / SVC deception artifacts
      evaluate_item_e_comparison.py  # Unified Classical v2 vs DistilBERT comparison
    reports/
      RESULTS.md             # Consolidated experimental results & limitations
      *.json / *.png / *.md  # Saved metrics, audits, and evaluation figures
  data/
    raw/                     # Raw datasets (git-ignored)
    processed/               # Unified splits & evaluation-only hotel controls (git-ignored)
```

---

## 3. Quickstart: Running Both Servers on Windows

### Prerequisites
- Python 3.10+ (e.g., `C:\Program Files\Python313\python.exe`)
- Node.js 20+ & npm
- Optional for GPU training: CUDA-capable GPU + isolated `.venv-gpu` environment (kept separate from the FastAPI Python environment)

---

### Step A: Start the FastAPI Backend

Open a PowerShell terminal at the repository root:

```powershell
cd C:\fake-review-detector
$env:PYTHONPATH = "C:\fake-review-detector"
# Optional hardening env vars (defaults shown):
$env:ALLOWED_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"
$env:MODEL_DIR = "C:\fake-review-detector\api\models"
$env:MAX_TEXT_CHARS = "3000"
$env:RATE_LIMIT = "20/minute"
python -m uvicorn api.app.main:app --reload --port 8000 --host 127.0.0.1
```

Verify backend health & readiness:
```powershell
curl http://127.0.0.1:8000/health
# {"status":"ok","mode":"hybrid"}
curl http://127.0.0.1:8000/ready
# {"ready":true,"mode":"hybrid"} (returns 503 while loading)
curl http://127.0.0.1:8000/version
# {"git_commit":"...","models":{...}}
```

---

### Step B: Start the Next.js 15 Web Frontend

Open a second PowerShell terminal (see `web/.env.example`):

```powershell
cd C:\fake-review-detector\web
npm install
# Optional: override API target in production (defaults to /api rewrite to 127.0.0.1:8000)
# $env:NEXT_PUBLIC_API_URL = "http://127.0.0.1:8000"
npm run dev
```

Open **[http://localhost:3000](http://localhost:3000)** in your browser.  
To verify TypeScript & production build:
```powershell
cd C:\fake-review-detector\web
npx tsc --noEmit
npm run build
```

---

### Step C: Run Automated API Tests

```powershell
cd C:\fake-review-detector
$env:PYTHONPATH = "C:\fake-review-detector"
python -m pytest api/tests/ -v
```

---

### Step D: Docker Container (Backend API)

Build and run the containerized FastAPI backend (`api/Dockerfile`, non-root `appuser`, CPU-only PyTorch):

```powershell
$GIT_SHA = (git rev-parse --short HEAD)
docker build -f api/Dockerfile --build-arg GIT_COMMIT=$GIT_SHA -t fake-review-api:latest .
docker run -d --name fake-review-smoke -p 8080:8080 -e PORT=8080 fake-review-api:latest
curl http://127.0.0.1:8080/ready
curl http://127.0.0.1:8080/version
docker rm -f fake-review-smoke
```

---

## 4. Offline ML Training & Evaluation Commands

All scripts enforce `clean_text()` (`ml/src/data/cleaning.py`) prior to vectorization/tokenization and keep `synthetic_hotel_ai.csv`, `ai_polished_ott.csv`, and `synthetic_hotel_plain.csv` strictly evaluation-only.

```powershell
# 1. Classical v2 baselines (TF-IDF, stylometric, combined, cross-dataset, Ott positive control)
python -m ml.src.train_classical_v2

# 2. GPT-2 Perplexity feature extraction (local GTX 1650 .venv-gpu or Google Colab)
.venv-gpu\Scripts\jupyter nbconvert --to notebook --execute ml/notebooks/perplexity.ipynb --output perplexity.ipynb

# 3. Perplexity-augmented Classical v2 + 1,000-resample 95% bootstrap CIs
python -m ml.src.train_perplexity_v2

# 4. Deception 30-term entity-masking ablation & production masked LR export
python -m ml.src.eval_deception_masking
python -m ml.src.save_deception_masked_models

# 5. DistilBERT Authorship & Deception training (GTX 1650 .venv-gpu or Google Colab)
.venv-gpu\Scripts\jupyter nbconvert --to notebook --execute ml/notebooks/train_authorship_distilbert.ipynb --output train_authorship_distilbert.ipynb
.venv-gpu\Scripts\jupyter nbconvert --to notebook --execute ml/notebooks/train_deception_distilbert.ipynb --output train_deception_distilbert.ipynb

# 6. Unified Classical v2 vs DistilBERT comparison (including ai_polished_ott.csv stress test)
python -m ml.src.evaluate_item_e_comparison
```

See [ml/reports/RESULTS.md](ml/reports/RESULTS.md) for the complete consolidated tables, feature analyses, error examples, and limitations observed.

---

## 5. API Contract Reference

### `GET /health`
Returns system status and active inference mode (`"hybrid"`, `"classical"`, `"transformer"`, or `"stub"`).

### `GET /ready`
Returns HTTP `200` `{"ready": true, "mode": "<hybrid|stub>"}` only after startup model initialization completes, or HTTP `503` `{"ready": false, "mode": "loading"}` while loading.

### `GET /version`
Returns `{"git_commit": "<short-sha>", "models": {"<relative-path>": "<sha256-hex>"}}` for all model artifacts in `MODEL_DIR`.

### `POST /analyze`
**Request Body:**
```json
{
  "text": "Review text between 20 and 3000 characters."
}
```

**Response Payload (Hybrid Mode):**
```json
{
  "authorship": {
    "ai_probability": 0.0,
    "label": "human"
  },
  "deception": {
    "deceptive_probability": 0.232,
    "label": "genuine"
  },
  "verdict": "genuine_human",
  "verdict_text": "No AI or deception signal found",
  "explanations": {
    "authorship": [
      {"token": "We stayed at this downtown Chicago hotel...", "weight": 0.0}
    ],
    "deception": [
      {"token": "entity hotel", "weight": 0.1286},
      {"token": "floor", "weight": -0.0986}
    ]
  },
  "model_info": {
    "mode": "hybrid"
  },
  "warnings": [
    "Authorship model validated on Amazon-style and movie reviews only; AI text in other domains is often missed (0 of 200 in our hotel test)",
    "Deception model trained on Chicago hotel reviews only; treat as indicative"
  ]
}
```
When `authorship.ai_probability >= 0.5`, a third warning is appended: `"Deception score not validated for AI-written text"`.

---

## 6. Environment Variables & Verification Notes

### Environment Variables
- `ALLOWED_ORIGINS`: Comma-separated CORS origins (default: `http://localhost:3000,http://127.0.0.1:3000`)
- `MODEL_DIR`: Path to model artifacts (default: `api/models`)
- `MAX_TEXT_CHARS`: Maximum review character length (default: `3000`)
- `RATE_LIMIT`: Per-IP sliding-window limit on `POST /analyze` (default: `20/minute`)
- `INFERENCE_TIMEOUT_SECONDS`: Backend inference timeout in seconds (default: `60.0`)
- `NEXT_PUBLIC_API_URL`: Frontend API base URL override (default: `/api` rewrite to `http://127.0.0.1:8000`; see `web/.env.example`)

### Verified Container & Quantization Gate Results
- **Docker Container (`api/Dockerfile`, `fake-review-api:latest`)**: Built and smoke-tested (`5.21GB` disk usage / `1.94GB` content size); verified non-root `appuser`, `GET /health`, `GET /ready`, `GET /version`, and `POST /analyze` returning `hybrid` mode with `cleaned_text` and non-overlapping `start`/`end` offsets.
- **ONNX INT8 Export & Evaluation Gate (`ml/src/benchmark_authorship_onnx_int8.py`, `ml/reports/onnx_int8_benchmark_v2.json`)**: Exported FP32 (`255.54 MB`) and quantized INT8 (`64.25 MB`). **Kept PyTorch** (`decision: "keep_pytorch"`): although INT8 reduced single-review CPU latency (`0.9583s -> 0.0926s`), RAID Test Macro F1 dropped by **`-0.0136`** (`0.8833 -> 0.8697`), exceeding the `<= 0.005` adoption gate threshold (`max |P_onnx - P_torch| = 0.9479`).
