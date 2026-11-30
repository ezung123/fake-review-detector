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
python -m uvicorn api.app.main:app --reload --port 8000 --host 127.0.0.1
```

Verify backend health:
```powershell
curl http://127.0.0.1:8000/health
# Response when hybrid models are present: {"status":"ok","mode":"hybrid"}
# Automatic fallback if models are absent:  {"status":"ok","mode":"stub"}
```

---

### Step B: Start the Next.js 15 Web Frontend

Open a second PowerShell terminal:

```powershell
cd C:\fake-review-detector\web
npm install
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
