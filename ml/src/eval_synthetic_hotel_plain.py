import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / ".hf_cache"))

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    GPT2LMHeadModel,
    GPT2TokenizerFast,
)

from ml.src.data.cleaning import clean_text

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "synthetic_hotel_plain.csv"
DISTILBERT_DIR = ROOT / "api" / "models" / "authorship_distilbert_v2"
PPL_SVC_PATH = ROOT / "api" / "models" / "authorship_best_ppl_v2.joblib"
OUT_PATH = ROOT / "ml" / "reports" / "synthetic_hotel_plain_eval_v2.json"


def compute_gpt2_perplexity(texts: list[str], device: torch.device, batch_size: int = 32) -> pd.DataFrame:
    """Exact GPT-2 small perplexity logic from ml/notebooks/perplexity.ipynb."""
    local_gpt2 = ROOT / ".hf_cache" / "gpt2"
    gpt2_id = str(local_gpt2) if local_gpt2.is_dir() else "gpt2"
    tok = GPT2TokenizerFast.from_pretrained(gpt2_id)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    model = GPT2LMHeadModel.from_pretrained(gpt2_id).to(device)
    model.eval()

    mean_lps, ppls, std_lps = [], [], []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = attention_mask[:, 1:].contiguous().float()

            log_probs = torch.log_softmax(shift_logits, dim=-1)
            token_lps = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)

            for row_idx in range(token_lps.size(0)):
                valid = token_lps[row_idx][shift_mask[row_idx] > 0]
                if valid.numel() == 0:
                    m_lp, s_lp = 0.0, 0.0
                else:
                    m_lp = float(valid.mean().item())
                    s_lp = float(valid.std(unbiased=False).item())
                mean_lps.append(m_lp)
                ppls.append(float(np.exp(-m_lp)))
                std_lps.append(s_lp)

    return pd.DataFrame({"mean_log_prob": mean_lps, "perplexity": ppls, "std_log_prob": std_lps})


def score_distilbert(texts: list[str], device: torch.device, batch_size: int = 32) -> np.ndarray:
    tok = DistilBertTokenizerFast.from_pretrained(str(DISTILBERT_DIR))
    model = DistilBertForSequenceClassification.from_pretrained(str(DISTILBERT_DIR)).to(device)
    model.eval()
    probs_all = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i : i + batch_size], truncation=True, max_length=256, padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            probs_all.append(probs)
    return np.concatenate(probs_all)


def summarize_probs(probs: np.ndarray) -> dict:
    preds = (probs >= 0.5).astype(int)
    pred_count = int(preds.sum())
    n = int(len(probs))
    return {
        "n": n,
        "predicted_ai_count": pred_count,
        "predicted_ai_pct": float(100.0 * pred_count / n),
        "mean_prob_ai": float(np.mean(probs)),
        "median_prob_ai": float(np.median(probs)),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(DATA_PATH)
    df["text_clean"] = df["text"].fillna("").astype(str).map(clean_text)

    ppl_df = compute_gpt2_perplexity(df["text_clean"].tolist(), device=device)
    eval_df = pd.concat([df[["text_clean"]], ppl_df], axis=1)

    distilbert_probs = score_distilbert(df["text_clean"].tolist(), device=device)
    ppl_svc = joblib.load(PPL_SVC_PATH)
    ppl_svc_probs = ppl_svc.predict_proba(eval_df)[:, 1]

    report = {
        "timestamp": datetime.now().isoformat(),
        "dataset": "data/processed/synthetic_hotel_plain.csv",
        "n": int(len(df)),
        "prompt_style": "Write a hotel review",
        "perplexity_summary": {
            "mean_log_prob_mean": float(ppl_df["mean_log_prob"].mean()),
            "perplexity_mean": float(ppl_df["perplexity"].mean()),
            "perplexity_median": float(ppl_df["perplexity"].median()),
            "std_log_prob_mean": float(ppl_df["std_log_prob"].mean()),
        },
        "distilbert_full_train": summarize_probs(distilbert_probs),
        "tfidf_plus_ppl_svc": summarize_probs(ppl_svc_probs),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

