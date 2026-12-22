"""Evaluate the currently extracted api/models/authorship_distilbert_v2/ checkpoint.

Writes a NEW report to ml/reports/authorship_current_checkpoint_eval.json without
modifying any existing report or dataset file.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.src.data.cleaning import clean_text

MODEL_DIR = REPO_ROOT / "api" / "models" / "authorship_distilbert_v2"
DATA_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "ml" / "reports"
SAVED_REF_PATH = REPORTS_DIR / "authorship_distilbert_v2.json"
OUT_PATH = REPORTS_DIR / "authorship_current_checkpoint_eval.json"

MAX_LENGTH = 256
THRESHOLD = 0.5
BATCH_SIZE = 32


def predict_probs(model, tokenizer, texts: list[str], device: torch.device, batch_size: int = BATCH_SIZE) -> np.ndarray:
    probs_all: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                truncation=True,
                max_length=MAX_LENGTH,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            probs_all.append(probs)
    return np.concatenate(probs_all) if probs_all else np.array([], dtype=np.float32)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = THRESHOLD) -> dict:
    preds = (probs >= threshold).astype(int)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else None,
        "human_class_0": {
            "precision": float(precision_score(y_true, preds, pos_label=0, zero_division=0)),
            "recall": float(recall_score(y_true, preds, pos_label=0, zero_division=0)),
            "f1": float(f1_score(y_true, preds, pos_label=0, zero_division=0)),
        },
        "ai_class_1": {
            "precision": float(precision_score(y_true, preds, pos_label=1, zero_division=0)),
            "recall": float(recall_score(y_true, preds, pos_label=1, zero_division=0)),
            "f1": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        },
        "confusion_matrix": confusion_matrix(y_true, preds, labels=[0, 1]).tolist(),
    }


def summarize_ai_rates(probs: np.ndarray, threshold: float = THRESHOLD) -> dict:
    preds = (probs >= threshold).astype(int)
    return {
        "n": int(len(probs)),
        "predicted_ai_count": int(preds.sum()),
        "predicted_ai_pct": float(preds.mean() * 100.0),
        "mean_prob_ai": float(np.mean(probs)),
        "median_prob_ai": float(np.median(probs)),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint from: {MODEL_DIR}")
    print(f"Device: {device} | max_length={MAX_LENGTH} | threshold={THRESHOLD} | batch_size={BATCH_SIZE}")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    model.to(device)
    model.eval()
    print(f"Model class: {type(model).__name__} | Tokenizer class: {type(tokenizer).__name__} | id2label={model.config.id2label}")

    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_df["text_clean"] = test_df["text"].fillna("").astype(str).apply(clean_text)

    sal_df = test_df[test_df["source_dataset"] == "salminen"].reset_index(drop=True)
    raid_df = test_df[test_df["source_dataset"] == "raid"].reset_index(drop=True)

    y_sal = (sal_df["authorship_label"] == "ai").astype(int).to_numpy()
    y_raid = (raid_df["authorship_label"] == "ai").astype(int).to_numpy()

    print(f"Scoring Salminen test slice (N={len(sal_df)})...")
    sal_probs = predict_probs(model, tokenizer, sal_df["text_clean"].tolist(), device)
    sal_metrics = compute_metrics(y_sal, sal_probs)

    print(f"Scoring RAID test slice (N={len(raid_df)})...")
    raid_probs = predict_probs(model, tokenizer, raid_df["text_clean"].tolist(), device)
    raid_metrics = compute_metrics(y_raid, raid_probs)

    ott_df = pd.read_csv(DATA_DIR / "ott_deception_5fold.csv")
    ott_df["text_clean"] = ott_df["text"].fillna("").astype(str).apply(clean_text)
    print(f"Scoring Ott held-out human reviews (N={len(ott_df)})...")
    ott_probs = predict_probs(model, tokenizer, ott_df["text_clean"].tolist(), device)
    gen_mask = (ott_df["deception_label"] == "genuine").to_numpy()
    dec_mask = (ott_df["deception_label"] == "deceptive").to_numpy()

    ott_report = {
        "overall": summarize_ai_rates(ott_probs),
        "truthful_genuine": summarize_ai_rates(ott_probs[gen_mask]),
        "deceptive": summarize_ai_rates(ott_probs[dec_mask]),
    }

    hotel_controls = {}
    for key, fname in [
        ("synthetic_hotel_ai", "synthetic_hotel_ai.csv"),
        ("synthetic_hotel_plain", "synthetic_hotel_plain.csv"),
        ("ai_polished_ott", "ai_polished_ott.csv"),
    ]:
        fpath = DATA_DIR / fname
        if not fpath.is_file():
            hotel_controls[key] = {"status": "missing_on_disk", "path": str(fpath)}
        else:
            hdf = pd.read_csv(fpath)
            hdf["text_clean"] = hdf["text"].fillna("").astype(str).apply(clean_text)
            h_probs = predict_probs(model, tokenizer, hdf["text_clean"].tolist(), device)
            hotel_controls[key] = {"status": "evaluated", "path": str(fpath), "overall": summarize_ai_rates(h_probs)}

    result = {
        "timestamp": datetime.now().isoformat(),
        "model_dir": str(MODEL_DIR),
        "device": str(device),
        "max_length": MAX_LENGTH,
        "threshold": THRESHOLD,
        "batch_size": BATCH_SIZE,
        "cleaning_applied": True,
        "model_config_id2label": model.config.id2label,
        "test_salminen": sal_metrics,
        "test_raid": raid_metrics,
        "ott_deception_5fold": ott_report,
        "hotel_controls": hotel_controls,
    }

    OUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved new evaluation report: {OUT_PATH}")

    print("\n=== CURRENT CHECKPOINT EXACT RESULTS ===")
    print("Salminen Test (N=4041):", json.dumps(sal_metrics))
    print("RAID Test (N=297):", json.dumps(raid_metrics))
    print("Ott Held-Out Human (N=1596):", json.dumps(ott_report))
    print("Hotel Controls:", json.dumps(hotel_controls))

    if SAVED_REF_PATH.is_file():
        ref = json.loads(SAVED_REF_PATH.read_text(encoding="utf-8"))
        print("\n=== SIDE-BY-SIDE COMPARISON vs ml/reports/authorship_distilbert_v2.json ===")
        rows = [
            ("Salminen Macro F1", ref["test_salminen"]["macro_f1"], sal_metrics["macro_f1"]),
            ("Salminen Accuracy", ref["test_salminen"]["accuracy"], sal_metrics["accuracy"]),
            ("Salminen ROC-AUC", ref["test_salminen"]["roc_auc"], sal_metrics["roc_auc"]),
            ("Salminen Human Prec", ref["test_salminen"]["human_class_0"]["precision"], sal_metrics["human_class_0"]["precision"]),
            ("Salminen Human Rec", ref["test_salminen"]["human_class_0"]["recall"], sal_metrics["human_class_0"]["recall"]),
            ("Salminen AI Prec", ref["test_salminen"]["ai_class_1"]["precision"], sal_metrics["ai_class_1"]["precision"]),
            ("Salminen AI Rec", ref["test_salminen"]["ai_class_1"]["recall"], sal_metrics["ai_class_1"]["recall"]),
            ("RAID Macro F1", ref["test_raid"]["macro_f1"], raid_metrics["macro_f1"]),
            ("RAID Accuracy", ref["test_raid"]["accuracy"], raid_metrics["accuracy"]),
            ("RAID ROC-AUC", ref["test_raid"]["roc_auc"], raid_metrics["roc_auc"]),
            ("RAID Human Prec", ref["test_raid"]["human_class_0"]["precision"], raid_metrics["human_class_0"]["precision"]),
            ("RAID Human Rec", ref["test_raid"]["human_class_0"]["recall"], raid_metrics["human_class_0"]["recall"]),
            ("RAID Human F1", ref["test_raid"]["human_class_0"]["f1"], raid_metrics["human_class_0"]["f1"]),
            ("RAID AI Prec", ref["test_raid"]["ai_class_1"]["precision"], raid_metrics["ai_class_1"]["precision"]),
            ("RAID AI Rec", ref["test_raid"]["ai_class_1"]["recall"], raid_metrics["ai_class_1"]["recall"]),
            ("RAID AI F1", ref["test_raid"]["ai_class_1"]["f1"], raid_metrics["ai_class_1"]["f1"]),
            ("Ott Overall % AI", ref["ott_deception_5fold"]["overall"]["predicted_ai_pct"], ott_report["overall"]["predicted_ai_pct"]),
            ("Ott Truthful % AI", ref["ott_deception_5fold"]["truthful_genuine"]["predicted_ai_pct"], ott_report["truthful_genuine"]["predicted_ai_pct"]),
            ("Ott Deceptive % AI", ref["ott_deception_5fold"]["deceptive"]["predicted_ai_pct"], ott_report["deceptive"]["predicted_ai_pct"]),
        ]
        print(f"{'Metric':<24} | {'Saved v2 JSON':<22} | {'Current Checkpoint':<22} | {'Diff (cur - ref)':<22}")
        print("-" * 98)
        for name, r_val, c_val in rows:
            print(f"{name:<24} | {r_val:<22} | {c_val:<22} | {c_val - r_val:<+22}")


if __name__ == "__main__":
    main()
