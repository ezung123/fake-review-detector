"""Deception entity-handling ablation on Ott et al. 5-fold CV (N=1,596):

Compares three conditions on the exact same 5 folds:
  1. unmasked      : cleaned text only
  2. entity_masked : matched 30 entity terms replaced with '[ENTITY]'
  3. names_deleted : matched 30 entity terms replaced with '' (whitespace collapsed)

Writes a NEW report to ml/reports/deception_delete_ablation_v2.json without
modifying any existing report or dataset file.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.src.data.cleaning import clean_text
from ml.src.eval_deception_masking import ENTITY_REGEX, ENTITY_TERMS, mask_entities

DATA_PATH = REPO_ROOT / "data" / "processed" / "ott_deception_5fold.csv"
REPORT_PATH = REPO_ROOT / "ml" / "reports" / "deception_delete_ablation_v2.json"
SEED = 42
TOKEN_PATTERN = r"(?u)\b\w+\b"


def delete_entities(text: str) -> str:
    """Delete matched entity terms with empty string and collapse extra whitespace."""
    return re.sub(r"\s+", " ", ENTITY_REGEX.sub("", text)).strip()


def build_lr_pipeline() -> Pipeline:
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000,
                sublinear_tf=True,
                min_df=2,
                token_pattern=TOKEN_PATTERN,
            ),
        ),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
    ])


def eval_condition(texts: pd.Series, labels: np.ndarray, folds: np.ndarray) -> dict:
    fold_macro_f1: list[float] = []
    fold_roc_auc: list[float] = []
    fold_prec: list[float] = []
    fold_rec: list[float] = []
    fold_f1_pos: list[float] = []

    oof_preds = np.zeros(len(texts), dtype=int)
    oof_probs = np.zeros(len(texts), dtype=float)

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        te_idx = np.where(folds == fold)[0]

        pipe = build_lr_pipeline()
        pipe.fit(texts.iloc[tr_idx], labels[tr_idx])

        preds = pipe.predict(texts.iloc[te_idx])
        probs = pipe.predict_proba(texts.iloc[te_idx])[:, 1]

        oof_preds[te_idx] = preds
        oof_probs[te_idx] = probs

        fold_macro_f1.append(float(f1_score(labels[te_idx], preds, average="macro", zero_division=0)))
        fold_roc_auc.append(float(roc_auc_score(labels[te_idx], probs)))
        fold_prec.append(float(precision_score(labels[te_idx], preds, pos_label=1, zero_division=0)))
        fold_rec.append(float(recall_score(labels[te_idx], preds, pos_label=1, zero_division=0)))
        fold_f1_pos.append(float(f1_score(labels[te_idx], preds, pos_label=1, zero_division=0)))

    return {
        "macro_f1_mean": float(np.mean(fold_macro_f1)),
        "macro_f1_std": float(np.std(fold_macro_f1)),
        "roc_auc_mean": float(np.mean(fold_roc_auc)),
        "roc_auc_std": float(np.std(fold_roc_auc)),
        "precision_mean": float(np.mean(fold_prec)),
        "precision_std": float(np.std(fold_prec)),
        "recall_mean": float(np.mean(fold_rec)),
        "recall_std": float(np.std(fold_rec)),
        "f1_deceptive_mean": float(np.mean(fold_f1_pos)),
        "f1_deceptive_std": float(np.std(fold_f1_pos)),
        "pooled_oof_macro_f1": float(f1_score(labels, oof_preds, average="macro", zero_division=0)),
        "pooled_oof_roc_auc": float(roc_auc_score(labels, oof_probs)),
        "pooled_oof_confusion_matrix": confusion_matrix(labels, oof_preds, labels=[0, 1]).tolist(),
        "fold_macro_f1": fold_macro_f1,
        "fold_roc_auc": fold_roc_auc,
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    assert len(df) == 1596, f"Expected 1596 rows, got {len(df)}"
    labels = (df["deception_label"] == "deceptive").astype(int).to_numpy()
    folds = df["deception_cv_fold"].to_numpy()

    cleaned = df["text"].fillna("").astype(str).apply(clean_text)
    masked = cleaned.apply(mask_entities)
    deleted = cleaned.apply(delete_entities)

    print("=" * 80)
    print("DECEPTION ENTITY ABLATION: UNMASKED vs. [ENTITY]-MASKED vs. NAMES DELETED")
    print(f"Dataset: {DATA_PATH} (N={len(df)}) | Entity terms: {len(ENTITY_TERMS)} | Seed: {SEED}")
    print("=" * 80)
    print("Sample[0] cleaned:", cleaned.iloc[0][:160])
    print("Sample[0] masked :", masked.iloc[0][:160])
    print("Sample[0] deleted:", deleted.iloc[0][:160])

    results = {
        "unmasked": eval_condition(cleaned, labels, folds),
        "entity_masked": eval_condition(masked, labels, folds),
        "names_deleted": eval_condition(deleted, labels, folds),
    }

    payload = {
        "timestamp": datetime.now().isoformat(),
        "dataset": str(DATA_PATH),
        "n": int(len(df)),
        "seed": SEED,
        "model": "TfidfVectorizer(ngram_range=(1,2), max_features=5000, sublinear_tf=True, min_df=2, token_pattern=r'(?u)\\b\\w+\\b') + LogisticRegression(C=1.0, max_iter=1000, random_state=42)",
        "entity_terms_count": len(ENTITY_TERMS),
        "entity_terms": ENTITY_TERMS,
        "results": results,
    }
    REPORT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved new report: {REPORT_PATH}")

    print("\n--- EXACT 5-FOLD CV & POOLED OOF SUMMARY ---")
    print(f"{'Condition':<16} | {'Macro F1 Mean ± Std':<42} | {'ROC-AUC Mean ± Std':<42} | {'Pooled OOF Macro F1':<20}")
    print("-" * 128)
    for key in ["unmasked", "entity_masked", "names_deleted"]:
        r = results[key]
        print(
            f"{key:<16} | {r['macro_f1_mean']} ± {r['macro_f1_std']} | "
            f"{r['roc_auc_mean']} ± {r['roc_auc_std']} | {r['pooled_oof_macro_f1']}"
        )
        print(f"  confusion_matrix={r['pooled_oof_confusion_matrix']} | pooled_oof_roc_auc={r['pooled_oof_roc_auc']}")


if __name__ == "__main__":
    main()
