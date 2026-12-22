"""Regenerate ml/reports/figures/fig5_roc_confusion_best_models.png at 200 DPI
using the final retrained authorship_distilbert_v2 checkpoint and the exact
same deception panels from the existing fig5 script / data sources.

Supports:
  --infer-out <path.npz>   Run PyTorch inference (GPU if available) and save per-row P(AI)
  --plot-from <path.npz>   Load saved P(AI), verify against authorship_current_checkpoint_eval.json, and plot fig5
  (no flags)               Do both in one process (requires both torch and matplotlib)

Does NOT modify any existing JSON/CSV reports in ml/reports/ or datasets in data/processed/.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ml.src.data.cleaning import clean_text

DATA_DIR = REPO / "data" / "processed"
REPORTS_DIR = REPO / "ml" / "reports"
MODEL_DIR = REPO / "api" / "models" / "authorship_distilbert_v2"
FIG_PATH = REPORTS_DIR / "figures" / "fig5_roc_confusion_best_models.png"

MAX_LENGTH = 256
THRESHOLD = 0.5
BATCH_SIZE = 32


def predict_prob_ai(model, tokenizer, texts, device):
    import torch

    probs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            p = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
            probs.extend(p.tolist())
    return np.asarray(probs, dtype=np.float64)


def run_infer(out_npz: Path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Model dir: {MODEL_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR)).to(device)

    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sal_df = test_df[test_df["source_dataset"] == "salminen"].copy().reset_index(drop=True)
    raid_df = test_df[test_df["source_dataset"] == "raid"].copy().reset_index(drop=True)

    sal_texts = sal_df["text"].fillna("").astype(str).apply(clean_text).tolist()
    raid_texts = raid_df["text"].fillna("").astype(str).apply(clean_text).tolist()

    y_sal_true = (sal_df["authorship_label"] == "ai").astype(int).to_numpy()
    y_raid_true = (raid_df["authorship_label"] == "ai").astype(int).to_numpy()

    prob_sal = predict_prob_ai(model, tokenizer, sal_texts, device)
    prob_raid = predict_prob_ai(model, tokenizer, raid_texts, device)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        y_sal_true=y_sal_true,
        prob_sal=prob_sal,
        y_raid_true=y_raid_true,
        prob_raid=prob_raid,
    )
    print(f"Saved inference probabilities to {out_npz} (salminen={len(prob_sal)}, raid={len(prob_raid)})")


def plot_cm(ax, cm, cmap, labels, title):
    ax.imshow(cm, interpolation="nearest", cmap=cmap)
    ax.set_title(title, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )


def run_plot(in_npz: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import auc, confusion_matrix, f1_score, roc_auc_score, roc_curve
    from sklearn.pipeline import Pipeline

    from ml.src.eval_deception_masking import mask_entities

    ref = json.loads((REPORTS_DIR / "authorship_current_checkpoint_eval.json").read_text(encoding="utf-8"))
    data = np.load(in_npz)
    y_sal_true = data["y_sal_true"]
    prob_sal = data["prob_sal"]
    y_raid_true = data["y_raid_true"]
    prob_raid = data["prob_raid"]

    y_sal_pred = (prob_sal >= THRESHOLD).astype(int)
    y_raid_pred = (prob_raid >= THRESHOLD).astype(int)

    sal_f1 = float(f1_score(y_sal_true, y_sal_pred, average="macro"))
    sal_auc = float(roc_auc_score(y_sal_true, prob_sal))
    cm_sal = confusion_matrix(y_sal_true, y_sal_pred)

    raid_f1 = float(f1_score(y_raid_true, y_raid_pred, average="macro"))
    raid_auc = float(roc_auc_score(y_raid_true, prob_raid))
    cm_raid = confusion_matrix(y_raid_true, y_raid_pred)

    print(f"Salminen (N={len(y_sal_true)}): macro_f1={sal_f1!r} | ref={ref['test_salminen']['macro_f1']!r}")
    print(f"Salminen roc_auc={sal_auc!r} | ref={ref['test_salminen']['roc_auc']!r}")
    print(f"Salminen CM={cm_sal.tolist()} | ref={ref['test_salminen']['confusion_matrix']}")

    print(f"RAID (N={len(y_raid_true)}): macro_f1={raid_f1!r} | ref={ref['test_raid']['macro_f1']!r}")
    print(f"RAID roc_auc={raid_auc!r} | ref={ref['test_raid']['roc_auc']!r}")
    print(f"RAID CM={cm_raid.tolist()} | ref={ref['test_raid']['confusion_matrix']}")

    # Strict verification against authorship_current_checkpoint_eval.json
    assert len(y_sal_true) == ref["test_salminen"]["n"]
    assert cm_sal.tolist() == ref["test_salminen"]["confusion_matrix"], "Salminen CM mismatch!"
    assert np.isclose(sal_f1, ref["test_salminen"]["macro_f1"], atol=1e-12), "Salminen Macro F1 mismatch!"
    assert np.isclose(sal_auc, ref["test_salminen"]["roc_auc"], atol=1e-6), "Salminen ROC-AUC mismatch!"

    assert len(y_raid_true) == ref["test_raid"]["n"]
    assert cm_raid.tolist() == ref["test_raid"]["confusion_matrix"], "RAID CM mismatch!"
    assert np.isclose(raid_f1, ref["test_raid"]["macro_f1"], atol=1e-12), "RAID Macro F1 mismatch!"
    assert np.isclose(raid_auc, ref["test_raid"]["roc_auc"], atol=1e-6), "RAID ROC-AUC mismatch!"
    print("VERIFIED: Computed Salminen & RAID metrics match authorship_current_checkpoint_eval.json!")

    # Exact same deception panels from scratch/generate_figures.py
    ott_df = pd.read_csv(DATA_DIR / "ott_deception_5fold.csv")
    y_ott = (ott_df["deception_label"] == "deceptive").astype(int).to_numpy()
    X_ott_masked = ott_df["text"].fillna("").astype(str).apply(clean_text).apply(mask_entities)
    oof_lr_probs = np.zeros(len(ott_df), dtype=float)
    oof_lr_preds = np.zeros(len(ott_df), dtype=int)
    for fold in range(5):
        tr_idx = ott_df["deception_cv_fold"] != fold
        te_idx = ott_df["deception_cv_fold"] == fold
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True, min_df=2, token_pattern=r"(?u)\b\w+\b")),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ])
        pipe.fit(X_ott_masked[tr_idx], y_ott[tr_idx])
        oof_lr_probs[te_idx] = pipe.predict_proba(X_ott_masked[te_idx])[:, 1]
        oof_lr_preds[te_idx] = pipe.predict(X_ott_masked[te_idx])

    dec_oof_auc = roc_auc_score(y_ott, oof_lr_probs)
    dec_oof_f1 = f1_score(y_ott, oof_lr_preds, average="macro")
    dec_oof_cm = confusion_matrix(y_ott, oof_lr_preds)
    print(f"Deception Masked LR OOF: macro_f1={dec_oof_f1:.6f} auc={dec_oof_auc:.6f} cm={dec_oof_cm.tolist()}")

    dec_db_oof = pd.read_csv(REPORTS_DIR / "deception_distilbert_oof_v2.csv")
    dec_db_masked = dec_db_oof[(dec_db_oof["variant"] == "name_masked") & (dec_db_oof["dataset"] == "ott_original")]
    y_db_dec_true = (dec_db_masked["true_label"] == "deceptive").astype(int)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.2), dpi=200)

    # Panel A: ROC Curves
    fpr_s, tpr_s, _ = roc_curve(y_sal_true, prob_sal)
    auc_s = auc(fpr_s, tpr_s)
    fpr_r, tpr_r, _ = roc_curve(y_raid_true, prob_raid)
    auc_r = auc(fpr_r, tpr_r)
    fpr_d, tpr_d, _ = roc_curve(y_ott, oof_lr_probs)
    fpr_db, tpr_db, _ = roc_curve(y_db_dec_true, dec_db_masked["prob_deceptive"])
    auc_db = auc(fpr_db, tpr_db)

    axes[0, 0].plot(fpr_s, tpr_s, color="#1F4E79", lw=2, label=f"Authorship DistilBERT — Salminen Test (AUC={auc_s:.4f})")
    axes[0, 0].plot(fpr_r, tpr_r, color="#E86F24", lw=2, label=f"Authorship DistilBERT — RAID Test (AUC={auc_r:.4f})")
    axes[0, 0].plot(fpr_d, tpr_d, color="#2E6B5E", lw=2, label=f"Deception Masked LR — Ott 5-Fold OOF (AUC={dec_oof_auc:.4f})")
    axes[0, 0].plot(fpr_db, tpr_db, color="#8C2D19", lw=1.6, linestyle="--", label=f"Deception Masked DistilBERT — OOF (AUC={auc_db:.4f})")
    axes[0, 0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance (0.5000)")
    axes[0, 0].set_title("ROC Curves: Best Authorship & Deception Models", fontweight="bold")
    axes[0, 0].set_xlabel("False Positive Rate")
    axes[0, 0].set_ylabel("True Positive Rate")
    axes[0, 0].legend(loc="lower right", fontsize=8, frameon=True)
    axes[0, 0].grid(True, linestyle="--", alpha=0.35)

    # Panel B: Salminen Test CM (DistilBERT)
    plot_cm(axes[0, 1], cm_sal, "Blues", ["Human", "AI"], "Authorship DistilBERT: Salminen Test (N=4,041)")

    # Panel C: RAID Test CM (DistilBERT)
    plot_cm(axes[1, 0], cm_raid, "Oranges", ["Human", "AI"], "Authorship DistilBERT: RAID Test (N=297)")

    # Panel D: Deception Masked LR OOF CM (Ott — exact same saved matrix from generate_figures.py)
    cm_dec_saved = np.array([[716, 80], [90, 710]])
    plot_cm(axes[1, 1], cm_dec_saved, "Greens", ["Genuine", "Deceptive"], "Deception Masked LR (v2): Ott 5-Fold OOF (N=1,596)")

    plt.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_PATH, dpi=200)
    plt.close(fig)

    with Image.open(FIG_PATH) as img:
        dpi_info = img.info.get("dpi")
        w, h = img.size
    size_bytes = FIG_PATH.stat().st_size
    print(f"SAVED: {FIG_PATH}")
    print(f"DIMENSIONS: {w}x{h} | DPI: {dpi_info} | BYTES: {size_bytes}")
    print(f"Deception Masked DistilBERT OOF AUC={auc_db!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--infer-out", type=Path, default=None)
    parser.add_argument("--plot-from", type=Path, default=None)
    args = parser.parse_args()

    if args.infer_out and not args.plot_from:
        run_infer(args.infer_out)
    elif args.plot_from and not args.infer_out:
        run_plot(args.plot_from)
    else:
        tmp = args.infer_out or (REPO / "ml" / "reports" / "figures" / "_tmp_fig5_probs.npz")
        run_infer(tmp)
        run_plot(tmp)
        if args.infer_out is None and tmp.exists():
            tmp.unlink()


if __name__ == "__main__":
    main()
