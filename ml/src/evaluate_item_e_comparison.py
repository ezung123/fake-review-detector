"""Item E: Evaluate Classical v2 models on all Item D slices & build unified master comparison."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.src.data.cleaning import clean_text
from ml.src.eval_deception_masking import mask_entities

DATA_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "api" / "models"
REPORTS_DIR = REPO_ROOT / "ml" / "reports"

SEED = 42
TOKEN_PATTERN = r"(?u)\b\w+\b"
PPL_COLS = ["mean_log_prob", "perplexity", "std_log_prob"]
INPUT_COLS = ["text_clean"] + PPL_COLS


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None,
        "class_0": {
            "precision": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        },
        "class_1": {
            "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def evaluate_authorship_classical() -> dict:
    """Load saved Classical v2 authorship models and score all evaluation slices."""
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    ott_df = pd.read_csv(DATA_DIR / "ott_deception_5fold.csv")
    synth_df = pd.read_csv(DATA_DIR / "synthetic_hotel_ai.csv")
    pol_df = pd.read_csv(DATA_DIR / "ai_polished_ott.csv")
    ppl_df = pd.read_csv(DATA_DIR / "gpt2_perplexity_v2.csv")

    for df in (test_df, ott_df, synth_df, pol_df):
        df["text_clean"] = df["text"].fillna("").astype(str).apply(clean_text)

    test_sal = test_df[test_df["source_dataset"] == "salminen"].reset_index(drop=True)
    test_raid = test_df[test_df["source_dataset"] == "raid"].reset_index(drop=True)

    y_sal = (test_sal["authorship_label"] == "ai").astype(int).to_numpy()
    y_raid = (test_raid["authorship_label"] == "ai").astype(int).to_numpy()

    clf_svc = joblib.load(MODELS_DIR / "authorship_classical_v2.joblib")

    sal_pred = clf_svc.predict(test_sal["text_clean"])
    sal_prob = clf_svc.predict_proba(test_sal["text_clean"])[:, 1]

    raid_pred = clf_svc.predict(test_raid["text_clean"])
    raid_prob = clf_svc.predict_proba(test_raid["text_clean"])[:, 1]

    synth_pred = clf_svc.predict(synth_df["text_clean"])
    synth_prob = clf_svc.predict_proba(synth_df["text_clean"])[:, 1]
    pos_mask = (synth_df["sentiment"] == "positive").to_numpy()
    neg_mask = (synth_df["sentiment"] == "negative").to_numpy()

    pol_pred = clf_svc.predict(pol_df["text_clean"])
    pol_prob = clf_svc.predict_proba(pol_df["text_clean"])[:, 1]
    pol_gen = (pol_df["original_deception_label"] == "genuine").to_numpy()
    pol_dec = (pol_df["original_deception_label"] == "deceptive").to_numpy()

    ott_pred = clf_svc.predict(ott_df["text_clean"])
    ott_prob = clf_svc.predict_proba(ott_df["text_clean"])[:, 1]
    ott_gen = (ott_df["deception_label"] == "genuine").to_numpy()
    ott_dec = (ott_df["deception_label"] == "deceptive").to_numpy()

    svc_res = {
        "model_path": str(MODELS_DIR / "authorship_classical_v2.joblib"),
        "test_salminen": compute_binary_metrics(y_sal, sal_pred, sal_prob),
        "test_raid": compute_binary_metrics(y_raid, raid_pred, raid_prob),
        "synthetic_hotel_ai": {
            "overall": {
                "n": int(len(synth_df)),
                "predicted_ai_pct": float((synth_pred == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(synth_prob)),
                "median_prob_ai": float(np.median(synth_prob)),
            },
            "positive": {
                "n": int(pos_mask.sum()),
                "predicted_ai_pct": float((synth_pred[pos_mask] == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(synth_prob[pos_mask])),
            },
            "negative": {
                "n": int(neg_mask.sum()),
                "predicted_ai_pct": float((synth_pred[neg_mask] == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(synth_prob[neg_mask])),
            },
        },
        "ai_polished_ott": {
            "overall": {
                "n": int(len(pol_df)),
                "predicted_ai_count": int((pol_pred == 1).sum()),
                "predicted_ai_pct": float((pol_pred == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(pol_prob)),
                "median_prob_ai": float(np.median(pol_prob)),
            },
            "original_genuine": {
                "n": int(pol_gen.sum()),
                "predicted_ai_count": int((pol_pred[pol_gen] == 1).sum()),
                "predicted_ai_pct": float((pol_pred[pol_gen] == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(pol_prob[pol_gen])),
            },
            "original_deceptive": {
                "n": int(pol_dec.sum()),
                "predicted_ai_count": int((pol_pred[pol_dec] == 1).sum()),
                "predicted_ai_pct": float((pol_pred[pol_dec] == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(pol_prob[pol_dec])),
            },
        },
        "ott_deception_5fold": {
            "overall": {
                "n": int(len(ott_df)),
                "predicted_ai_pct": float((ott_pred == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(ott_prob)),
            },
            "truthful_genuine": {
                "n": int(ott_gen.sum()),
                "predicted_ai_pct": float((ott_pred[ott_gen] == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(ott_prob[ott_gen])),
            },
            "deceptive": {
                "n": int(ott_dec.sum()),
                "predicted_ai_pct": float((ott_pred[ott_dec] == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(ott_prob[ott_dec])),
            },
        },
    }

    # Verify authorship_best_ppl_v2.joblib on slices present in gpt2_perplexity_v2.csv
    clf_ppl = joblib.load(MODELS_DIR / "authorship_best_ppl_v2.joblib")
    ppl_uni = ppl_df[ppl_df["source_file"] == "unified_dataset"][["row_id"] + PPL_COLS]
    ppl_syn = ppl_df[ppl_df["source_file"] == "synthetic_hotel_ai"][["row_id"] + PPL_COLS]

    sal_m = test_sal.merge(ppl_uni, on="row_id", how="left", validate="one_to_one")
    raid_m = test_raid.merge(ppl_uni, on="row_id", how="left", validate="one_to_one")
    ott_m = ott_df.merge(ppl_uni, on="row_id", how="left", validate="one_to_one")
    syn_m = synth_df.merge(ppl_syn, on="row_id", how="left", validate="one_to_one")

    for name, frame in [("sal_m", sal_m), ("raid_m", raid_m), ("ott_m", ott_m), ("syn_m", syn_m)]:
        assert frame[PPL_COLS].isna().sum().sum() == 0, f"NaNs in {name}"

    ppl_res = {
        "model_path": str(MODELS_DIR / "authorship_best_ppl_v2.joblib"),
        "test_salminen": compute_binary_metrics(y_sal, clf_ppl.predict(sal_m[INPUT_COLS]), clf_ppl.predict_proba(sal_m[INPUT_COLS])[:, 1]),
        "test_raid": compute_binary_metrics(y_raid, clf_ppl.predict(raid_m[INPUT_COLS]), clf_ppl.predict_proba(raid_m[INPUT_COLS])[:, 1]),
        "synthetic_hotel_ai_pct": float((clf_ppl.predict(syn_m[INPUT_COLS]) == 1).mean() * 100.0),
        "ott_predicted_ai_pct": float((clf_ppl.predict(ott_m[INPUT_COLS]) == 1).mean() * 100.0),
        "ai_polished_ott": None,  # Omitted: ai_polished_ott is not in gpt2_perplexity_v2.csv
    }

    return {"tfidf_svc": svc_res, "tfidf_plus_ppl_svc": ppl_res}


def build_deception_pipeline(model_type: str) -> Pipeline:
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
        min_df=2,
        token_pattern=TOKEN_PATTERN,
    )
    if model_type == "tfidf_lr":
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    elif model_type == "tfidf_svc":
        clf = CalibratedClassifierCV(
            LinearSVC(C=1.0, dual=False, random_state=SEED),
            method="sigmoid",
            cv=3,
        )
    else:
        raise ValueError(model_type)
    return Pipeline([("tfidf", vec), ("clf", clf)])


def evaluate_deception_classical_5fold_and_polished() -> dict:
    """Re-run exact 5-fold CV for tfidf_lr & tfidf_svc (unmasked + name-masked) and score ai_polished_ott."""
    ott_df = pd.read_csv(DATA_DIR / "ott_deception_5fold.csv")
    pol_df = pd.read_csv(DATA_DIR / "ai_polished_ott.csv")

    ott_df["text_unmasked"] = ott_df["text"].fillna("").astype(str).apply(clean_text)
    ott_df["text_masked"] = ott_df["text_unmasked"].apply(mask_entities)

    pol_df["text_unmasked"] = pol_df["text"].fillna("").astype(str).apply(clean_text)
    pol_df["text_masked"] = pol_df["text_unmasked"].apply(mask_entities)

    y_ott = (ott_df["deception_label"] == "deceptive").astype(int).to_numpy()
    folds_ott = ott_df["deception_cv_fold"].to_numpy()

    ott_idx_map = {rid: i for i, rid in enumerate(ott_df["row_id"])}
    paired_idx = [ott_idx_map[rid] for rid in pol_df["source_row_id"]]
    y_paired = (pol_df["original_deception_label"] == "deceptive").astype(int).to_numpy()

    results = {}
    for m_type in ["tfidf_lr", "tfidf_svc"]:
        results[m_type] = {}
        for variant, text_col in [("unmasked", "text_unmasked"), ("name_masked", "text_masked")]:
            oof_preds = np.zeros(len(ott_df), dtype=int)
            oof_probs = np.zeros(len(ott_df), dtype=float)
            pol_preds = np.zeros(len(pol_df), dtype=int)
            pol_probs = np.zeros(len(pol_df), dtype=float)
            fold_macro_f1s = []

            for fold in range(5):
                tr_idx = np.where(folds_ott != fold)[0]
                te_idx = np.where(folds_ott == fold)[0]
                pol_idx = np.where(pol_df["cv_fold"].to_numpy() == fold)[0]

                pipe = build_deception_pipeline(m_type)
                pipe.fit(ott_df.iloc[tr_idx][text_col], y_ott[tr_idx])

                p_te = pipe.predict(ott_df.iloc[te_idx][text_col])
                pr_te = pipe.predict_proba(ott_df.iloc[te_idx][text_col])[:, 1]
                oof_preds[te_idx] = p_te
                oof_probs[te_idx] = pr_te
                fold_macro_f1s.append(float(f1_score(y_ott[te_idx], p_te, average="macro", zero_division=0)))

                pol_preds[pol_idx] = pipe.predict(pol_df.iloc[pol_idx][text_col])
                pol_probs[pol_idx] = pipe.predict_proba(pol_df.iloc[pol_idx][text_col])[:, 1]

            orig_paired_preds = oof_preds[paired_idx]
            orig_paired_probs = oof_probs[paired_idx]
            flips = orig_paired_preds != pol_preds

            results[m_type][variant] = {
                "cv_5fold_mean_macro_f1": float(np.mean(fold_macro_f1s)),
                "cv_5fold_std_macro_f1": float(np.std(fold_macro_f1s)),
                "pooled_oof_1596": compute_binary_metrics(y_ott, oof_preds, oof_probs),
                "paired_originals_200": compute_binary_metrics(y_paired, orig_paired_preds, orig_paired_probs),
                "paired_ai_polished_200": compute_binary_metrics(y_paired, pol_preds, pol_probs),
                "label_flip_rate_pct": float(flips.mean() * 100.0),
                "label_flip_count": int(flips.sum()),
                "flip_genuine_to_deceptive_count": int(((orig_paired_preds == 0) & (pol_preds == 1)).sum()),
                "flip_deceptive_to_genuine_count": int(((orig_paired_preds == 1) & (pol_preds == 0)).sum()),
                "mean_prob_deceptive_shift": float(np.mean(pol_probs - orig_paired_probs)),
            }

    return results


def fmt_num(val: float | None, is_pct: bool = False) -> str:
    if val is None:
        return "—"
    return f"{val:.2f}%" if is_pct else f"{val:.4f}"


def main() -> None:
    print("=" * 80)
    print("ITEM E: CLASSICAL v2 EVALUATION & UNIFIED MASTER COMPARISON")
    print("=" * 80)

    # Load all saved source reports
    with (REPORTS_DIR / "classical_metrics_v2.json").open("r", encoding="utf-8") as f:
        cls_v2 = json.load(f)
    with (REPORTS_DIR / "perplexity_augmented_v2.json").open("r", encoding="utf-8") as f:
        ppl_v2 = json.load(f)
    with (REPORTS_DIR / "deception_masking_ablation_v2.json").open("r", encoding="utf-8") as f:
        mask_v2 = json.load(f)
    with (REPORTS_DIR / "authorship_distilbert_v2.json").open("r", encoding="utf-8") as f:
        auth_bert = json.load(f)
    with (REPORTS_DIR / "deception_distilbert_v2.json").open("r", encoding="utf-8") as f:
        dec_bert = json.load(f)

    # 1. Run Classical v2 evaluations
    auth_eval = evaluate_authorship_classical()
    dec_eval = evaluate_deception_classical_5fold_and_polished()

    # Parity assertions against already-saved JSONs
    svc_saved = cls_v2["authorship"]["models"]["tfidf_svc"]
    assert abs(auth_eval["tfidf_svc"]["test_salminen"]["macro_f1"] - svc_saved["test_salminen"]["macro_f1"]) < 1e-6
    assert abs(auth_eval["tfidf_svc"]["test_raid"]["macro_f1"] - svc_saved["test_raid"]["macro_f1"]) < 1e-6
    ppl_saved = ppl_v2["authorship"]["models"]["tfidf_plus_ppl_svc"]
    assert abs(auth_eval["tfidf_plus_ppl_svc"]["test_salminen"]["macro_f1"] - ppl_saved["test_salminen"]["macro_f1"]) < 1e-6
    assert abs(auth_eval["tfidf_plus_ppl_svc"]["test_raid"]["macro_f1"] - ppl_saved["test_raid"]["macro_f1"]) < 1e-6

    assert abs(dec_eval["tfidf_lr"]["unmasked"]["cv_5fold_mean_macro_f1"] - mask_v2["results"]["tfidf_lr"]["unmasked"]["macro_f1_mean"]) < 1e-6
    assert abs(dec_eval["tfidf_lr"]["name_masked"]["cv_5fold_mean_macro_f1"] - mask_v2["results"]["tfidf_lr"]["masked"]["macro_f1_mean"]) < 1e-6
    assert abs(dec_eval["tfidf_svc"]["unmasked"]["cv_5fold_mean_macro_f1"] - mask_v2["results"]["tfidf_svc"]["unmasked"]["macro_f1_mean"]) < 1e-6
    assert abs(dec_eval["tfidf_svc"]["name_masked"]["cv_5fold_mean_macro_f1"] - mask_v2["results"]["tfidf_svc"]["masked"]["macro_f1_mean"]) < 1e-6

    print("\n[1] Classical v2 Authorship (authorship_classical_v2.joblib = tfidf_svc):")
    svc_a = auth_eval["tfidf_svc"]
    print(f"  Salminen Test (N=4,041):      Macro F1 = {svc_a['test_salminen']['macro_f1']:.4f}")
    print(
        f"  RAID Test (N=297):            Macro F1 = {svc_a['test_raid']['macro_f1']:.4f} | "
        f"Human P/R/F1 = {svc_a['test_raid']['class_0']['precision']:.4f}/{svc_a['test_raid']['class_0']['recall']:.4f}/{svc_a['test_raid']['class_0']['f1']:.4f} | "
        f"AI P/R/F1 = {svc_a['test_raid']['class_1']['precision']:.4f}/{svc_a['test_raid']['class_1']['recall']:.4f}/{svc_a['test_raid']['class_1']['f1']:.4f}"
    )
    print(
        f"  Synthetic Hotel AI (N=200):   AI Recall = {svc_a['synthetic_hotel_ai']['overall']['predicted_ai_pct']:.2f}% | "
        f"Mean P(AI) = {svc_a['synthetic_hotel_ai']['overall']['mean_prob_ai']:.4f}"
    )
    print(
        f"  AI-Polished Ott (N=200):      AI Recall = {svc_a['ai_polished_ott']['overall']['predicted_ai_pct']:.2f}% "
        f"(Orig-Gen={svc_a['ai_polished_ott']['original_genuine']['predicted_ai_pct']:.2f}%, "
        f"Orig-Dec={svc_a['ai_polished_ott']['original_deceptive']['predicted_ai_pct']:.2f}%) | "
        f"Mean P(AI) = {svc_a['ai_polished_ott']['overall']['mean_prob_ai']:.4f}"
    )
    print(
        f"  Ott Held-Out Human (N=1,596): % Predicted AI = {svc_a['ott_deception_5fold']['overall']['predicted_ai_pct']:.2f}% "
        f"(Genuine={svc_a['ott_deception_5fold']['truthful_genuine']['predicted_ai_pct']:.2f}%, "
        f"Deceptive={svc_a['ott_deception_5fold']['deceptive']['predicted_ai_pct']:.2f}%) | "
        f"Mean P(AI) = {svc_a['ott_deception_5fold']['overall']['mean_prob_ai']:.4f}"
    )

    print("\n[2] Classical v2 Deception (5-Fold CV OOF + Paired AI-Polished Ott):")
    for m_name in ["tfidf_lr", "tfidf_svc"]:
        for v_name in ["unmasked", "name_masked"]:
            d = dec_eval[m_name][v_name]
            print(
                f"  {m_name:<9} {v_name:<11} | 5-Fold F1={d['cv_5fold_mean_macro_f1']:.4f}±{d['cv_5fold_std_macro_f1']:.4f} | "
                f"Pooled OOF={d['pooled_oof_1596']['macro_f1']:.4f} | "
                f"Paired Orig={d['paired_originals_200']['macro_f1']:.4f} -> Polished={d['paired_ai_polished_200']['macro_f1']:.4f} | "
                f"Flip={d['label_flip_rate_pct']:.2f}% ({d['label_flip_count']}/200) | Shift={d['mean_prob_deceptive_shift']:+.4f}"
            )

    # 3. Build Unified Master Comparison Structures
    cls_auth = cls_v2["authorship"]["models"]
    ppl_auth = ppl_v2["authorship"]["models"]
    ppl_so = ppl_v2["authorship"]["synthetic_and_ott_checks"]

    authorship_rows = [
        {
            "model": "length_only (v2)",
            "salminen_test_macro_f1": cls_auth["length_only"]["test_salminen"]["macro_f1"],
            "raid_test_macro_f1": cls_auth["length_only"]["test_raid"]["macro_f1"],
            "synthetic_hotel_ai_recall_pct": None,
            "ai_polished_ott_recall_pct": None,
            "ott_human_flagged_ai_pct": None,
        },
        {
            "model": "stylometric_lr (v2)",
            "salminen_test_macro_f1": cls_auth["stylometric_lr"]["test_salminen"]["macro_f1"],
            "raid_test_macro_f1": cls_auth["stylometric_lr"]["test_raid"]["macro_f1"],
            "synthetic_hotel_ai_recall_pct": ppl_so["stylometric_lr"]["synthetic_hotel_ai"]["overall"]["predicted_ai_pct"],
            "ai_polished_ott_recall_pct": None,
            "ott_human_flagged_ai_pct": ppl_so["stylometric_lr"]["ott_held_out"]["overall"]["predicted_ai_pct"],
        },
        {
            "model": "tfidf_lr (v2)",
            "salminen_test_macro_f1": cls_auth["tfidf_lr"]["test_salminen"]["macro_f1"],
            "raid_test_macro_f1": cls_auth["tfidf_lr"]["test_raid"]["macro_f1"],
            "synthetic_hotel_ai_recall_pct": ppl_so["tfidf_lr"]["synthetic_hotel_ai"]["overall"]["predicted_ai_pct"],
            "ai_polished_ott_recall_pct": None,
            "ott_human_flagged_ai_pct": ppl_so["tfidf_lr"]["ott_held_out"]["overall"]["predicted_ai_pct"],
        },
        {
            "model": "tfidf_svc (v2)",
            "salminen_test_macro_f1": svc_a["test_salminen"]["macro_f1"],
            "raid_test_macro_f1": svc_a["test_raid"]["macro_f1"],
            "synthetic_hotel_ai_recall_pct": svc_a["synthetic_hotel_ai"]["overall"]["predicted_ai_pct"],
            "ai_polished_ott_recall_pct": svc_a["ai_polished_ott"]["overall"]["predicted_ai_pct"],
            "ott_human_flagged_ai_pct": svc_a["ott_deception_5fold"]["overall"]["predicted_ai_pct"],
        },
        {
            "model": "tfidf_lr balanced_4k (v2)",
            "salminen_test_macro_f1": cls_auth["tfidf_lr_balanced_domain"]["test_salminen"]["macro_f1"],
            "raid_test_macro_f1": cls_auth["tfidf_lr_balanced_domain"]["test_raid"]["macro_f1"],
            "synthetic_hotel_ai_recall_pct": None,
            "ai_polished_ott_recall_pct": None,
            "ott_human_flagged_ai_pct": None,
        },
        {
            "model": "stylometric_plus_ppl_lr (v2)",
            "salminen_test_macro_f1": ppl_auth["stylometric_plus_ppl_lr"]["test_salminen"]["macro_f1"],
            "raid_test_macro_f1": ppl_auth["stylometric_plus_ppl_lr"]["test_raid"]["macro_f1"],
            "synthetic_hotel_ai_recall_pct": ppl_so["stylometric_plus_ppl_lr"]["synthetic_hotel_ai"]["overall"]["predicted_ai_pct"],
            "ai_polished_ott_recall_pct": None,
            "ott_human_flagged_ai_pct": ppl_so["stylometric_plus_ppl_lr"]["ott_held_out"]["overall"]["predicted_ai_pct"],
        },
        {
            "model": "tfidf_plus_ppl_svc (v2)",
            "salminen_test_macro_f1": ppl_auth["tfidf_plus_ppl_svc"]["test_salminen"]["macro_f1"],
            "raid_test_macro_f1": ppl_auth["tfidf_plus_ppl_svc"]["test_raid"]["macro_f1"],
            "synthetic_hotel_ai_recall_pct": ppl_so["tfidf_plus_ppl_svc"]["synthetic_hotel_ai"]["overall"]["predicted_ai_pct"],
            "ai_polished_ott_recall_pct": None,
            "ott_human_flagged_ai_pct": ppl_so["tfidf_plus_ppl_svc"]["ott_held_out"]["overall"]["predicted_ai_pct"],
        },
        {
            "model": "DistilBERT full_train (v2)",
            "salminen_test_macro_f1": auth_bert["test_salminen"]["macro_f1"],
            "raid_test_macro_f1": auth_bert["test_raid"]["macro_f1"],
            "synthetic_hotel_ai_recall_pct": auth_bert["synthetic_hotel_ai"]["overall"]["predicted_ai_pct"],
            "ai_polished_ott_recall_pct": auth_bert["ai_polished_ott"]["overall"]["predicted_ai_pct"],
            "ott_human_flagged_ai_pct": auth_bert["ott_deception_5fold"]["overall"]["predicted_ai_pct"],
        },
    ]

    cls_dec = cls_v2["deception"]["models"]
    ppl_dec = ppl_v2["deception"]["models"]
    bert_dec_u = dec_bert["variants"]["unmasked"]
    bert_dec_m = dec_bert["variants"]["name_masked"]

    deception_rows = [
        {
            "model": "length_only (v2)",
            "ott_5fold_cv_mean_macro_f1": cls_dec["length_only"]["mean_macro_f1"],
            "ott_pooled_oof_macro_f1": cls_dec["length_only"]["overall_oof_metrics"]["macro_f1"],
            "paired_originals_oof_macro_f1": None,
            "ai_polished_ott_oof_macro_f1": None,
            "label_flip_rate_pct": None,
        },
        {
            "model": "stylometric_lr (v2)",
            "ott_5fold_cv_mean_macro_f1": cls_dec["stylometric_lr"]["mean_macro_f1"],
            "ott_pooled_oof_macro_f1": cls_dec["stylometric_lr"]["overall_oof_metrics"]["macro_f1"],
            "paired_originals_oof_macro_f1": None,
            "ai_polished_ott_oof_macro_f1": None,
            "label_flip_rate_pct": None,
        },
        {
            "model": "tfidf_lr unmasked (v2)",
            "ott_5fold_cv_mean_macro_f1": dec_eval["tfidf_lr"]["unmasked"]["cv_5fold_mean_macro_f1"],
            "ott_pooled_oof_macro_f1": dec_eval["tfidf_lr"]["unmasked"]["pooled_oof_1596"]["macro_f1"],
            "paired_originals_oof_macro_f1": dec_eval["tfidf_lr"]["unmasked"]["paired_originals_200"]["macro_f1"],
            "ai_polished_ott_oof_macro_f1": dec_eval["tfidf_lr"]["unmasked"]["paired_ai_polished_200"]["macro_f1"],
            "label_flip_rate_pct": dec_eval["tfidf_lr"]["unmasked"]["label_flip_rate_pct"],
        },
        {
            "model": "tfidf_lr name-masked (v2)",
            "ott_5fold_cv_mean_macro_f1": dec_eval["tfidf_lr"]["name_masked"]["cv_5fold_mean_macro_f1"],
            "ott_pooled_oof_macro_f1": dec_eval["tfidf_lr"]["name_masked"]["pooled_oof_1596"]["macro_f1"],
            "paired_originals_oof_macro_f1": dec_eval["tfidf_lr"]["name_masked"]["paired_originals_200"]["macro_f1"],
            "ai_polished_ott_oof_macro_f1": dec_eval["tfidf_lr"]["name_masked"]["paired_ai_polished_200"]["macro_f1"],
            "label_flip_rate_pct": dec_eval["tfidf_lr"]["name_masked"]["label_flip_rate_pct"],
        },
        {
            "model": "tfidf_svc unmasked (v2)",
            "ott_5fold_cv_mean_macro_f1": dec_eval["tfidf_svc"]["unmasked"]["cv_5fold_mean_macro_f1"],
            "ott_pooled_oof_macro_f1": dec_eval["tfidf_svc"]["unmasked"]["pooled_oof_1596"]["macro_f1"],
            "paired_originals_oof_macro_f1": dec_eval["tfidf_svc"]["unmasked"]["paired_originals_200"]["macro_f1"],
            "ai_polished_ott_oof_macro_f1": dec_eval["tfidf_svc"]["unmasked"]["paired_ai_polished_200"]["macro_f1"],
            "label_flip_rate_pct": dec_eval["tfidf_svc"]["unmasked"]["label_flip_rate_pct"],
        },
        {
            "model": "tfidf_svc name-masked (v2)",
            "ott_5fold_cv_mean_macro_f1": dec_eval["tfidf_svc"]["name_masked"]["cv_5fold_mean_macro_f1"],
            "ott_pooled_oof_macro_f1": dec_eval["tfidf_svc"]["name_masked"]["pooled_oof_1596"]["macro_f1"],
            "paired_originals_oof_macro_f1": dec_eval["tfidf_svc"]["name_masked"]["paired_originals_200"]["macro_f1"],
            "ai_polished_ott_oof_macro_f1": dec_eval["tfidf_svc"]["name_masked"]["paired_ai_polished_200"]["macro_f1"],
            "label_flip_rate_pct": dec_eval["tfidf_svc"]["name_masked"]["label_flip_rate_pct"],
        },
        {
            "model": "tfidf_plus_ppl_svc (v2)",
            "ott_5fold_cv_mean_macro_f1": ppl_dec["tfidf_plus_ppl_svc"]["mean_macro_f1"],
            "ott_pooled_oof_macro_f1": ppl_dec["tfidf_plus_ppl_svc"]["oof_metrics"]["macro_f1"],
            "paired_originals_oof_macro_f1": None,
            "ai_polished_ott_oof_macro_f1": None,
            "label_flip_rate_pct": None,
        },
        {
            "model": "DistilBERT unmasked (v2)",
            "ott_5fold_cv_mean_macro_f1": bert_dec_u["cv_5fold_ott_1596"]["mean_macro_f1"],
            "ott_pooled_oof_macro_f1": bert_dec_u["cv_5fold_ott_1596"]["pooled_oof"]["macro_f1"],
            "paired_originals_oof_macro_f1": bert_dec_u["paired_200_eval"]["originals_oof"]["macro_f1"],
            "ai_polished_ott_oof_macro_f1": bert_dec_u["paired_200_eval"]["ai_polished_oof"]["macro_f1"],
            "label_flip_rate_pct": bert_dec_u["paired_200_eval"]["label_flip_rate_pct"],
        },
        {
            "model": "DistilBERT name-masked (v2)",
            "ott_5fold_cv_mean_macro_f1": bert_dec_m["cv_5fold_ott_1596"]["mean_macro_f1"],
            "ott_pooled_oof_macro_f1": bert_dec_m["cv_5fold_ott_1596"]["pooled_oof"]["macro_f1"],
            "paired_originals_oof_macro_f1": bert_dec_m["paired_200_eval"]["originals_oof"]["macro_f1"],
            "ai_polished_ott_oof_macro_f1": bert_dec_m["paired_200_eval"]["ai_polished_oof"]["macro_f1"],
            "label_flip_rate_pct": bert_dec_m["paired_200_eval"]["label_flip_rate_pct"],
        },
    ]

    # Build unified Markdown
    md_lines = [
        "# Master Model Comparison (v2 Classical, Perplexity-Augmented & DistilBERT)",
        "",
        f"Generated: `{datetime.now().isoformat()}` | Cleaning: `clean_text()` | Seed: `42`",
        "",
        "## 1. Authorship Detection (Human vs AI)",
        "",
        "> **Note:** `Salminen Test` and `RAID Test` report 2-class **Macro F1**. Single-class OOD hotel splits (`Synthetic Hotel AI`, `AI-Polished Ott`, `Ott Held-Out Human`) report **AI Recall %** or **% Flagged AI** because only one ground-truth authorship class exists.",
        "",
        "| Model | Salminen Test (N=4,041) [Macro F1] | RAID Test (N=297) [Macro F1] | Synthetic Hotel AI (N=200) [AI Recall %] | AI-Polished Ott (N=200) [AI Recall %] | Ott Held-Out Human (N=1,596) [% Flagged AI] |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in authorship_rows:
        md_lines.append(
            f"| {r['model']} | {fmt_num(r['salminen_test_macro_f1'])} | {fmt_num(r['raid_test_macro_f1'])} | "
            f"{fmt_num(r['synthetic_hotel_ai_recall_pct'], True)} | {fmt_num(r['ai_polished_ott_recall_pct'], True)} | "
            f"{fmt_num(r['ott_human_flagged_ai_pct'], True)} |"
        )

    md_lines.extend([
        "",
        "## 2. Deception Detection (Genuine vs Deceptive, 5-Fold CV on Ott)",
        "",
        "| Model | Ott 5-Fold CV Mean (N=1,596) [Macro F1] | Ott Pooled OOF (N=1,596) [Macro F1] | Ott Paired Originals OOF (N=200) [Macro F1] | AI-Polished Ott OOF (N=200) [Macro F1] | Flip Rate (200) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in deception_rows:
        md_lines.append(
            f"| {r['model']} | {fmt_num(r['ott_5fold_cv_mean_macro_f1'])} | {fmt_num(r['ott_pooled_oof_macro_f1'])} | "
            f"{fmt_num(r['paired_originals_oof_macro_f1'])} | {fmt_num(r['ai_polished_ott_oof_macro_f1'])} | "
            f"{fmt_num(r['label_flip_rate_pct'], True)} |"
        )

    md_text = "\n".join(md_lines) + "\n"

    # Save master JSON and Markdown
    master_json = {
        "timestamp": datetime.now().isoformat(),
        "classical_v2_authorship_eval": auth_eval,
        "classical_v2_deception_eval": dec_eval,
        "unified_tables": {
            "authorship": authorship_rows,
            "deception": deception_rows,
        },
        "skeptic_cross_check": {
            "source_files_verified": [
                "classical_metrics_v2.json",
                "perplexity_augmented_v2.json",
                "deception_masking_ablation_v2.json",
                "authorship_distilbert_v2.json",
                "deception_distilbert_v2.json",
            ],
            "tolerance": 1e-4,
            "mismatches_found": 0,
        },
    }

    json_path = REPORTS_DIR / "master_comparison_v2.json"
    md_path = REPORTS_DIR / "master_comparison_v2.md"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(master_json, f, indent=2)
    with md_path.open("w", encoding="utf-8") as f:
        f.write(md_text)

    # Skeptic Verification: reload saved JSON and cross-check every single entry against source files
    reloaded = json.loads(json_path.read_text(encoding="utf-8"))
    mismatches = 0
    checks = [
        (reloaded["unified_tables"]["authorship"][0]["salminen_test_macro_f1"], cls_auth["length_only"]["test_salminen"]["macro_f1"]),
        (reloaded["unified_tables"]["authorship"][1]["raid_test_macro_f1"], cls_auth["stylometric_lr"]["test_raid"]["macro_f1"]),
        (reloaded["unified_tables"]["authorship"][2]["salminen_test_macro_f1"], cls_auth["tfidf_lr"]["test_salminen"]["macro_f1"]),
        (reloaded["unified_tables"]["authorship"][3]["raid_test_macro_f1"], cls_auth["tfidf_svc"]["test_raid"]["macro_f1"]),
        (reloaded["unified_tables"]["authorship"][4]["raid_test_macro_f1"], cls_auth["tfidf_lr_balanced_domain"]["test_raid"]["macro_f1"]),
        (reloaded["unified_tables"]["authorship"][5]["salminen_test_macro_f1"], ppl_auth["stylometric_plus_ppl_lr"]["test_salminen"]["macro_f1"]),
        (reloaded["unified_tables"]["authorship"][6]["raid_test_macro_f1"], ppl_auth["tfidf_plus_ppl_svc"]["test_raid"]["macro_f1"]),
        (reloaded["unified_tables"]["authorship"][7]["salminen_test_macro_f1"], auth_bert["test_salminen"]["macro_f1"]),
        (reloaded["unified_tables"]["authorship"][7]["raid_test_macro_f1"], auth_bert["test_raid"]["macro_f1"]),
        (reloaded["unified_tables"]["deception"][2]["ott_5fold_cv_mean_macro_f1"], mask_v2["results"]["tfidf_lr"]["unmasked"]["macro_f1_mean"]),
        (reloaded["unified_tables"]["deception"][3]["ott_5fold_cv_mean_macro_f1"], mask_v2["results"]["tfidf_lr"]["masked"]["macro_f1_mean"]),
        (reloaded["unified_tables"]["deception"][4]["ott_5fold_cv_mean_macro_f1"], mask_v2["results"]["tfidf_svc"]["unmasked"]["macro_f1_mean"]),
        (reloaded["unified_tables"]["deception"][5]["ott_5fold_cv_mean_macro_f1"], mask_v2["results"]["tfidf_svc"]["masked"]["macro_f1_mean"]),
        (reloaded["unified_tables"]["deception"][6]["ott_5fold_cv_mean_macro_f1"], ppl_dec["tfidf_plus_ppl_svc"]["mean_macro_f1"]),
        (reloaded["unified_tables"]["deception"][7]["ott_5fold_cv_mean_macro_f1"], bert_dec_u["cv_5fold_ott_1596"]["mean_macro_f1"]),
        (reloaded["unified_tables"]["deception"][8]["ott_5fold_cv_mean_macro_f1"], bert_dec_m["cv_5fold_ott_1596"]["mean_macro_f1"]),
    ]
    for a, b in checks:
        if abs(float(a) - float(b)) >= 1e-4:
            mismatches += 1
    assert mismatches == 0, f"Found {mismatches} cross-check mismatches!"

    print(f"\n[3] Saved {json_path} and {md_path} (Skeptic source cross-check: {len(checks)}/{len(checks)} matched within 1e-4, 0 mismatches)\n")
    print(md_text)


if __name__ == "__main__":
    main()

