import json
import os
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from ml.src.data.cleaning import clean_text
from ml.src.features.stylometric import FEATURE_NAMES as STYLO_FEATURE_NAMES
from ml.src.features.stylometric import StylometricExtractor

DATA_DIR = Path("data/processed")
REPORTS_DIR = Path("ml/reports")
MODELS_DIR = Path("api/models")
PPL_CSV_PATH = DATA_DIR / "gpt2_perplexity_v2.csv"
V2_BASELINE_JSON = REPORTS_DIR / "classical_metrics_v2.json"
REPORT_OUTPUT_PATH = REPORTS_DIR / "perplexity_augmented_v2.json"

SEED = 42
TOKEN_PATTERN = r"(?u)\b\w+\b"
PPL_COLS = ["mean_log_prob", "perplexity", "std_log_prob"]
INPUT_COLS = ["text_clean"] + PPL_COLS
ALL_DENSE_FEATURE_NAMES = list(STYLO_FEATURE_NAMES) + PPL_COLS


# -----------------------------------------------------------------------------
# Helpers: Merging, Metrics, Bootstrap CIs, Feature Importance
# -----------------------------------------------------------------------------
def merge_perplexity(df: pd.DataFrame, ppl_df: pd.DataFrame, source_file_tag: str, name: str) -> pd.DataFrame:
    sub_ppl = ppl_df[ppl_df["source_file"] == source_file_tag][["row_id"] + PPL_COLS].copy()
    assert len(sub_ppl) > 0, f"No perplexity rows found for source_file={source_file_tag}"
    assert sub_ppl["row_id"].duplicated().sum() == 0, f"Duplicate row_ids in perplexity for {source_file_tag}"

    merged = df.merge(sub_ppl, on="row_id", how="left", validate="one_to_one")
    assert len(merged) == len(df), f"Row count mismatch after merge on {name}: {len(merged)} vs {len(df)}"
    missing_counts = merged[PPL_COLS].isna().sum().to_dict()
    assert sum(missing_counts.values()) == 0, f"Found NaN/missing perplexity values in {name}: {missing_counts}"

    merged["text_clean"] = merged["text"].fillna("").astype(str).apply(clean_text)
    print(f"  Merged {name:<25} (source_file={source_file_tag:<18}): {len(merged):,} rows | 0 NaNs")
    return merged


def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    prec_0 = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    rec_0 = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    f1_0 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)

    prec_1 = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec_1 = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred).tolist()

    auc = None
    if y_prob is not None:
        try:
            auc = float(roc_auc_score(y_true, y_prob))
        except Exception:
            auc = None

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "roc_auc": auc,
        "class_0": {"precision": float(prec_0), "recall": float(rec_0), "f1": float(f1_0)},
        "class_1": {"precision": float(prec_1), "recall": float(rec_1), "f1": float(f1_1)},
        "confusion_matrix": cm,
    }


def bootstrap_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_bootstraps: int = 1000, seed: int = SEED) -> dict:
    rng = np.random.RandomState(seed)
    n = len(y_true)
    boot_f1s = np.empty(n_bootstraps, dtype=float)
    for b in range(n_bootstraps):
        idx = rng.randint(0, n, size=n)
        boot_f1s[b] = f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0)
    return {
        "n_bootstraps": n_bootstraps,
        "observed_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "bootstrap_mean": float(np.mean(boot_f1s)),
        "bootstrap_std": float(np.std(boot_f1s)),
        "ci_95_lower": float(np.percentile(boot_f1s, 2.5)),
        "ci_95_upper": float(np.percentile(boot_f1s, 97.5)),
    }


def get_dense_and_top_features(pipe, model_name: str, top_n: int = 20) -> dict:
    try:
        clf = pipe.named_steps["clf"]
        if isinstance(clf, CalibratedClassifierCV):
            coef_list = [getattr(c, "estimator", c).coef_ for c in clf.calibrated_classifiers_]
            coefs = np.mean(coef_list, axis=0).ravel()
        elif hasattr(clf, "coef_"):
            coefs = clf.coef_.ravel()
        else:
            return {"top_negative": [], "top_positive": [], "dense_weights": {}}

        if "features" in pipe.named_steps:
            # stylometric_plus_ppl_lr or combined ColumnTransformer
            feat_step = pipe.named_steps["features"]
            if "tfidf" in feat_step.named_transformers_:
                tfidf_names = [f"tfidf__{t}" for t in feat_step.named_transformers_["tfidf"].get_feature_names_out()]
                num_names = [f"num__{n}" for n in ALL_DENSE_FEATURE_NAMES]
                feat_names = np.array(tfidf_names + num_names)
            else:
                feat_names = np.array(ALL_DENSE_FEATURE_NAMES)
        elif "tfidf" in pipe.named_steps:
            feat_names = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
        elif "style" in pipe.named_steps:
            feat_names = np.array(STYLO_FEATURE_NAMES)
        else:
            feat_names = np.array([f"f_{i}" for i in range(len(coefs))])

        sorted_idx = np.argsort(coefs)
        top_neg = [{"feature": str(feat_names[i]), "coef": float(coefs[i])} for i in sorted_idx[:top_n]]
        top_pos = [{"feature": str(feat_names[i]), "coef": float(coefs[i])} for i in sorted_idx[-top_n:][::-1]]

        dense_weights = {}
        for fn, val in zip(feat_names, coefs):
            clean_fn = fn.replace("num__", "")
            if clean_fn in ALL_DENSE_FEATURE_NAMES:
                dense_weights[clean_fn] = float(val)

        return {"top_negative": top_neg, "top_positive": top_pos, "dense_weights": dense_weights}
    except Exception as exc:
        return {"error": str(exc), "top_negative": [], "top_positive": [], "dense_weights": {}}


# -----------------------------------------------------------------------------
# Pipeline Builders
# -----------------------------------------------------------------------------
def make_stylo_ppl_transformer(ppl_cols: list[str] | None = None):
    cols = PPL_COLS if ppl_cols is None else ppl_cols
    transformers = [("stylo", StylometricExtractor(), "text_clean")]
    if cols:
        transformers.append(("ppl", "passthrough", cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_stylometric_plus_ppl_lr(ppl_cols: list[str] | None = None):
    return Pipeline([
        ("features", make_stylo_ppl_transformer(ppl_cols)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
    ])


def build_tfidf_plus_ppl_lr(max_features: int = 10000):
    num_branch = Pipeline([
        ("stylo_ppl", make_stylo_ppl_transformer()),
        ("scaler", StandardScaler()),
    ])
    ct = ColumnTransformer(
        transformers=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_features,
                    sublinear_tf=True,
                    min_df=2,
                    token_pattern=TOKEN_PATTERN,
                ),
                "text_clean",
            ),
            ("num", num_branch, INPUT_COLS),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("features", ct),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
    ])


def build_tfidf_plus_ppl_svc(max_features: int = 10000):
    num_branch = Pipeline([
        ("stylo_ppl", make_stylo_ppl_transformer()),
        ("scaler", StandardScaler()),
    ])
    ct = ColumnTransformer(
        transformers=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_features,
                    sublinear_tf=True,
                    min_df=2,
                    token_pattern=TOKEN_PATTERN,
                ),
                "text_clean",
            ),
            ("num", num_branch, INPUT_COLS),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("features", ct),
        ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, dual=False, random_state=SEED), method="sigmoid", cv=3)),
    ])


def build_v2_baseline_models(max_features: int = 10000):
    return {
        "stylometric_lr": lambda: Pipeline([
            ("style", StylometricExtractor()),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
        ]),
        "tfidf_lr": lambda: Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, sublinear_tf=True, min_df=2, token_pattern=TOKEN_PATTERN)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
        ]),
        "tfidf_svc": lambda: Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, sublinear_tf=True, min_df=2, token_pattern=TOKEN_PATTERN)),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, dual=False, random_state=SEED), method="sigmoid", cv=3)),
        ]),
    }


def evaluate_on_synthetic_and_ott(pipe, synth_df: pd.DataFrame, ott_df: pd.DataFrame, is_ppl_model: bool) -> dict:
    X_synth = synth_df[INPUT_COLS] if is_ppl_model else synth_df["text_clean"]
    X_ott = ott_df[INPUT_COLS] if is_ppl_model else ott_df["text_clean"]

    s_preds = pipe.predict(X_synth)
    s_probs = pipe.predict_proba(X_synth)[:, 1]
    pos_mask = (synth_df["sentiment"] == "positive").values
    neg_mask = (synth_df["sentiment"] == "negative").values

    o_preds = pipe.predict(X_ott)
    o_probs = pipe.predict_proba(X_ott)[:, 1]
    gen_mask = (ott_df["deception_label"] == "genuine").values
    dec_mask = (ott_df["deception_label"] == "deceptive").values

    return {
        "synthetic_hotel_ai": {
            "overall": {
                "n": int(len(synth_df)),
                "predicted_ai_count": int((s_preds == 1).sum()),
                "predicted_ai_pct": float((s_preds == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(s_probs)),
                "median_prob_ai": float(np.median(s_probs)),
            },
            "positive": {
                "n": int(pos_mask.sum()),
                "predicted_ai_count": int((s_preds[pos_mask] == 1).sum()),
                "predicted_ai_pct": float((s_preds[pos_mask] == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(s_probs[pos_mask])),
                "median_prob_ai": float(np.median(s_probs[pos_mask])),
            },
            "negative": {
                "n": int(neg_mask.sum()),
                "predicted_ai_count": int((s_preds[neg_mask] == 1).sum()),
                "predicted_ai_pct": float((s_preds[neg_mask] == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(s_probs[neg_mask])),
                "median_prob_ai": float(np.median(s_probs[neg_mask])),
            },
        },
        "ott_held_out": {
            "overall": {
                "n": int(len(ott_df)),
                "predicted_ai_count": int((o_preds == 1).sum()),
                "predicted_ai_pct": float((o_preds == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(o_probs)),
                "median_prob_ai": float(np.median(o_probs)),
            },
            "truthful_genuine": {
                "n": int(gen_mask.sum()),
                "predicted_ai_count": int((o_preds[gen_mask] == 1).sum()),
                "predicted_ai_pct": float((o_preds[gen_mask] == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(o_probs[gen_mask])),
                "median_prob_ai": float(np.median(o_probs[gen_mask])),
            },
            "deceptive": {
                "n": int(dec_mask.sum()),
                "predicted_ai_count": int((o_preds[dec_mask] == 1).sum()),
                "predicted_ai_pct": float((o_preds[dec_mask] == 1).mean() * 100.0),
                "mean_prob_ai": float(np.mean(o_probs[dec_mask])),
                "median_prob_ai": float(np.median(o_probs[dec_mask])),
            },
        },
    }


def main():
    print("=" * 80)
    print("ITEM B (PART 2): GPT-2 PERPLEXITY INTEGRATION, CIs, CROSS-DOMAIN & SKEPTIC AUDIT")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # 1. MERGE & VERIFY PERPLEXITY FEATURES
    # -------------------------------------------------------------------------
    print("\n[1] MERGING & VERIFYING gpt2_perplexity_v2.csv")
    ppl_df = pd.read_csv(PPL_CSV_PATH)
    print(f"Loaded {PPL_CSV_PATH}: shape={ppl_df.shape}")

    train_raw = pd.read_csv(DATA_DIR / "train.csv")
    val_raw = pd.read_csv(DATA_DIR / "val.csv")
    test_raw = pd.read_csv(DATA_DIR / "test.csv")
    ott_raw = pd.read_csv(DATA_DIR / "ott_deception_5fold.csv")
    synth_raw = pd.read_csv(DATA_DIR / "synthetic_hotel_ai.csv")

    train_df = merge_perplexity(train_raw, ppl_df, "unified_dataset", "train.csv")
    val_df = merge_perplexity(val_raw, ppl_df, "unified_dataset", "val.csv")
    test_df = merge_perplexity(test_raw, ppl_df, "unified_dataset", "test.csv")
    ott_df = merge_perplexity(ott_raw, ppl_df, "unified_dataset", "ott_deception_5fold.csv")
    synth_df = merge_perplexity(synth_raw, ppl_df, "synthetic_hotel_ai", "synthetic_hotel_ai.csv")

    # Filter Authorship splits strictly to Salminen + RAID (exclude Ott)
    train_main = train_df[train_df["source_dataset"].isin(["salminen", "raid"])].reset_index(drop=True)
    val_main = val_df[val_df["source_dataset"].isin(["salminen", "raid"])].reset_index(drop=True)
    test_main = test_df[test_df["source_dataset"].isin(["salminen", "raid"])].reset_index(drop=True)
    test_sal = test_main[test_main["source_dataset"] == "salminen"].reset_index(drop=True)
    test_raid = test_main[test_main["source_dataset"] == "raid"].reset_index(drop=True)

    y_train = (train_main["authorship_label"] == "ai").astype(int).values
    y_val = (val_main["authorship_label"] == "ai").astype(int).values
    y_test_main = (test_main["authorship_label"] == "ai").astype(int).values
    y_test_sal = (test_sal["authorship_label"] == "ai").astype(int).values
    y_test_raid = (test_raid["authorship_label"] == "ai").astype(int).values

    # Load v2 baseline metrics JSON for cross-checking
    with open(V2_BASELINE_JSON, "r", encoding="utf-8") as f:
        v2_baseline_json = json.load(f)

    # -------------------------------------------------------------------------
    # 2 & 3. TRAIN & EVALUATE BASELINES + PERPLEXITY-AUGMENTED AUTHORSHIP MODELS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[2 & 3] AUTHORSHIP TRAINING, VAL-ONLY SELECTION & BOOTSTRAP 95% CIs")
    print("=" * 80)

    baseline_builders = build_v2_baseline_models(max_features=10000)
    ppl_builders = {
        "stylometric_plus_ppl_lr": lambda: build_stylometric_plus_ppl_lr(),
        "tfidf_plus_ppl_lr": lambda: build_tfidf_plus_ppl_lr(max_features=10000),
        "tfidf_plus_ppl_svc": lambda: build_tfidf_plus_ppl_svc(max_features=10000),
    }

    auth_results = {}
    auth_pipes = {}
    synth_ott_checks = {}

    # Fit baselines cleanly to obtain exact per-row predictions for 1000-resample bootstrap CIs
    for m_name, fn in baseline_builders.items():
        print(f"\nRecomputing v2 baseline for CIs & detailed checks: {m_name}...")
        pipe = fn()
        pipe.fit(train_main["text_clean"], y_train)
        auth_pipes[m_name] = pipe

        val_p, val_pr = pipe.predict(val_main["text_clean"]), pipe.predict_proba(val_main["text_clean"])[:, 1]
        main_p, main_pr = pipe.predict(test_main["text_clean"]), pipe.predict_proba(test_main["text_clean"])[:, 1]
        sal_p, sal_pr = pipe.predict(test_sal["text_clean"]), pipe.predict_proba(test_sal["text_clean"])[:, 1]
        raid_p, raid_pr = pipe.predict(test_raid["text_clean"]), pipe.predict_proba(test_raid["text_clean"])[:, 1]

        res = {
            "validation": compute_metrics(y_val, val_p, val_pr),
            "test_main": compute_metrics(y_test_main, main_p, main_pr),
            "test_salminen": compute_metrics(y_test_sal, sal_p, sal_pr),
            "test_raid": compute_metrics(y_test_raid, raid_p, raid_pr),
            "bootstrap_salminen": bootstrap_macro_f1(y_test_sal, sal_p, n_bootstraps=1000, seed=SEED),
            "bootstrap_raid": bootstrap_macro_f1(y_test_raid, raid_p, n_bootstraps=1000, seed=SEED),
        }
        # Assert parity with classical_metrics_v2.json
        json_sal_f1 = v2_baseline_json["authorship"]["models"][m_name]["test_salminen"]["macro_f1"]
        json_raid_f1 = v2_baseline_json["authorship"]["models"][m_name]["test_raid"]["macro_f1"]
        assert abs(res["test_salminen"]["macro_f1"] - json_sal_f1) < 1e-6, f"Mismatch {m_name} Salminen"
        assert abs(res["test_raid"]["macro_f1"] - json_raid_f1) < 1e-6, f"Mismatch {m_name} RAID"

        auth_results[m_name] = res
        synth_ott_checks[m_name] = evaluate_on_synthetic_and_ott(pipe, synth_df, ott_df, is_ppl_model=False)
        print(f"  Val F1={res['validation']['macro_f1']:.4f} | Sal F1={res['test_salminen']['macro_f1']:.4f} "
              f"95%CI=[{res['bootstrap_salminen']['ci_95_lower']:.4f}, {res['bootstrap_salminen']['ci_95_upper']:.4f}] | "
              f"RAID F1={res['test_raid']['macro_f1']:.4f} "
              f"95%CI=[{res['bootstrap_raid']['ci_95_lower']:.4f}, {res['bootstrap_raid']['ci_95_upper']:.4f}]")

    # Train new perplexity-augmented models
    best_ppl_auth_name = None
    best_ppl_auth_val_f1 = -1.0

    for m_name, fn in ppl_builders.items():
        print(f"\nFitting perplexity-augmented authorship model: {m_name}...")
        pipe = fn()
        pipe.fit(train_main[INPUT_COLS], y_train)
        auth_pipes[m_name] = pipe

        val_p, val_pr = pipe.predict(val_main[INPUT_COLS]), pipe.predict_proba(val_main[INPUT_COLS])[:, 1]
        main_p, main_pr = pipe.predict(test_main[INPUT_COLS]), pipe.predict_proba(test_main[INPUT_COLS])[:, 1]
        sal_p, sal_pr = pipe.predict(test_sal[INPUT_COLS]), pipe.predict_proba(test_sal[INPUT_COLS])[:, 1]
        raid_p, raid_pr = pipe.predict(test_raid[INPUT_COLS]), pipe.predict_proba(test_raid[INPUT_COLS])[:, 1]

        res = {
            "validation": compute_metrics(y_val, val_p, val_pr),
            "test_main": compute_metrics(y_test_main, main_p, main_pr),
            "test_salminen": compute_metrics(y_test_sal, sal_p, sal_pr),
            "test_raid": compute_metrics(y_test_raid, raid_p, raid_pr),
            "bootstrap_salminen": bootstrap_macro_f1(y_test_sal, sal_p, n_bootstraps=1000, seed=SEED),
            "bootstrap_raid": bootstrap_macro_f1(y_test_raid, raid_p, n_bootstraps=1000, seed=SEED),
            "features": get_dense_and_top_features(pipe, m_name, top_n=20),
        }
        auth_results[m_name] = res
        synth_ott_checks[m_name] = evaluate_on_synthetic_and_ott(pipe, synth_df, ott_df, is_ppl_model=True)

        print(f"  Val F1={res['validation']['macro_f1']:.4f} | Sal F1={res['test_salminen']['macro_f1']:.4f} "
              f"95%CI=[{res['bootstrap_salminen']['ci_95_lower']:.4f}, {res['bootstrap_salminen']['ci_95_upper']:.4f}] | "
              f"RAID F1={res['test_raid']['macro_f1']:.4f} "
              f"95%CI=[{res['bootstrap_raid']['ci_95_lower']:.4f}, {res['bootstrap_raid']['ci_95_upper']:.4f}]")

        # Strict val.csv selection
        if res["validation"]["macro_f1"] > best_ppl_auth_val_f1:
            best_ppl_auth_val_f1 = res["validation"]["macro_f1"]
            best_ppl_auth_name = m_name

    # Save best perplexity-augmented authorship model strictly selected on val.csv
    auth_save_path = MODELS_DIR / "authorship_best_ppl_v2.joblib"
    joblib.dump(auth_pipes[best_ppl_auth_name], auth_save_path)
    print(f"\n[Val-Only Selection] Best *_ppl_* Authorship Model: '{best_ppl_auth_name}' (Val Macro F1 = {best_ppl_auth_val_f1:.4f})")
    print(f"Saved best authorship *_ppl_v2 model to: {auth_save_path}")

    # CI Comparisons
    print("\n--- Bootstrap 95% CI Significance Comparisons ---")
    comparison_pairs = [
        ("stylometric_plus_ppl_lr", "stylometric_lr"),
        ("tfidf_plus_ppl_lr", "tfidf_lr"),
        ("tfidf_plus_ppl_svc", "tfidf_svc"),
    ]
    ci_comparisons = []
    for new_m, base_m in comparison_pairs:
        for ds_key, boot_key, label in [
            ("test_salminen", "bootstrap_salminen", "Salminen Test"),
            ("test_raid", "bootstrap_raid", "RAID Test"),
        ]:
            base_f1 = auth_results[base_m][ds_key]["macro_f1"]
            base_ci_lo = auth_results[base_m][boot_key]["ci_95_lower"]
            base_ci_hi = auth_results[base_m][boot_key]["ci_95_upper"]
            new_f1 = auth_results[new_m][ds_key]["macro_f1"]
            new_ci_lo = auth_results[new_m][boot_key]["ci_95_lower"]
            new_ci_hi = auth_results[new_m][boot_key]["ci_95_upper"]
            diff = new_f1 - base_f1
            outside_ci = bool(new_f1 < base_ci_lo or new_f1 > base_ci_hi)
            exceeds_upper = bool(new_f1 > base_ci_hi)
            ci_comparisons.append({
                "dataset": label,
                "baseline_model": base_m,
                "new_model": new_m,
                "baseline_macro_f1": base_f1,
                "baseline_95ci": [base_ci_lo, base_ci_hi],
                "new_macro_f1": new_f1,
                "new_95ci": [new_ci_lo, new_ci_hi],
                "delta_macro_f1": diff,
                "outside_baseline_95ci": outside_ci,
                "significant_improvement": exceeds_upper,
            })

    ci_df = pd.DataFrame([
        {
            "Dataset": c["dataset"],
            "Comparison": f"{c['new_model']} vs {c['baseline_model']}",
            "Base F1 [95% CI]": f"{c['baseline_macro_f1']:.4f} [{c['baseline_95ci'][0]:.4f}, {c['baseline_95ci'][1]:.4f}]",
            "New F1 [95% CI]": f"{c['new_macro_f1']:.4f} [{c['new_95ci'][0]:.4f}, {c['new_95ci'][1]:.4f}]",
            "Delta": f"{c['delta_macro_f1']:+.4f}",
            "Outside Base CI?": c["outside_baseline_95ci"],
            "Sig. Improvement (>Base Upper)?": c["significant_improvement"],
        }
        for c in ci_comparisons
    ])
    print(ci_df.to_string(index=False))

    # -------------------------------------------------------------------------
    # DECEPTION 5-FOLD CV ON OTT (UNMASKED)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[2b] DECEPTION 5-FOLD CV ON OTT (v2 Baselines vs *_ppl_* Models)")
    print("=" * 80)

    y_ott_dec = (ott_df["deception_label"] == "deceptive").astype(int).values
    dec_folds = ott_df["deception_cv_fold"].values

    dec_ppl_builders = {
        "stylometric_plus_ppl_lr": (lambda: build_stylometric_plus_ppl_lr(), True),
        "tfidf_plus_ppl_lr": (lambda: build_tfidf_plus_ppl_lr(max_features=5000), True),
        "tfidf_plus_ppl_svc": (lambda: build_tfidf_plus_ppl_svc(max_features=5000), True),
    }

    dec_results = {}
    best_ppl_dec_name = None
    best_ppl_dec_f1 = -1.0

    for m_name, (fn, is_ppl) in dec_ppl_builders.items():
        fold_metrics = []
        oof_preds = np.zeros(len(ott_df), dtype=int)
        oof_probs = np.zeros(len(ott_df), dtype=float)

        for fold in range(5):
            tr_idx = np.where(dec_folds != fold)[0]
            te_idx = np.where(dec_folds == fold)[0]
            X_tr = ott_df.iloc[tr_idx][INPUT_COLS] if is_ppl else ott_df.iloc[tr_idx]["text_clean"]
            X_te = ott_df.iloc[te_idx][INPUT_COLS] if is_ppl else ott_df.iloc[te_idx]["text_clean"]

            pipe = fn()
            pipe.fit(X_tr, y_ott_dec[tr_idx])
            p = pipe.predict(X_te)
            pr = pipe.predict_proba(X_te)[:, 1]
            oof_preds[te_idx] = p
            oof_probs[te_idx] = pr
            fold_metrics.append(compute_metrics(y_ott_dec[te_idx], p, pr))

        macro_f1s = [m["macro_f1"] for m in fold_metrics]
        precs = [m["class_1"]["precision"] for m in fold_metrics]
        recs = [m["class_1"]["recall"] for m in fold_metrics]
        f1s = [m["class_1"]["f1"] for m in fold_metrics]
        aucs = [m["roc_auc"] for m in fold_metrics if m["roc_auc"] is not None]

        mean_mf1 = float(np.mean(macro_f1s))
        dec_results[m_name] = {
            "mean_macro_f1": mean_mf1,
            "std_macro_f1": float(np.std(macro_f1s)),
            "precision_mean": float(np.mean(precs)),
            "precision_std": float(np.std(precs)),
            "recall_mean": float(np.mean(recs)),
            "recall_std": float(np.std(recs)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s)),
            "roc_auc_mean": float(np.mean(aucs)),
            "roc_auc_std": float(np.std(aucs)),
            "oof_metrics": compute_metrics(y_ott_dec, oof_preds, oof_probs),
        }
        print(f"  {m_name:<25} | CV Macro F1: {mean_mf1:.4f} ± {np.std(macro_f1s):.4f} | ROC-AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

        if mean_mf1 > best_ppl_dec_f1:
            best_ppl_dec_f1 = mean_mf1
            best_ppl_dec_name = m_name

    # Save best perplexity-augmented deception model fitted on full Ott dataset
    final_dec_pipe = dec_ppl_builders[best_ppl_dec_name][0]()
    final_dec_pipe.fit(ott_df[INPUT_COLS], y_ott_dec)
    dec_save_path = MODELS_DIR / "deception_best_ppl_v2.joblib"
    joblib.dump(final_dec_pipe, dec_save_path)
    print(f"Best *_ppl_* Deception Model: '{best_ppl_dec_name}' (5-fold CV Macro F1 = {best_ppl_dec_f1:.4f})")
    print(f"Saved best deception *_ppl_v2 model to: {dec_save_path}")

    # Deception Comparison Table vs v2 Baselines
    print("\n--- Deception 5-Fold CV Comparison (v2 Baselines vs *_ppl_* Models) ---")
    dec_table_rows = []
    for base_m in ["stylometric_lr", "tfidf_lr", "tfidf_svc"]:
        bm = v2_baseline_json["deception"]["models"][base_m]
        dec_table_rows.append({
            "Model": f"{base_m} (v2 base)",
            "Macro F1 (Mean ± Std)": f"{bm['mean_macro_f1']:.4f} ± {bm['std_macro_f1']:.4f}",
            "ROC-AUC (Mean)": f"{bm['roc_auc_mean']:.4f}",
        })
    for pm, dm in dec_results.items():
        dec_table_rows.append({
            "Model": pm,
            "Macro F1 (Mean ± Std)": f"{dm['mean_macro_f1']:.4f} ± {dm['std_macro_f1']:.4f}",
            "ROC-AUC (Mean)": f"{dm['roc_auc_mean']:.4f}",
        })
    print(pd.DataFrame(dec_table_rows).to_string(index=False))

    # -------------------------------------------------------------------------
    # 4. DETAILED RECALL CHECKS (RAID, Synthetic Hotel AI, Ott)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[4] DETAILED RECALL CHECKS: RAID TEST, SYNTHETIC HOTEL AI & OTT")
    print("=" * 80)

    raid_rows = []
    for m in ["stylometric_lr", "tfidf_lr", "tfidf_svc", "stylometric_plus_ppl_lr", "tfidf_plus_ppl_lr", "tfidf_plus_ppl_svc"]:
        r = auth_results[m]["test_raid"]
        raid_rows.append({
            "Model": m,
            "Human Prec": f"{r['class_0']['precision']:.4f}",
            "Human Rec": f"{r['class_0']['recall']:.4f}",
            "Human F1": f"{r['class_0']['f1']:.4f}",
            "AI Prec": f"{r['class_1']['precision']:.4f}",
            "AI Rec": f"{r['class_1']['recall']:.4f}",
            "AI F1": f"{r['class_1']['f1']:.4f}",
            "Macro F1": f"{r['macro_f1']:.4f}",
            "AUC": f"{r['roc_auc']:.4f}",
        })
    print("\nRAID Test Per-Class Breakdown (N=297: Human=95, AI=202):")
    print(pd.DataFrame(raid_rows).to_string(index=False))

    synth_ott_rows = []
    for m in ["stylometric_lr", "tfidf_lr", "tfidf_svc", "stylometric_plus_ppl_lr", "tfidf_plus_ppl_lr", "tfidf_plus_ppl_svc"]:
        sc = synth_ott_checks[m]["synthetic_hotel_ai"]
        oc = synth_ott_checks[m]["ott_held_out"]
        synth_ott_rows.append({
            "Model": m,
            "Synth All AI%": f"{sc['overall']['predicted_ai_pct']:.2f}%",
            "Synth Pos%": f"{sc['positive']['predicted_ai_pct']:.2f}%",
            "Synth Neg%": f"{sc['negative']['predicted_ai_pct']:.2f}%",
            "Synth Mean/Med P(AI)": f"{sc['overall']['mean_prob_ai']:.4f} / {sc['overall']['median_prob_ai']:.4f}",
            "Ott All AI%": f"{oc['overall']['predicted_ai_pct']:.2f}%",
            "Ott Genuine%": f"{oc['truthful_genuine']['predicted_ai_pct']:.2f}%",
            "Ott Decep%": f"{oc['deceptive']['predicted_ai_pct']:.2f}%",
        })
    print("\nSynthetic Hotel AI Recall (N=200) & Ott Held-Out AI% (N=1,596):")
    print(pd.DataFrame(synth_ott_rows).to_string(index=False))

    # -------------------------------------------------------------------------
    # 5. BOTH CROSS-DATASET DIRECTIONS FOR v2
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[5] BOTH CROSS-DATASET DIRECTIONS (Cleaned Text + token_pattern=r'(?u)\\b\\w+\\b')")
    print("=" * 80)

    train_sal_only = train_main[train_main["source_dataset"] == "salminen"].reset_index(drop=True)
    y_train_sal = (train_sal_only["authorship_label"] == "ai").astype(int).values

    train_raid_only = train_main[train_main["source_dataset"] == "raid"].reset_index(drop=True)
    y_train_raid = (train_raid_only["authorship_label"] == "ai").astype(int).values

    cross_builders = {
        "tfidf_lr": (lambda: build_v2_baseline_models(max_features=10000)["tfidf_lr"](), False),
        "tfidf_svc": (lambda: build_v2_baseline_models(max_features=10000)["tfidf_svc"](), False),
        "tfidf_plus_ppl_lr": (lambda: build_tfidf_plus_ppl_lr(max_features=10000), True),
        "tfidf_plus_ppl_svc": (lambda: build_tfidf_plus_ppl_svc(max_features=10000), True),
    }

    cross_results = {"salminen_to_raid": {}, "raid_to_salminen": {}}
    cross_rows = []

    for m_name, (fn, is_ppl) in cross_builders.items():
        # Direction 1: Salminen train -> RAID test
        p1 = fn()
        p1.fit(train_sal_only[INPUT_COLS] if is_ppl else train_sal_only["text_clean"], y_train_sal)
        X_te1 = test_raid[INPUT_COLS] if is_ppl else test_raid["text_clean"]
        pred1, prob1 = p1.predict(X_te1), p1.predict_proba(X_te1)[:, 1]
        m1 = compute_metrics(y_test_raid, pred1, prob1)
        cross_results["salminen_to_raid"][m_name] = m1
        cross_rows.append({
            "Direction": "Salminen -> RAID",
            "Model": m_name,
            "Macro F1": f"{m1['macro_f1']:.4f}",
            "Human Rec": f"{m1['class_0']['recall']:.4f}",
            "AI Rec": f"{m1['class_1']['recall']:.4f}",
            "ROC-AUC": f"{m1['roc_auc']:.4f}",
        })

        # Direction 2: RAID train -> Salminen test
        p2 = fn()
        p2.fit(train_raid_only[INPUT_COLS] if is_ppl else train_raid_only["text_clean"], y_train_raid)
        X_te2 = test_sal[INPUT_COLS] if is_ppl else test_sal["text_clean"]
        pred2, prob2 = p2.predict(X_te2), p2.predict_proba(X_te2)[:, 1]
        m2 = compute_metrics(y_test_sal, pred2, prob2)
        cross_results["raid_to_salminen"][m_name] = m2
        cross_rows.append({
            "Direction": "RAID -> Salminen",
            "Model": m_name,
            "Macro F1": f"{m2['macro_f1']:.4f}",
            "Human Rec": f"{m2['class_0']['recall']:.4f}",
            "AI Rec": f"{m2['class_1']['recall']:.4f}",
            "ROC-AUC": f"{m2['roc_auc']:.4f}",
        })

    print(pd.DataFrame(cross_rows).to_string(index=False))

    # -------------------------------------------------------------------------
    # 6. SKEPTIC STEP: CHEAPEST ABLATION & COLLINEARITY CHECK
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[6] SKEPTIC STEP: FEATURE ABLATION & COLLINEARITY AUDIT")
    print("=" * 80)

    # Check correlation between mean_log_prob, perplexity, and std_log_prob on train_main
    r_mlp_ppl, _ = pearsonr(train_main["mean_log_prob"], train_main["perplexity"])
    rho_mlp_ppl, _ = spearmanr(train_main["mean_log_prob"], train_main["perplexity"])
    r_mlp_std, _ = pearsonr(train_main["mean_log_prob"], train_main["std_log_prob"])
    print(f"Train collinearity checks:")
    print(f"  mean_log_prob vs perplexity:   Pearson r={r_mlp_ppl:+.4f}, Spearman rho={rho_mlp_ppl:+.4f} (exact monotone exp(-x) inverse!)")
    print(f"  mean_log_prob vs std_log_prob: Pearson r={r_mlp_std:+.4f}")
    print(f"  perplexity skew (train): min={train_main['perplexity'].min():.2f}, median={train_main['perplexity'].median():.2f}, "
          f"99th={np.percentile(train_main['perplexity'], 99):.2f}, max={train_main['perplexity'].max():.2f}")

    # Ablation: stylometric + single feature vs all 3
    ablation_variants = {
        "stylometric_only": [],
        "stylo + mean_log_prob": ["mean_log_prob"],
        "stylo + perplexity": ["perplexity"],
        "stylo + std_log_prob": ["std_log_prob"],
        "stylo + all 3 (stylometric_plus_ppl_lr)": PPL_COLS,
    }
    ablation_results = {}
    ablation_rows = []
    for ab_name, cols in ablation_variants.items():
        if not cols:
            pipe = Pipeline([
                ("style", StylometricExtractor()),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
            ])
            pipe.fit(train_main["text_clean"], y_train)
            val_f1 = f1_score(y_val, pipe.predict(val_main["text_clean"]), average="macro")
            sal_f1 = f1_score(y_test_sal, pipe.predict(test_sal["text_clean"]), average="macro")
            raid_f1 = f1_score(y_test_raid, pipe.predict(test_raid["text_clean"]), average="macro")
            synth_ai_pct = float((pipe.predict(synth_df["text_clean"]) == 1).mean() * 100.0)
        else:
            pipe = build_stylometric_plus_ppl_lr(ppl_cols=cols)
            req_cols = ["text_clean"] + cols
            pipe.fit(train_main[req_cols], y_train)
            val_f1 = f1_score(y_val, pipe.predict(val_main[req_cols]), average="macro")
            sal_f1 = f1_score(y_test_sal, pipe.predict(test_sal[req_cols]), average="macro")
            raid_f1 = f1_score(y_test_raid, pipe.predict(test_raid[req_cols]), average="macro")
            synth_ai_pct = float((pipe.predict(synth_df[req_cols]) == 1).mean() * 100.0)

        ablation_results[ab_name] = {
            "val_macro_f1": float(val_f1),
            "salminen_test_macro_f1": float(sal_f1),
            "raid_test_macro_f1": float(raid_f1),
            "synthetic_ai_pct": synth_ai_pct,
        }
        ablation_rows.append({
            "Ablation Variant": ab_name,
            "Val Macro F1": f"{val_f1:.4f}",
            "Salminen Test F1": f"{sal_f1:.4f}",
            "RAID Test F1": f"{raid_f1:.4f}",
            "Synth Hotel AI%": f"{synth_ai_pct:.2f}%",
        })

    print("\nSingle-Feature Perplexity Ablation (Authorship LogisticRegression):")
    print(pd.DataFrame(ablation_rows).to_string(index=False))

    # Print dense weights for stylometric_plus_ppl_lr
    print("\nDense Feature Coefficients in stylometric_plus_ppl_lr:")
    for feat_name, coef_val in auth_results["stylometric_plus_ppl_lr"]["features"]["dense_weights"].items():
        print(f"  {feat_name:<22}: {coef_val:+.4f}")

    # -------------------------------------------------------------------------
    # Save Report JSON
    # -------------------------------------------------------------------------
    full_report = {
        "timestamp": datetime.now().isoformat(),
        "version": "perplexity_augmented_v2",
        "dataset_verification": {
            "train_rows": len(train_df),
            "train_main_rows": len(train_main),
            "val_rows": len(val_df),
            "val_main_rows": len(val_main),
            "test_rows": len(test_df),
            "test_salminen_rows": len(test_sal),
            "test_raid_rows": len(test_raid),
            "ott_rows": len(ott_df),
            "synthetic_hotel_ai_rows": len(synth_df),
            "missing_nans_after_merge": 0,
        },
        "authorship": {
            "best_ppl_model": best_ppl_auth_name,
            "selection_criterion": "val.csv macro_f1",
            "saved_model_path": str(auth_save_path),
            "models": auth_results,
            "ci_comparisons": ci_comparisons,
            "synthetic_and_ott_checks": synth_ott_checks,
            "cross_dataset": cross_results,
        },
        "deception": {
            "best_ppl_model": best_ppl_dec_name,
            "saved_model_path": str(dec_save_path),
            "tfidf_max_features": 5000,
            "models": dec_results,
        },
        "skeptic_audit": {
            "three_failure_modes": [
                "1. Raw perplexity extreme right-tail skew and collinearity with mean_log_prob (perplexity = exp(-mean_log_prob)): extreme outliers distort StandardScaler and linear weights unless mean_log_prob carries the log-scaled signal.",
                "2. Length/truncation confounding (max_length=256): shorter reviews exhibit higher perplexity variance and different token counts across datasets (Salminen vs Ott vs RAID).",
                "3. Small RAID test sample (N=297, 95 human / 202 AI) & domain shift on synthetic_hotel_ai (mean PPL 44.75 vs RAID AI 24.76): wide CIs on RAID and low synthetic hotel recall limit cross-domain generalization claims.",
            ],
            "collinearity": {
                "mean_log_prob_vs_perplexity_pearson": float(r_mlp_ppl),
                "mean_log_prob_vs_perplexity_spearman": float(rho_mlp_ppl),
                "mean_log_prob_vs_std_log_prob_pearson": float(r_mlp_std),
                "train_perplexity_min": float(train_main["perplexity"].min()),
                "train_perplexity_median": float(train_main["perplexity"].median()),
                "train_perplexity_99th": float(np.percentile(train_main["perplexity"], 99)),
                "train_perplexity_max": float(train_main["perplexity"].max()),
            },
            "single_feature_ablation": ablation_results,
        },
    }

    REPORT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    print("\n" + "=" * 80)
    print(f"Saved full report to: {REPORT_OUTPUT_PATH.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()

