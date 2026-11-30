"""Train and save name-masked classical deception models on all 1,596 Ott rows.

Saves:
- api/models/deception_masked_svc_v2.joblib
- api/models/deception_masked_lr_v2.joblib
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.src.data.cleaning import clean_text
from ml.src.eval_deception_masking import mask_entities

DATA_PATH = REPO_ROOT / "data" / "processed" / "ott_deception_5fold.csv"
MODELS_DIR = REPO_ROOT / "api" / "models"
SEED = 42
TOKEN_PATTERN = r"(?u)\b\w+\b"


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
        min_df=2,
        token_pattern=TOKEN_PATTERN,
    )


def verify_lr_attribution(pipe: Pipeline, sample_texts: list[str]) -> None:
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    assert clf.classes_.tolist() == [0, 1], f"Unexpected classes: {clf.classes_}"

    coefs = clf.coef_.ravel()
    intercept = float(clf.intercept_[0])

    max_err = 0.0
    for txt in sample_texts:
        masked = mask_entities(clean_text(txt))
        X = vec.transform([masked])
        row = X.tocoo()
        contributions = sum(float(val) * float(coefs[col]) for col, val in zip(row.col, row.data))
        reconstructed_logit = contributions + intercept
        model_logit = float(pipe.decision_function([masked])[0])
        err = abs(reconstructed_logit - model_logit)
        max_err = max(max_err, err)
        assert err < 1e-5, f"Attribution mismatch: {reconstructed_logit} vs {model_logit}"

        prob_from_logit = float(1.0 / (1.0 + np.exp(-reconstructed_logit)))
        model_prob = float(pipe.predict_proba([masked])[0, 1])
        assert abs(prob_from_logit - model_prob) < 1e-5, f"Prob mismatch: {prob_from_logit} vs {model_prob}"

    print(f"Verified deception_masked_lr_v2 exact attribution parity: max |sum(c_i*x_i)+b - decision_function| = {max_err:.2e} (< 1e-5)")


def verify_svc_averaged_margin(pipe: Pipeline, sample_texts: list[str]) -> None:
    vec = pipe.named_steps["tfidf"]
    cal = pipe.named_steps["clf"]
    assert cal.classes_.tolist() == [0, 1], f"Unexpected classes: {cal.classes_}"

    base_coefs = np.mean([c.estimator.coef_.ravel() for c in cal.calibrated_classifiers_], axis=0)
    base_intercept = float(np.mean([c.estimator.intercept_[0] for c in cal.calibrated_classifiers_]))

    max_err = 0.0
    for txt in sample_texts:
        masked = mask_entities(clean_text(txt))
        X = vec.transform([masked])
        row = X.tocoo()
        contributions = sum(float(val) * float(base_coefs[col]) for col, val in zip(row.col, row.data))
        avg_margin = contributions + base_intercept
        direct_avg = float(np.mean([c.estimator.decision_function(X)[0] for c in cal.calibrated_classifiers_]))
        err = abs(avg_margin - direct_avg)
        max_err = max(max_err, err)
        assert err < 1e-5, f"Averaged SVC margin mismatch: {avg_margin} vs {direct_avg}"

    print(f"Verified deception_masked_svc_v2 averaged base margin parity: max error = {max_err:.2e} (< 1e-5)")
    print("Note: CalibratedClassifierCV applies per-fold Platt scaling (a_k * f_k + b_k) before averaging probabilities,")
    print("whereas LogisticRegression (deception_masked_lr_v2) maps sum(token_contrib) + intercept directly via sigmoid to predict_proba.")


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

    # Sign convention check: positive coefficient pushes toward deceptive (class 1)
    vocab = lr_pipe.named_steps["tfidf"].vocabulary_
    coefs = lr_pipe.named_steps["clf"].coef_.ravel()
    top_pos = sorted(((tok, float(coefs[idx])) for tok, idx in vocab.items()), key=lambda x: x[1], reverse=True)[:5]
    top_neg = sorted(((tok, float(coefs[idx])) for tok, idx in vocab.items()), key=lambda x: x[1])[:5]
    print("Sign convention check -> Top +deceptive:", [(t, round(w, 3)) for t, w in top_pos])
    print("Sign convention check -> Top -genuine  :", [(t, round(w, 3)) for t, w in top_neg])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    svc_path = MODELS_DIR / "deception_masked_svc_v2.joblib"
    lr_path = MODELS_DIR / "deception_masked_lr_v2.joblib"
    joblib.dump(svc_pipe, svc_path)
    joblib.dump(lr_pipe, lr_path)
    print(f"Saved: {svc_path}")
    print(f"Saved: {lr_path}")


if __name__ == "__main__":
    main()

