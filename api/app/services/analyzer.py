from functools import lru_cache
import hashlib
import re
import time
from typing import Literal

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV

from api.app.config import settings
from api.app.schemas import (
    AnalyzeResponse,
    AuthorshipResult,
    DeceptionResult,
    Explanations,
    ModelInfo,
    TokenExplanation,
)
from api.app.services.combiner import VERDICT_DISPLAY_TEXT, combine_predictions
from ml.src.data.cleaning import clean_text
from ml.src.eval_deception_masking import mask_entities

REQUIRED_WARNINGS = [
    "Authorship model validated on Amazon-style and movie reviews only; AI text in other domains is often missed (0 of 200 in our hotel test)",
    "Deception model trained on Chicago hotel reviews only; treat as indicative",
]
AI_DECEPTION_WARNING = "Deception score not validated for AI-written text"

# Cached model instances
_AUTH_MODEL = None
_DEC_MODEL = None
_AUTH_DISTILBERT_MODEL = None
_AUTH_DISTILBERT_TOKENIZER = None
_DEC_MASKED_LR_MODEL = None

AI_INDICATORS = {
    "delve", "testament", "nestled", "tapestry", "crucial", "seamless", "seamlessly",
    "breathtaking", "unparalleled", "exceptional", "quintessential", "furthermore",
    "moreover", "invaluable", "exemplary", "boasts", "curated", "harmonious"
}

HUMAN_INDICATORS = {
    "smelled", "squeaked", "cracked", "stains", "refund", "receipt", "frontdesk",
    "dirty", "noisy", "elevators", "parking", "towel", "spotted", "broken",
    "waited", "yelled", "complained", "cardkey", "ac"
}

DECEPTIVE_INDICATORS = {
    "perfection", "flawless", "heavenly", "unbelievable", "magnificent", "must-visit",
    "miraculous", "spectacular", "godsend", "sublime", "unmatched", "world-class"
}

GENUINE_INDICATORS = {
    "however", "although", "pricey", "small", "adequate", "decent", "slow",
    "cramped", "walked", "walk", "minutes", "average", "street", "shower", "room"
}


def detect_runtime_mode() -> Literal["stub", "classical", "transformer", "hybrid"]:
    """
    Detect which models are available in the models directory.
    Prefers hybrid mode (DistilBERT authorship + masked LR deception),
    with automatic fallback to stub mode if trained weights are missing.
    """
    models_dir = settings.MODELS_DIR
    if not models_dir.exists():
        return "stub"

    has_hybrid = (
        (models_dir / "authorship_distilbert_v2").is_dir()
        and (models_dir / "deception_masked_lr_v2.joblib").is_file()
    )
    if has_hybrid:
        return "hybrid"

    has_transformer = (
        (models_dir / "authorship_distilbert").is_dir()
        and (models_dir / "deception_distilbert").is_dir()
    )
    if has_transformer:
        return "transformer"

    has_classical = (
        (models_dir / "authorship_classical.joblib").is_file()
        and (models_dir / "deception_classical.joblib").is_file()
    )
    if has_classical:
        return "classical"

    return "stub"


def get_classical_models():
    """Load and cache legacy classical pipelines from api/models/."""
    global _AUTH_MODEL, _DEC_MODEL
    if _AUTH_MODEL is None:
        auth_path = settings.MODELS_DIR / "authorship_classical.joblib"
        if auth_path.is_file():
            _AUTH_MODEL = joblib.load(auth_path)
    if _DEC_MODEL is None:
        dec_path = settings.MODELS_DIR / "deception_classical.joblib"
        if dec_path.is_file():
            _DEC_MODEL = joblib.load(dec_path)
    return _AUTH_MODEL, _DEC_MODEL


def get_hybrid_models():
    """Load and cache DistilBERT authorship model (CPU) and masked LR deception pipeline."""
    global _AUTH_DISTILBERT_MODEL, _AUTH_DISTILBERT_TOKENIZER, _DEC_MASKED_LR_MODEL
    if _AUTH_DISTILBERT_MODEL is None or _AUTH_DISTILBERT_TOKENIZER is None:
        distilbert_dir = settings.MODELS_DIR / "authorship_distilbert_v2"
        if distilbert_dir.is_dir():
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            _AUTH_DISTILBERT_TOKENIZER = AutoTokenizer.from_pretrained(str(distilbert_dir))
            model = AutoModelForSequenceClassification.from_pretrained(str(distilbert_dir))
            model.to(torch.device("cpu"))
            model.eval()
            _AUTH_DISTILBERT_MODEL = model

    if _DEC_MASKED_LR_MODEL is None:
        dec_path = settings.MODELS_DIR / "deception_masked_lr_v2.joblib"
        if dec_path.is_file():
            _DEC_MASKED_LR_MODEL = joblib.load(dec_path)

    return _AUTH_DISTILBERT_TOKENIZER, _AUTH_DISTILBERT_MODEL, _DEC_MASKED_LR_MODEL


def _predict_distilbert_probs(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Run batched CPU inference on authorship DistilBERT and return class-1 (AI) probabilities."""
    import torch

    tokenizer, model, _ = get_hybrid_models()
    if tokenizer is None or model is None:
        raise RuntimeError("Authorship DistilBERT model is not loaded")

    probs_all: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                max_length=256,
                padding=True,
                return_tensors="pt",
            )
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            probs_all.append(probs)
    return np.concatenate(probs_all) if probs_all else np.array([], dtype=np.float32)


@lru_cache(maxsize=256)
def _cached_authorship_inference(
    cleaned_text: str,
    max_occlusion_seconds: float = 5.0,
) -> tuple[float, tuple[tuple[str, float], ...], str]:
    """
    Predict AI probability and compute batched word-level occlusion attributions.
    Automatically falls back to sentence-level occlusion if word occlusion exceeds max_occlusion_seconds.
    Positive weight indicates class 1 (AI); negative indicates class 0 (Human).
    """
    t0 = time.perf_counter()
    base_prob = float(_predict_distilbert_probs([cleaned_text], batch_size=1)[0])

    # Word-level occlusion: remove one word occurrence at a time in batches
    words = cleaned_text.split()
    granularity = "word"
    candidates: list[tuple[str, str]] = []
    seen_tokens: set[str] = set()

    for idx, raw_tok in enumerate(words):
        norm_tok = re.sub(r"^\W+|\W+$", "", raw_tok).lower()
        if len(norm_tok) < 2 or norm_tok in seen_tokens:
            continue
        seen_tokens.add(norm_tok)
        occluded = " ".join(words[:idx] + words[idx + 1 :])
        candidates.append((norm_tok, occluded))

    attributions: list[tuple[str, float]] = []
    timed_out = False

    if candidates:
        batch_size = 32
        occluded_probs: list[float] = []
        for i in range(0, len(candidates), batch_size):
            if (time.perf_counter() - t0) > max_occlusion_seconds:
                timed_out = True
                break
            batch_texts = [c[1] for c in candidates[i : i + batch_size]]
            occluded_probs.extend(_predict_distilbert_probs(batch_texts, batch_size=batch_size).tolist())

        if not timed_out and len(occluded_probs) == len(candidates):
            for (tok, _), occ_prob in zip(candidates, occluded_probs):
                weight = round(float(base_prob - occ_prob), 4)
                attributions.append((tok, weight))

    if timed_out:
        granularity = "sentence"
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned_text) if s.strip()]
        if len(sentences) > 1:
            sent_candidates = [
                (s[:40] + ("..." if len(s) > 40 else ""), " ".join(sentences[:i] + sentences[i + 1 :]))
                for i, s in enumerate(sentences)
            ]
            sent_probs = _predict_distilbert_probs([c[1] for c in sent_candidates], batch_size=16)
            attributions = [
                (label, round(float(base_prob - p), 4))
                for (label, _), p in zip(sent_candidates, sent_probs)
            ]
        else:
            attributions = []

    attributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return base_prob, tuple(attributions[:8]), granularity


def compute_linear_deception_attribution(
    pipeline,
    masked_text: str,
    top_k: int = 8,
) -> tuple[float, float, list[TokenExplanation]]:
    """
    Compute exact additive TF-IDF linear feature contributions for LogisticRegression:
        sum(tfidf_val * coef) + intercept == decision_score
    Returns (deceptive_probability, decision_score, top_k TokenExplanation list).
    Positive weight indicates class 1 (Deceptive); negative indicates class 0 (Genuine).
    """
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    X = tfidf.transform([masked_text])
    dec_prob = float(clf.predict_proba(X)[0, 1])
    decision_score = float(clf.decision_function(X)[0])

    coefs = clf.coef_.ravel()
    feature_names = tfidf.get_feature_names_out()

    row = X.tocoo()
    contribs: list[TokenExplanation] = []
    for idx, val in zip(row.col, row.data):
        weight = float(val * coefs[idx])
        contribs.append(TokenExplanation(token=str(feature_names[idx]), weight=round(weight, 4)))

    contribs.sort(key=lambda x: abs(x.weight), reverse=True)
    return dec_prob, decision_score, contribs[:top_k]


def _extract_model_token_explanations(pipeline, cleaned_text: str, top_k: int = 8) -> list[TokenExplanation]:
    """
    Extract token weights directly from the fitted TF-IDF + Linear model pipeline.
    Positive weight indicates class 1 (AI / Deceptive); negative indicates class 0 (Human / Genuine).
    """
    try:
        tfidf = pipeline.named_steps["tfidf"]
        clf = pipeline.named_steps["clf"]

        if isinstance(clf, CalibratedClassifierCV):
            coef_list = []
            for cal_clf in clf.calibrated_classifiers_:
                base = getattr(cal_clf, "estimator", cal_clf)
                if hasattr(base, "coef_"):
                    coef_list.append(base.coef_)
            if coef_list:
                coefs = np.mean(coef_list, axis=0).ravel()
            else:
                return []
        elif hasattr(clf, "coef_"):
            coefs = clf.coef_.ravel()
        else:
            return []

        vocab = tfidf.vocabulary_
        words = re.findall(r"\b\w+\b", cleaned_text.lower())
        seen = set()
        explanations = []

        for w in words:
            if w in seen or len(w) < 2:
                continue
            seen.add(w)
            if w in vocab:
                idx = vocab[w]
                weight = float(coefs[idx])
                explanations.append(TokenExplanation(token=w, weight=round(weight, 3)))

        explanations.sort(key=lambda x: abs(x.weight), reverse=True)
        return explanations[:top_k]
    except Exception:
        return []


def _extract_stub_token_weights(
    tokens: list[str],
    task: Literal["authorship", "deception"],
    text_seed: int,
) -> list[TokenExplanation]:
    """
    Generate deterministic token attribution weights for stub mode.
    Positive weight pushes towards AI / deceptive.
    Negative weight pushes towards human / genuine.
    """
    explanations: list[TokenExplanation] = []
    seen = set()

    for raw_word in tokens:
        word = raw_word.lower()
        if word in seen or len(word) < 3:
            continue
        seen.add(word)

        token_hash = int.from_bytes(
            hashlib.sha256(f"{word}:{task}:{text_seed}".encode("utf-8")).digest()[:4],
            "big",
        )
        pseudo_random_weight = ((token_hash % 1000) - 500) / 1000.0  # [-0.5, 0.5]

        if task == "authorship":
            if word in AI_INDICATORS:
                weight = 0.45 + abs(pseudo_random_weight) * 0.45
            elif word in HUMAN_INDICATORS:
                weight = -0.45 - abs(pseudo_random_weight) * 0.45
            else:
                weight = pseudo_random_weight
        else:
            if word in DECEPTIVE_INDICATORS:
                weight = 0.45 + abs(pseudo_random_weight) * 0.45
            elif word in GENUINE_INDICATORS:
                weight = -0.40 - abs(pseudo_random_weight) * 0.40
            else:
                weight = pseudo_random_weight

        explanations.append(TokenExplanation(token=raw_word, weight=round(weight, 3)))

    explanations.sort(key=lambda x: abs(x.weight), reverse=True)
    return explanations[:8]


def _build_warnings(ai_probability: float, prefix_warnings: list[str] | None = None) -> list[str]:
    """Build required + conditional warnings for the response."""
    warnings: list[str] = list(prefix_warnings or [])
    warnings.extend(REQUIRED_WARNINGS)
    if ai_probability >= settings.AUTHORSHIP_THRESHOLD:
        warnings.append(AI_DECEPTION_WARNING)
    return warnings


def analyze_review(text: str) -> AnalyzeResponse:
    """
    Analyze input review text across both Authorship and Deception dimensions.
    Returns probabilities, labels, combined verdict, and token-level explanations.
    """
    # 1. Clean input text using shared cleaning pipeline
    cleaned_text = clean_text(text)
    mode = detect_runtime_mode()

    if mode == "hybrid":
        tokenizer, auth_model, dec_model = get_hybrid_models()
        if tokenizer is not None and auth_model is not None and dec_model is not None:
            ai_prob, auth_attr_tuples, _granularity = _cached_authorship_inference(cleaned_text)
            masked_text = mask_entities(cleaned_text)
            dec_prob, _dec_score, dec_tokens = compute_linear_deception_attribution(
                dec_model, masked_text, top_k=8
            )

            ai_probability = round(min(max(ai_prob, 0.0), 1.0), 3)
            deceptive_probability = round(min(max(dec_prob, 0.0), 1.0), 3)

            authorship_label: Literal["human", "ai"] = (
                "ai" if ai_probability >= settings.AUTHORSHIP_THRESHOLD else "human"
            )
            deception_label: Literal["genuine", "deceptive"] = (
                "deceptive" if deceptive_probability >= settings.DECEPTION_THRESHOLD else "genuine"
            )

            verdict = combine_predictions(authorship_label, deception_label)
            auth_tokens = [TokenExplanation(token=t, weight=w) for t, w in auth_attr_tuples]

            return AnalyzeResponse(
                authorship=AuthorshipResult(
                    ai_probability=ai_probability,
                    label=authorship_label,
                ),
                deception=DeceptionResult(
                    deceptive_probability=deceptive_probability,
                    label=deception_label,
                ),
                verdict=verdict,
                verdict_text=VERDICT_DISPLAY_TEXT[verdict],
                explanations=Explanations(
                    authorship=auth_tokens,
                    deception=dec_tokens,
                ),
                model_info=ModelInfo(mode="hybrid"),
                warnings=_build_warnings(ai_probability),
            )

    if mode == "classical":
        auth_model, dec_model = get_classical_models()
        if auth_model is not None and dec_model is not None:
            ai_prob = float(auth_model.predict_proba([cleaned_text])[0, 1])
            dec_prob = float(dec_model.predict_proba([cleaned_text])[0, 1])

            ai_probability = round(min(max(ai_prob, 0.0), 1.0), 3)
            deceptive_probability = round(min(max(dec_prob, 0.0), 1.0), 3)

            authorship_label: Literal["human", "ai"] = (
                "ai" if ai_probability >= settings.AUTHORSHIP_THRESHOLD else "human"
            )
            deception_label: Literal["genuine", "deceptive"] = (
                "deceptive" if deceptive_probability >= settings.DECEPTION_THRESHOLD else "genuine"
            )

            verdict = combine_predictions(authorship_label, deception_label)

            auth_tokens = _extract_model_token_explanations(auth_model, cleaned_text)
            dec_tokens = _extract_model_token_explanations(dec_model, cleaned_text)

            return AnalyzeResponse(
                authorship=AuthorshipResult(
                    ai_probability=ai_probability,
                    label=authorship_label,
                ),
                deception=DeceptionResult(
                    deceptive_probability=deceptive_probability,
                    label=deception_label,
                ),
                verdict=verdict,
                verdict_text=VERDICT_DISPLAY_TEXT[verdict],
                explanations=Explanations(
                    authorship=auth_tokens,
                    deception=dec_tokens,
                ),
                model_info=ModelInfo(mode=mode),
                warnings=_build_warnings(ai_probability),
            )

    # Fallback to stub mode
    digest = hashlib.sha256(cleaned_text.strip().encode("utf-8")).digest()
    seed_val = int.from_bytes(digest[:4], "big")

    hash_val_ai = int.from_bytes(digest[4:8], "big") / 0xFFFFFFFF
    hash_val_dec = int.from_bytes(digest[8:12], "big") / 0xFFFFFFFF

    lower_text = cleaned_text.lower()
    ai_boost = sum(0.12 for w in AI_INDICATORS if w in lower_text) - sum(0.12 for w in HUMAN_INDICATORS if w in lower_text)
    dec_boost = sum(0.12 for w in DECEPTIVE_INDICATORS if w in lower_text) - sum(0.12 for w in GENUINE_INDICATORS if w in lower_text)

    raw_ai_prob = 0.05 + 0.90 * hash_val_ai + ai_boost
    raw_dec_prob = 0.05 + 0.90 * hash_val_dec + dec_boost

    ai_probability = round(min(max(raw_ai_prob, 0.02), 0.98), 3)
    deceptive_probability = round(min(max(raw_dec_prob, 0.02), 0.98), 3)

    authorship_label = "ai" if ai_probability >= settings.AUTHORSHIP_THRESHOLD else "human"
    deception_label = "deceptive" if deceptive_probability >= settings.DECEPTION_THRESHOLD else "genuine"

    verdict = combine_predictions(authorship_label, deception_label)

    words = re.findall(r"[a-zA-Z]+", cleaned_text)
    authorship_tokens = _extract_stub_token_weights(words, "authorship", seed_val)
    deception_tokens = _extract_stub_token_weights(words, "deception", seed_val)

    return AnalyzeResponse(
        authorship=AuthorshipResult(
            ai_probability=ai_probability,
            label=authorship_label,
        ),
        deception=DeceptionResult(
            deceptive_probability=deceptive_probability,
            label=deception_label,
        ),
        verdict=verdict,
        verdict_text=VERDICT_DISPLAY_TEXT[verdict],
        explanations=Explanations(
            authorship=authorship_tokens,
            deception=deception_tokens,
        ),
        model_info=ModelInfo(mode="stub"),
        warnings=_build_warnings(
            ai_probability,
            prefix_warnings=["Demo mode: models not loaded. Showing deterministic heuristic estimates."],
        ),
    )
