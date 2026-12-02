from collections import defaultdict
from functools import lru_cache
import hashlib
import re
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

REQUIRED_WARNINGS = [
    "Authorship model validated on Amazon-style and movie reviews only; AI text in other domains is often missed (0 of 200 in our hotel test)",
    "Deception model trained on Chicago hotel reviews only; treat as indicative",
]
AI_DECEPTION_WARNING = "Deception score not validated for AI-written text"

# Exact 30-term entity list from ml/src/eval_deception_masking.py
ENTITY_TERMS = [
    "hard rock",
    "magnificent mile",
    "michigan ave",
    "michigan avenue",
    "palmer house",
    "homewood suites",
    "chicago",
    "hilton",
    "hyatt",
    "omni",
    "priceline",
    "expedia",
    "tripadvisor",
    "sofitel",
    "intercontinental",
    "affinia",
    "allegro",
    "amalfi",
    "ambassador",
    "conrad",
    "fairmont",
    "hardrock",
    "homewood",
    "james",
    "knickerbocker",
    "monaco",
    "palmer",
    "sheraton",
    "swissotel",
    "talbott",
]
_ENTITY_REGEX = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in sorted(ENTITY_TERMS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_WORD_TOKEN_REGEX = re.compile(r"(?u)\b\w+\b")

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


def mask_entities_with_spans(cleaned_text: str) -> tuple[str, list[tuple[str, int, int]]]:
    """
    Replace matched entity terms with '[ENTITY]' while mapping every word token
    in the masked text back to its exact non-overlapping (start, end) span in cleaned_text.
    """
    masked_parts: list[str] = []
    token_spans: list[tuple[str, int, int]] = []
    pos = 0

    for m in _ENTITY_REGEX.finditer(cleaned_text):
        seg = cleaned_text[pos : m.start()]
        masked_parts.append(seg)
        for tm in _WORD_TOKEN_REGEX.finditer(seg):
            token_spans.append((tm.group(0).lower(), pos + tm.start(), pos + tm.end()))
        masked_parts.append("[ENTITY]")
        token_spans.append(("entity", m.start(), m.end()))
        pos = m.end()

    tail = cleaned_text[pos:]
    masked_parts.append(tail)
    for tm in _WORD_TOKEN_REGEX.finditer(tail):
        token_spans.append((tm.group(0).lower(), pos + tm.start(), pos + tm.end()))

    return "".join(masked_parts), token_spans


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
) -> tuple[float, tuple[tuple[str, float, int, int], ...], str]:
    """
    Predict AI probability and compute non-overlapping DistilBERT occlusion attributions
    with exact character offsets into cleaned_text:
    - len(words) > 60: sentence-level occlusion directly.
    - len(words) <= 60: word-level occlusion directly.
    Positive weight indicates class 1 (AI); negative indicates class 0 (Human).
    """
    base_prob = float(_predict_distilbert_probs([cleaned_text], batch_size=1)[0])
    words = cleaned_text.split()
    attributions: list[tuple[str, float, int, int]] = []

    if len(words) > 60:
        granularity = "sentence"
        sent_spans: list[tuple[int, int]] = []
        for m in re.finditer(r"[^.!?]+(?:[.!?]+|$)", cleaned_text):
            s, e = m.start(), m.end()
            while s < e and cleaned_text[s].isspace():
                s += 1
            while e > s and cleaned_text[e - 1].isspace():
                e -= 1
            if e > s:
                sent_spans.append((s, e))

        if len(sent_spans) > 1:
            sent_candidates = [
                (
                    s,
                    e,
                    cleaned_text[s:e],
                    (cleaned_text[:s] + " " + cleaned_text[e:]).strip(),
                )
                for s, e in sent_spans
            ]
            sent_probs = _predict_distilbert_probs([c[3] for c in sent_candidates], batch_size=16)
            for (s, e, span_text, _), occ_prob in zip(sent_candidates, sent_probs):
                attributions.append((span_text, round(float(base_prob - occ_prob), 4), s, e))
    else:
        granularity = "word"
        candidates: list[tuple[int, int, str, str]] = []
        seen_tokens: set[str] = set()
        for m in re.finditer(r"\S+", cleaned_text):
            s, e = m.start(), m.end()
            while s < e and not cleaned_text[s].isalnum():
                s += 1
            while e > s and not cleaned_text[e - 1].isalnum():
                e -= 1
            if e - s < 2:
                continue
            span_text = cleaned_text[s:e]
            norm_tok = span_text.lower()
            if norm_tok in seen_tokens:
                continue
            seen_tokens.add(norm_tok)
            occluded = (cleaned_text[: m.start()] + " " + cleaned_text[m.end() :]).strip()
            candidates.append((s, e, span_text, occluded))

        if candidates:
            occluded_probs = _predict_distilbert_probs(
                [c[3] for c in candidates], batch_size=32
            )
            for (s, e, span_text, _), occ_prob in zip(candidates, occluded_probs):
                weight = round(float(base_prob - occ_prob), 4)
                attributions.append((span_text, weight, s, e))

    attributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return base_prob, tuple(attributions[:12]), granularity


def compute_linear_deception_attribution(
    pipeline,
    cleaned_text: str,
) -> tuple[float, float, list[TokenExplanation]]:
    """
    Compute exact additive TF-IDF linear feature contributions mapped back to
    non-overlapping word spans in cleaned_text (equally splitting n-gram
    contributions across constituent words), preserving total decision-score parity:
        sum(span.weight for span in explanations) + intercept == decision_score
    Positive weight indicates class 1 (Deceptive); negative indicates class 0 (Genuine).
    """
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    masked_text, token_spans = mask_entities_with_spans(cleaned_text)
    X = tfidf.transform([masked_text])
    dec_prob = float(clf.predict_proba(X)[0, 1])
    decision_score = float(clf.decision_function(X)[0])

    coefs = clf.coef_.ravel()
    feature_names = tfidf.get_feature_names_out()

    # Map every unigram & bigram feature string to its token index occurrences
    feature_occurrences: dict[str, list[tuple[int, ...]]] = defaultdict(list)
    for i, (tok, _, _) in enumerate(token_spans):
        feature_occurrences[tok].append((i,))
        if i + 1 < len(token_spans):
            bigram = f"{tok} {token_spans[i + 1][0]}"
            feature_occurrences[bigram].append((i, i + 1))

    word_weights = np.zeros(len(token_spans), dtype=np.float64)
    row = X.tocoo()
    for idx, val in zip(row.col, row.data):
        feat = str(feature_names[idx])
        feat_contrib = float(val * coefs[idx])
        occs = feature_occurrences.get(feat)
        if not occs:
            continue
        per_occ = feat_contrib / len(occs)
        for tok_indices in occs:
            per_tok = per_occ / len(tok_indices)
            for ti in tok_indices:
                word_weights[ti] += per_tok

    explanations: list[TokenExplanation] = []
    for i, (_, s, e) in enumerate(token_spans):
        w = float(word_weights[i])
        if w != 0.0:
            explanations.append(
                TokenExplanation(
                    token=cleaned_text[s:e],
                    weight=round(w, 8),
                    start=s,
                    end=e,
                )
            )

    explanations.sort(key=lambda x: abs(x.weight), reverse=True)
    return dec_prob, decision_score, explanations


def _extract_model_token_explanations(pipeline, cleaned_text: str, top_k: int = 8) -> list[TokenExplanation]:
    """
    Extract token weights directly from a legacy TF-IDF + Linear model pipeline
    with non-overlapping character offsets into cleaned_text.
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
        seen = set()
        explanations = []

        for m in _WORD_TOKEN_REGEX.finditer(cleaned_text):
            w = m.group(0).lower()
            if w in seen or len(w) < 2:
                continue
            seen.add(w)
            if w in vocab:
                idx = vocab[w]
                weight = float(coefs[idx])
                explanations.append(
                    TokenExplanation(
                        token=cleaned_text[m.start() : m.end()],
                        weight=round(weight, 4),
                        start=m.start(),
                        end=m.end(),
                    )
                )

        explanations.sort(key=lambda x: abs(x.weight), reverse=True)
        return explanations[:top_k]
    except Exception:
        return []


def _extract_stub_token_weights(
    cleaned_text: str,
    task: Literal["authorship", "deception"],
    text_seed: int,
) -> list[TokenExplanation]:
    """
    Generate deterministic token attribution weights for stub mode with offsets into cleaned_text.
    """
    explanations: list[TokenExplanation] = []
    seen = set()

    for m in re.finditer(r"[a-zA-Z]+", cleaned_text):
        raw_word = m.group(0)
        word = raw_word.lower()
        if word in seen or len(word) < 3:
            continue
        seen.add(word)

        token_hash = int.from_bytes(
            hashlib.sha256(f"{word}:{task}:{text_seed}".encode("utf-8")).digest()[:4],
            "big",
        )
        pseudo_random_weight = ((token_hash % 1000) - 500) / 1000.0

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

        explanations.append(
            TokenExplanation(
                token=raw_word,
                weight=round(weight, 4),
                start=m.start(),
                end=m.end(),
            )
        )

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
    Returns cleaned_text, probabilities, labels, combined verdict, and offset-aligned explanations.
    """
    cleaned_text = clean_text(text)
    mode = detect_runtime_mode()

    if mode == "hybrid":
        tokenizer, auth_model, dec_model = get_hybrid_models()
        if tokenizer is not None and auth_model is not None and dec_model is not None:
            ai_prob, auth_attr_tuples, _granularity = _cached_authorship_inference(cleaned_text)
            dec_prob, _dec_score, dec_tokens = compute_linear_deception_attribution(
                dec_model, cleaned_text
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
            auth_tokens = [
                TokenExplanation(token=t, weight=w, start=s, end=e)
                for t, w, s, e in auth_attr_tuples
            ]

            return AnalyzeResponse(
                cleaned_text=cleaned_text,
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

            authorship_label = "ai" if ai_probability >= settings.AUTHORSHIP_THRESHOLD else "human"
            deception_label = "deceptive" if deceptive_probability >= settings.DECEPTION_THRESHOLD else "genuine"

            verdict = combine_predictions(authorship_label, deception_label)

            auth_tokens = _extract_model_token_explanations(auth_model, cleaned_text)
            dec_tokens = _extract_model_token_explanations(dec_model, cleaned_text)

            return AnalyzeResponse(
                cleaned_text=cleaned_text,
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

    authorship_tokens = _extract_stub_token_weights(cleaned_text, "authorship", seed_val)
    deception_tokens = _extract_stub_token_weights(cleaned_text, "deception", seed_val)

    return AnalyzeResponse(
        cleaned_text=cleaned_text,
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
