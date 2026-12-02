from pathlib import Path
from unittest.mock import patch

import joblib
import pytest
from fastapi.testclient import TestClient

from api.app.config import settings
from api.app.main import app
from api.app.services.analyzer import (
    AI_DECEPTION_WARNING,
    REQUIRED_WARNINGS,
    _build_warnings,
    _cached_authorship_inference,
    compute_linear_deception_attribution,
)
from api.app.services.combiner import VERDICT_DISPLAY_TEXT, combine_predictions
from ml.src.data.cleaning import clean_text
from ml.src.eval_deception_masking import mask_entities

client = TestClient(app)


def test_health_endpoint_hybrid():
    """Verify health endpoint returns status ok and hybrid mode when v2 models exist."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["mode"] == "hybrid"


def test_stub_fallback_when_models_missing(tmp_path: Path):
    """Verify /health and /analyze fall back automatically to stub mode if weights are missing."""
    missing_dir = tmp_path / "nonexistent_models"
    with patch.object(settings, "MODELS_DIR", missing_dir):
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["mode"] == "stub"

        res = client.post(
            "/analyze",
            json={"text": "We stayed three nights at this Chicago hotel and the room was clean and quiet."},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["model_info"]["mode"] == "stub"
        assert body["warnings"][0].startswith("Demo mode:")
        for w in REQUIRED_WARNINGS:
            assert w in body["warnings"]


def test_analyze_valid_input():
    """Verify /analyze returns correct structure conforming to API contract."""
    sample_text = (
        "We spent three nights at this hotel. The room was spacious and clean, "
        "although the air conditioner was a bit noisy at night. The staff was friendly."
    )
    response = client.post("/analyze", json={"text": sample_text})
    assert response.status_code == 200
    data = response.json()

    assert "authorship" in data
    assert 0.0 <= data["authorship"]["ai_probability"] <= 1.0
    assert data["authorship"]["label"] in ["human", "ai"]

    assert "deception" in data
    assert 0.0 <= data["deception"]["deceptive_probability"] <= 1.0
    assert data["deception"]["label"] in ["genuine", "deceptive"]

    assert data["verdict"] in ["genuine_human", "deceptive_human", "ai_genuine", "ai_deceptive"]
    assert data["verdict_text"] == VERDICT_DISPLAY_TEXT[data["verdict"]]

    assert "explanations" in data
    assert isinstance(data["explanations"]["authorship"], list)
    assert isinstance(data["explanations"]["deception"], list)
    if data["explanations"]["deception"]:
        first = data["explanations"]["deception"][0]
        assert "token" in first
        assert "weight" in first

    assert data["model_info"]["mode"] in ["stub", "classical", "transformer", "hybrid"]
    for w in REQUIRED_WARNINGS:
        assert w in data["warnings"]


def test_all_four_verdict_wordings():
    """Verify all 4 verdict keys map to exact required user-facing strings."""
    expected = {
        ("human", "genuine"): ("genuine_human", "No AI or deception signal found"),
        ("human", "deceptive"): ("deceptive_human", "Deception signal found; no AI signal"),
        ("ai", "genuine"): ("ai_genuine", "AI-written signal; no deception signal"),
        ("ai", "deceptive"): ("ai_deceptive", "AI-written and deception signals found"),
    }
    for (auth_lbl, dec_lbl), (verdict_key, text) in expected.items():
        v = combine_predictions(auth_lbl, dec_lbl)
        assert v == verdict_key
        assert VERDICT_DISPLAY_TEXT[v] == text


def test_conditional_ai_deception_warning():
    """Verify 3rd warning is included iff ai_probability >= AUTHORSHIP_THRESHOLD."""
    low_warnings = _build_warnings(0.15)
    assert low_warnings == REQUIRED_WARNINGS
    assert AI_DECEPTION_WARNING not in low_warnings

    high_warnings = _build_warnings(0.75)
    assert REQUIRED_WARNINGS[0] in high_warnings
    assert REQUIRED_WARNINGS[1] in high_warnings
    assert AI_DECEPTION_WARNING in high_warnings


def test_deception_linear_attribution_parity_and_sign():
    """Verify masked LR deception attribution sums + intercept == decision_score within 1e-5."""
    dec_path = settings.MODELS_DIR / "deception_masked_lr_v2.joblib"
    if not dec_path.is_file():
        pytest.skip("deception_masked_lr_v2.joblib not present")

    pipeline = joblib.load(dec_path)
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    sample = (
        "My husband and I stayed at the Conrad Chicago and it was pure luxury and perfection! "
        "Every single detail was flawless, from the lobby to our spacious suite."
    )
    cleaned = clean_text(sample)
    masked = mask_entities(cleaned)
    X = tfidf.transform([masked])
    expected_decision = float(clf.decision_function(X)[0])

    dec_prob, dec_score, word_spans = compute_linear_deception_attribution(pipeline, cleaned)
    assert abs(dec_score - expected_decision) < 1e-5
    assert 0.0 <= dec_prob <= 1.0
    assert len(word_spans) > 0

    # Sum of equally-split word-span contributions + intercept == decision_score within 1e-5
    total_reconstructed = sum(s.weight for s in word_spans) + float(clf.intercept_[0])
    assert abs(total_reconstructed - expected_decision) < 1e-5

    # Verify non-overlapping offsets into cleaned_text
    sorted_spans = sorted(word_spans, key=lambda s: s.start)
    for idx_s, s in enumerate(sorted_spans):
        assert 0 <= s.start < s.end <= len(cleaned)
        assert cleaned[s.start : s.end] == s.token
        if idx_s > 0:
            assert sorted_spans[idx_s - 1].end <= s.start


def test_analyze_offsets_non_overlapping():
    """Verify /analyze returns cleaned_text and non-overlapping start/end offsets for both axes."""
    for sample in [
        "Great hotel stay! Clean room, helpful staff, and quiet nights near the park.",
        (
            "I caught a portion of this movie on TV and it made me curious. I found some time to kill and watched. "
            "I was pleasantly surprised to find a good story, good acting, and a bit of a surprise twist towards the end. "
            "There were some major production/ storyboard/ screenplay errors. Overall a good film, just a couple of portions felt unfinished."
        ),
    ]:
        res = client.post("/analyze", json={"text": sample})
        assert res.status_code == 200
        data = res.json()
        ct = data["cleaned_text"]
        assert ct == clean_text(sample)
        for axis in ("authorship", "deception"):
            spans = sorted(data["explanations"][axis], key=lambda x: x["start"])
            for i, sp in enumerate(spans):
                assert 0 <= sp["start"] < sp["end"] <= len(ct)
                assert ct[sp["start"] : sp["end"]] == sp["token"]
                if i > 0:
                    assert spans[i - 1]["end"] <= sp["start"]


def test_length_based_occlusion_routing():
    """Verify <=60 words routes directly to word occlusion and >60 words to sentence occlusion."""
    short_text = "Great hotel stay. Clean room, helpful staff, and quiet nights near the park."
    long_text = " ".join(
        [
            "We stayed at this Chicago hotel for three nights during a conference and had a decent time."
        ]
        * 5
    )
    assert len(clean_text(short_text).split()) <= 60
    assert len(clean_text(long_text).split()) > 60

    _cached_authorship_inference.cache_clear()
    _, _, short_gran = _cached_authorship_inference(clean_text(short_text))
    _, _, long_gran = _cached_authorship_inference(clean_text(long_text))
    assert short_gran == "word"
    assert long_gran == "sentence"


def test_analyze_determinism():
    """Verify that same input text yields identical deterministic probabilities and tokens."""
    sample = "A fabulous experience at the Grand Palace hotel. Everything was flawless and perfection."
    res1 = client.post("/analyze", json={"text": sample}).json()
    res2 = client.post("/analyze", json={"text": sample}).json()

    assert res1["authorship"] == res2["authorship"]
    assert res1["deception"] == res2["deception"]
    assert res1["verdict"] == res2["verdict"]
    assert res1["verdict_text"] == res2["verdict_text"]
    assert res1["explanations"] == res2["explanations"]


def test_analyze_text_too_short():
    """Verify input under 20 chars fails validation."""
    response = client.post("/analyze", json={"text": "Too short"})
    assert response.status_code == 422


def test_analyze_text_too_long():
    """Verify input over 3000 chars fails validation."""
    long_text = "word " * 700
    response = client.post("/analyze", json={"text": long_text})
    assert response.status_code == 422


def test_analyze_cleaning():
    """Verify that leading chat preambles and HTML tags are cleaned transparently."""
    dirty_text = "Sure! Here is my review of the hotel: We stayed for two nights.<br /><br />Everything was great!"
    response = client.post("/analyze", json={"text": dirty_text})
    assert response.status_code == 200
    data = response.json()
    assert data["authorship"]["label"] in ["human", "ai"]
    for w in REQUIRED_WARNINGS:
        assert w in data["warnings"]
