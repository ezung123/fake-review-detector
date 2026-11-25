"""Verify data/processed/ai_polished_ott.csv from disk and save audit report.

Reads:
- data/processed/ai_polished_ott.csv
- ml/reports/ott_polish_source_sample_200.json
- data/processed/ott_deception_5fold.csv

Writes:
- ml/reports/ai_polished_ott_audit_v2.json
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ml.src.data.cleaning import (
    HTML_TAG_PATTERN,
    clean_text,
    has_chat_preamble,
    has_html_br,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
POLISHED_CSV_PATH = REPO_ROOT / "data" / "processed" / "ai_polished_ott.csv"
SOURCE_SAMPLE_PATH = REPO_ROOT / "ml" / "reports" / "ott_polish_source_sample_200.json"
OTT_5FOLD_PATH = REPO_ROOT / "data" / "processed" / "ott_deception_5fold.csv"
AUDIT_REPORT_PATH = REPO_ROOT / "ml" / "reports" / "ai_polished_ott_audit_v2.json"

EXPECTED_COLUMNS = [
    "source_row_id",
    "cv_fold",
    "original_deception_label",
    "text",
    "is_synthetic",
    "generator",
]

TOKEN_RE = re.compile(r"\b\w+\b")
SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
PUNCT_RE = re.compile(r"[^\w\s]")


def compute_surface_stats(raw_text: str) -> dict[str, float]:
    """Compute surface stylometric summary statistics on cleaned text."""
    cleaned = clean_text(raw_text)
    words = TOKEN_RE.findall(cleaned.lower())
    word_count = len(words)
    char_count = len(cleaned)
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    sent_lengths = [len(TOKEN_RE.findall(s)) for s in sentences] or [word_count]

    ttr = len(set(words)) / word_count if word_count else 0.0
    avg_word_len = float(np.mean([len(w) for w in words])) if words else 0.0
    sent_len_std = float(np.std(sent_lengths)) if sent_lengths else 0.0
    punct_density = len(PUNCT_RE.findall(cleaned)) / char_count if char_count else 0.0

    return {
        "char_count": float(char_count),
        "word_count": float(word_count),
        "ttr": float(ttr),
        "avg_word_len": float(avg_word_len),
        "sent_len_std": float(sent_len_std),
        "punct_density": float(punct_density),
    }


def unigram_jaccard(text_a: str, text_b: str) -> float:
    """Compute Jaccard similarity over lowercased alphanumeric word sets."""
    set_a = set(TOKEN_RE.findall(clean_text(text_a).lower()))
    set_b = set(TOKEN_RE.findall(clean_text(text_b).lower()))
    union = set_a | set_b
    if not union:
        return 0.0
    return float(len(set_a & set_b) / len(union))


def summarize_series(values: pd.Series) -> dict[str, float]:
    """Return descriptive statistics for a numeric series."""
    return {
        "mean": round(float(values.mean()), 4),
        "median": round(float(values.median()), 4),
        "std": round(float(values.std(ddof=1)), 4),
        "min": round(float(values.min()), 4),
        "p10": round(float(values.quantile(0.10)), 4),
        "p90": round(float(values.quantile(0.90)), 4),
        "max": round(float(values.max()), 4),
    }


def main() -> None:
    if AUDIT_REPORT_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit report: {AUDIT_REPORT_PATH}")

    polished_df = pd.read_csv(POLISHED_CSV_PATH, encoding="utf-8")
    with SOURCE_SAMPLE_PATH.open("r", encoding="utf-8") as f:
        source_records = json.load(f)
    source_df = pd.DataFrame(source_records)
    ott_df = pd.read_csv(OTT_5FOLD_PATH, encoding="utf-8")

    # 1. Schema and completeness assertions
    assert list(polished_df.columns) == EXPECTED_COLUMNS, (
        f"Unexpected columns: {list(polished_df.columns)} != {EXPECTED_COLUMNS}"
    )
    assert polished_df.shape == (200, 6), f"Expected shape (200, 6), got {polished_df.shape}"
    null_counts = {col: int(polished_df[col].isna().sum()) for col in polished_df.columns}
    assert all(v == 0 for v in null_counts.values()), f"Nulls found: {null_counts}"
    assert polished_df["source_row_id"].nunique() == 200, "Duplicate source_row_id found"
    assert set(polished_df["is_synthetic"].astype(bool).unique()) == {True}, "is_synthetic not all True"
    assert set(polished_df["generator"].unique()) == {"antigravity_llm_rewrite"}, "Unexpected generator"

    # 2. Cross-check alignment against ott_polish_source_sample_200.json and ott_deception_5fold.csv
    merged = polished_df.merge(
        source_df.rename(
            columns={
                "row_id": "source_row_id",
                "fold": "sample_fold",
                "deception_label": "sample_label",
                "text": "original_text",
            }
        ),
        on="source_row_id",
        how="inner",
    ).merge(
        ott_df[["row_id", "deception_cv_fold", "deception_label"]].rename(
            columns={
                "row_id": "source_row_id",
                "deception_cv_fold": "ott_fold",
                "deception_label": "ott_label",
            }
        ),
        on="source_row_id",
        how="inner",
    )
    assert len(merged) == 200, f"Expected 200 matched rows across disk files, got {len(merged)}"
    assert (merged["cv_fold"] == merged["sample_fold"]).all(), "cv_fold mismatch vs source sample"
    assert (merged["cv_fold"] == merged["ott_fold"]).all(), "cv_fold mismatch vs ott_deception_5fold.csv"
    assert (merged["original_deception_label"] == merged["sample_label"]).all(), "label mismatch vs sample"
    assert (merged["original_deception_label"] == merged["ott_label"]).all(), "label mismatch vs ott_5fold"

    # Cross-tab
    crosstab = pd.crosstab(merged["cv_fold"], merged["original_deception_label"])
    crosstab_dict = {
        f"fold_{fold}": {str(lbl): int(crosstab.loc[fold, lbl]) for lbl in crosstab.columns}
        for fold in sorted(crosstab.index)
    }
    assert all(val == 20 for fold_map in crosstab_dict.values() for val in fold_map.values()), (
        f"Non-uniform stratification: {crosstab_dict}"
    )

    # 3. Text quality & artifact checks
    html_br_count = int(merged["text"].apply(has_html_br).sum())
    html_tag_count = int(merged["text"].apply(lambda s: bool(HTML_TAG_PATTERN.search(str(s)))).sum())
    preamble_count = int(merged["text"].apply(has_chat_preamble).sum())
    exact_match_count = int(
        (merged["text"].apply(clean_text).str.lower() == merged["original_text"].apply(clean_text).str.lower()).sum()
    )
    blank_count = int((merged["text"].astype(str).str.strip() == "").sum())

    # 4. Pairwise metrics & skeptic surface-homogenization check
    orig_stats_df = pd.DataFrame([compute_surface_stats(t) for t in merged["original_text"]])
    rew_stats_df = pd.DataFrame([compute_surface_stats(t) for t in merged["text"]])
    jaccards = pd.Series(
        [unigram_jaccard(o, r) for o, r in zip(merged["original_text"], merged["text"])],
        name="unigram_jaccard",
    )

    merged["orig_char_len"] = orig_stats_df["char_count"]
    merged["rew_char_len"] = rew_stats_df["char_count"]
    merged["char_ratio"] = merged["rew_char_len"] / merged["orig_char_len"]
    merged["orig_word_len"] = orig_stats_df["word_count"]
    merged["rew_word_len"] = rew_stats_df["word_count"]
    merged["word_ratio"] = merged["rew_word_len"] / merged["orig_word_len"]
    merged["word_diff"] = merged["rew_word_len"] - merged["orig_word_len"]
    merged["unigram_jaccard"] = jaccards

    for col in ["ttr", "avg_word_len", "sent_len_std", "punct_density"]:
        merged[f"orig_{col}"] = orig_stats_df[col]
        merged[f"rew_{col}"] = rew_stats_df[col]

    by_label = {}
    for lbl in ["deceptive", "genuine"]:
        sub = merged[merged["original_deception_label"] == lbl]
        by_label[lbl] = {
            "count": int(len(sub)),
            "char_ratio": summarize_series(sub["char_ratio"]),
            "word_ratio": summarize_series(sub["word_ratio"]),
            "unigram_jaccard": summarize_series(sub["unigram_jaccard"]),
            "orig_mean_words": round(float(sub["orig_word_len"].mean()), 2),
            "rew_mean_words": round(float(sub["rew_word_len"].mean()), 2),
        }

    # Skeptic surface shift check: deceptive minus genuine gap before vs after rewriting
    feature_gap_comparison = {}
    for feat_key, label_name in [
        ("word_len", "word_count"),
        ("ttr", "type_token_ratio"),
        ("avg_word_len", "avg_word_length"),
        ("sent_len_std", "sentence_length_std"),
        ("punct_density", "punctuation_density"),
    ]:
        orig_dec = float(merged.loc[merged["original_deception_label"] == "deceptive", f"orig_{feat_key}"].mean())
        orig_gen = float(merged.loc[merged["original_deception_label"] == "genuine", f"orig_{feat_key}"].mean())
        rew_dec = float(merged.loc[merged["original_deception_label"] == "deceptive", f"rew_{feat_key}"].mean())
        rew_gen = float(merged.loc[merged["original_deception_label"] == "genuine", f"rew_{feat_key}"].mean())
        feature_gap_comparison[label_name] = {
            "original": {
                "deceptive_mean": round(orig_dec, 4),
                "genuine_mean": round(orig_gen, 4),
                "deceptive_minus_genuine": round(orig_dec - orig_gen, 4),
            },
            "rewritten": {
                "deceptive_mean": round(rew_dec, 4),
                "genuine_mean": round(rew_gen, 4),
                "deceptive_minus_genuine": round(rew_dec - rew_gen, 4),
            },
        }

    # 5. Select 5 representative side-by-side examples (covering all 5 folds & both classes + positive/negative sentiment)
    selected_examples = []
    # Pick first matching row per fold: fold 0 deceptive, fold 1 genuine, fold 2 deceptive, fold 3 genuine, fold 4 deceptive
    target_pairs = [
        (0, "deceptive"),
        (1, "genuine"),
        (2, "deceptive"),
        (3, "genuine"),
        (4, "deceptive"),
    ]
    for fold, lbl in target_pairs:
        sub = merged[(merged["cv_fold"] == fold) & (merged["original_deception_label"] == lbl)]
        # Choose a concise-to-medium length example (closest to 90 words) so side-by-side inspection is clear and complete
        idx = (sub["orig_word_len"] - 90).abs().idxmin()
        row = merged.loc[idx]
        selected_examples.append(
            {
                "source_row_id": str(row["source_row_id"]),
                "cv_fold": int(row["cv_fold"]),
                "original_deception_label": str(row["original_deception_label"]),
                "orig_words": int(row["orig_word_len"]),
                "rew_words": int(row["rew_word_len"]),
                "word_ratio": round(float(row["word_ratio"]), 4),
                "unigram_jaccard": round(float(row["unigram_jaccard"]), 4),
                "original_text": str(row["original_text"]),
                "rewritten_text": str(row["text"]),
            }
        )

    audit_payload = {
        "dataset_path": str(POLISHED_CSV_PATH),
        "shape": [int(polished_df.shape[0]), int(polished_df.shape[1])],
        "columns": list(polished_df.columns),
        "null_counts": null_counts,
        "unique_source_row_ids": int(polished_df["source_row_id"].nunique()),
        "stratified_crosstab": crosstab_dict,
        "artifact_checks": {
            "html_br_count": html_br_count,
            "html_tag_count": html_tag_count,
            "chat_preamble_count": preamble_count,
            "exact_unchanged_count": exact_match_count,
            "blank_text_count": blank_count,
        },
        "overall_metrics": {
            "char_ratio": summarize_series(merged["char_ratio"]),
            "word_ratio": summarize_series(merged["word_ratio"]),
            "unigram_jaccard": summarize_series(merged["unigram_jaccard"]),
            "orig_mean_words": round(float(merged["orig_word_len"].mean()), 2),
            "rew_mean_words": round(float(merged["rew_word_len"].mean()), 2),
        },
        "by_deception_label": by_label,
        "skeptic_surface_homogenization_check": feature_gap_comparison,
        "examples_5": selected_examples,
    }

    with AUDIT_REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2, ensure_ascii=False)

    # Print clear stdout report
    print(f"Verified dataset on disk: {POLISHED_CSV_PATH}")
    print(f"Shape: {polished_df.shape} | Columns: {list(polished_df.columns)}")
    print(f"Null counts: {null_counts} | Unique source_row_id: {polished_df['source_row_id'].nunique()}")
    print("\nStratified cross-tab (cv_fold x original_deception_label):")
    print(crosstab.to_string())
    print("\nArtifact checks:")
    for k, v in audit_payload["artifact_checks"].items():
        print(f"  {k}: {v}")
    print("\nOverall pairwise transformation stats:")
    print(f"  Original mean words : {audit_payload['overall_metrics']['orig_mean_words']}")
    print(f"  Rewritten mean words: {audit_payload['overall_metrics']['rew_mean_words']}")
    print(f"  Word ratio          : {audit_payload['overall_metrics']['word_ratio']}")
    print(f"  Char ratio          : {audit_payload['overall_metrics']['char_ratio']}")
    print(f"  Unigram Jaccard     : {audit_payload['overall_metrics']['unigram_jaccard']}")

    print("\nBy original_deception_label:")
    for lbl, stats in by_label.items():
        print(
            f"  {lbl:10s}: n={stats['count']}, orig_words={stats['orig_mean_words']}, "
            f"rew_words={stats['rew_mean_words']}, word_ratio_mean={stats['word_ratio']['mean']}, "
            f"jaccard_mean={stats['unigram_jaccard']['mean']}"
        )

    print("\nSkeptic quantitative check (deceptive vs genuine surface gap: original -> rewritten):")
    for feat, vals in feature_gap_comparison.items():
        o = vals["original"]
        r = vals["rewritten"]
        print(
            f"  {feat:20s}: orig_gap={o['deceptive_minus_genuine']:+.4f} "
            f"(dec={o['deceptive_mean']:.4f}, gen={o['genuine_mean']:.4f}) -> "
            f"rew_gap={r['deceptive_minus_genuine']:+.4f} "
            f"(dec={r['deceptive_mean']:.4f}, gen={r['genuine_mean']:.4f})"
        )

    print(f"\nSaved audit report to: {AUDIT_REPORT_PATH}")
    print("\n" + "=" * 80)
    print("5 SIDE-BY-SIDE EXAMPLES (ORIGINAL vs LLM-REWRITTEN)")
    print("=" * 80)
    for idx, ex in enumerate(selected_examples, start=1):
        print(
            f"\n--- Example {idx}: {ex['source_row_id']} "
            f"(fold={ex['cv_fold']}, label={ex['original_deception_label']}, "
            f"words={ex['orig_words']}->{ex['rew_words']}, "
            f"jaccard={ex['unigram_jaccard']}) ---"
        )
        print(f"ORIGINAL : {ex['original_text']}")
        print(f"REWRITTEN: {ex['rewritten_text']}")


if __name__ == "__main__":
    main()
