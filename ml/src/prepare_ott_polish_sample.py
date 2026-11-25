import json
from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/processed/ott_deception_5fold.csv")
STAGING_PATH = Path("ml/reports/ott_polish_source_sample_200.json")
SEED = 42
PER_CELL = 20


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    required_cols = {"row_id", "deception_cv_fold", "deception_label", "text"}
    missing = required_cols - set(df.columns)
    assert not missing, f"Missing required columns in {DATA_PATH}: {missing}"

    # Stable sort before sampling to guarantee strict reproducibility across platforms
    df = df.sort_values(["deception_cv_fold", "deception_label", "row_id"]).reset_index(drop=True)

    sampled_parts = []
    for (fold, label), grp in df.groupby(["deception_cv_fold", "deception_label"], sort=True):
        assert len(grp) >= PER_CELL, f"Cell ({fold}, {label}) has only {len(grp)} rows (< {PER_CELL})"
        part = grp.sample(n=PER_CELL, random_state=SEED)
        sampled_parts.append(part)

    sampled_df = pd.concat(sampled_parts, ignore_index=True)
    sampled_df = sampled_df.sort_values(["deception_cv_fold", "deception_label", "row_id"]).reset_index(drop=True)

    assert len(sampled_df) == 200, f"Expected 200 rows, got {len(sampled_df)}"
    assert sampled_df["row_id"].duplicated().sum() == 0, "Duplicate row_ids sampled"

    records = [
        {
            "batch_index": idx // 20 + 1,
            "item_index": idx + 1,
            "row_id": str(row["row_id"]),
            "fold": int(row["deception_cv_fold"]),
            "deception_label": str(row["deception_label"]),
            "text": str(row["text"]),
        }
        for idx, row in sampled_df.iterrows()
    ]

    STAGING_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STAGING_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"Loaded {len(df):,} rows from {DATA_PATH}")
    print(f"Saved {len(records)} sampled source rows (seed={SEED}) to: {STAGING_PATH.resolve()}")
    print("\nCross-tab (fold x deception_label):")
    ct = pd.crosstab(sampled_df["deception_cv_fold"], sampled_df["deception_label"], margins=True)
    print(ct.to_string())


if __name__ == "__main__":
    main()
