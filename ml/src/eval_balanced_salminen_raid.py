import inspect
import json
import os
import random
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / ".hf_cache"))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import Dataset
from transformers import (
    DataCollatorWithPadding,
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from ml.src.data.cleaning import clean_text

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
REPORT_PATH = ROOT / "ml" / "reports" / "authorship_distilbert_v2.json"
FULL_TRAIN_MODEL_DIR = ROOT / "api" / "models" / "authorship_distilbert_v2"


class AuthorshipDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: self.encodings[k][idx] for k in self.encodings}
        item["labels"] = self.labels[idx]
        return item


def compute_detailed_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "human_class_0": {
            "precision": float(precision_score(y_true, preds, pos_label=0, zero_division=0)),
            "recall": float(recall_score(y_true, preds, pos_label=0, zero_division=0)),
            "f1": float(f1_score(y_true, preds, pos_label=0, zero_division=0)),
        },
        "ai_class_1": {
            "precision": float(precision_score(y_true, preds, pos_label=1, zero_division=0)),
            "recall": float(recall_score(y_true, preds, pos_label=1, zero_division=0)),
            "f1": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        },
        "confusion_matrix": cm,
    }


def predict_probs(model, tokenizer, texts: list[str], device: torch.device, batch_size: int = 32) -> np.ndarray:
    model.eval()
    probs_all = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(batch, truncation=True, max_length=256, padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            probs_all.append(probs)
    return np.concatenate(probs_all)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    for df in (train_df, val_df, test_df):
        df["text_clean"] = df["text"].fillna("").astype(str).map(clean_text)

    sal_train = train_df[train_df["source_dataset"] == "salminen"]
    raid_train = train_df[train_df["source_dataset"] == "raid"]
    sal_h = sal_train[sal_train["authorship_label"] == "human"].sample(n=4000, random_state=SEED)
    sal_a = sal_train[sal_train["authorship_label"] == "ai"].sample(n=4000, random_state=SEED)
    train_balanced = pd.concat([sal_h, sal_a, raid_train], ignore_index=True).sample(frac=1.0, random_state=SEED)
    print(f"train_balanced N={len(train_balanced)} (salminen=8000, raid={len(raid_train)})")

    local_db = ROOT / ".hf_cache" / "distilbert-base-uncased"
    db_id = str(local_db) if local_db.is_dir() else "distilbert-base-uncased"
    tokenizer = DistilBertTokenizerFast.from_pretrained(db_id)
    tr_enc = tokenizer(train_balanced["text_clean"].tolist(), truncation=True, max_length=256)
    va_enc = tokenizer(val_df["text_clean"].tolist(), truncation=True, max_length=256)

    y_tr = (train_balanced["authorship_label"] == "ai").astype(int).tolist()
    y_va = (val_df["authorship_label"] == "ai").astype(int).tolist()
    train_ds = AuthorshipDataset(tr_enc, y_tr)
    val_ds = AuthorshipDataset(va_enc, y_va)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro"),
            "roc_auc": roc_auc_score(labels, probs),
        }

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    tr_params = inspect.signature(Trainer.__init__).parameters
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    use_fp16 = torch.cuda.is_available() and ("1650" not in gpu_name)

    with tempfile.TemporaryDirectory() as tmpdir:
        kwargs = {
            "output_dir": str(Path(tmpdir) / "balanced_salminen_4k"),
            "learning_rate": 2e-5,
            "num_train_epochs": 3,
            "per_device_train_batch_size": 16,
            "gradient_accumulation_steps": 2,
            "per_device_eval_batch_size": 32,
            "fp16": use_fp16,
            "save_strategy": "epoch",
            "save_total_limit": 1,
            "load_best_model_at_end": True,
            "metric_for_best_model": "macro_f1",
            "greater_is_better": True,
            "dataloader_num_workers": 0,
            "logging_strategy": "steps",
            "logging_steps": 100,
            "report_to": "none",
            "seed": SEED,
            "data_seed": SEED,
        }
        if "eval_strategy" in ta_params:
            kwargs["eval_strategy"] = "epoch"
        else:
            kwargs["evaluation_strategy"] = "epoch"

        model = DistilBertForSequenceClassification.from_pretrained(db_id, num_labels=2)
        trainer_kwargs = {
            "model": model,
            "args": TrainingArguments(**kwargs),
            "train_dataset": train_ds,
            "eval_dataset": val_ds,
            "data_collator": DataCollatorWithPadding(tokenizer=tokenizer),
            "compute_metrics": compute_metrics,
            "callbacks": [EarlyStoppingCallback(early_stopping_patience=1)],
        }
        if "processing_class" in tr_params:
            trainer_kwargs["processing_class"] = tokenizer
        else:
            trainer_kwargs["tokenizer"] = tokenizer

        trainer = Trainer(**trainer_kwargs)
        trainer.train()

        val_raid = val_df[val_df["source_dataset"] == "raid"]
        test_raid = test_df[test_df["source_dataset"] == "raid"]

        bal_val_raid_probs = predict_probs(trainer.model, tokenizer, val_raid["text_clean"].tolist(), device)
        bal_test_raid_probs = predict_probs(trainer.model, tokenizer, test_raid["text_clean"].tolist(), device)

        bal_val_raid_metrics = compute_detailed_metrics(
            (val_raid["authorship_label"] == "ai").astype(int).to_numpy(), bal_val_raid_probs
        )
        bal_test_raid_metrics = compute_detailed_metrics(
            (test_raid["authorship_label"] == "ai").astype(int).to_numpy(), bal_test_raid_probs
        )

    # Also compute full_train RAID val metrics from saved full_train model
    ft_tok = DistilBertTokenizerFast.from_pretrained(str(FULL_TRAIN_MODEL_DIR))
    ft_mod = DistilBertForSequenceClassification.from_pretrained(str(FULL_TRAIN_MODEL_DIR)).to(device)
    ft_val_raid_probs = predict_probs(ft_mod, ft_tok, val_raid["text_clean"].tolist(), device)
    ft_val_raid_metrics = compute_detailed_metrics(
        (val_raid["authorship_label"] == "ai").astype(int).to_numpy(), ft_val_raid_probs
    )

    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report["balanced_salminen_4k_raid_eval"] = {
        "val_raid": bal_val_raid_metrics,
        "test_raid": bal_test_raid_metrics,
    }
    report["full_train_val_raid_eval"] = ft_val_raid_metrics
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    ft_test_raid = report["test_raid"]
    print("\n=== SIDE-BY-SIDE RAID VAL & TEST (DistilBERT Regimes) ===")
    print(
        f"full_train           | val_raid  (n={ft_val_raid_metrics['n']}) Macro F1={ft_val_raid_metrics['macro_f1']:.4f}, Acc={ft_val_raid_metrics['accuracy']:.4f}, AUC={ft_val_raid_metrics['roc_auc']:.4f}"
    )
    print(
        f"balanced_salminen_4k | val_raid  (n={bal_val_raid_metrics['n']}) Macro F1={bal_val_raid_metrics['macro_f1']:.4f}, Acc={bal_val_raid_metrics['accuracy']:.4f}, AUC={bal_val_raid_metrics['roc_auc']:.4f}"
    )
    print(
        f"full_train           | test_raid (n={ft_test_raid['n']}) Macro F1={ft_test_raid['macro_f1']:.4f}, Acc={ft_test_raid['accuracy']:.4f}, AUC={ft_test_raid['roc_auc']:.4f}"
    )
    print(
        f"balanced_salminen_4k | test_raid (n={bal_test_raid_metrics['n']}) Macro F1={bal_test_raid_metrics['macro_f1']:.4f}, Acc={bal_test_raid_metrics['accuracy']:.4f}, AUC={bal_test_raid_metrics['roc_auc']:.4f}"
    )


if __name__ == "__main__":
    main()

