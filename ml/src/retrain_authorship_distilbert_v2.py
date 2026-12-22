"""Retrain distilbert-base-uncased with the original full_train configuration.

Matches ml/notebooks/train_authorship_distilbert.ipynb Cell 4 & Cell 5a:
- model_id: distilbert-base-uncased
- train: data/processed/train.csv (salminen + raid, clean_text())
- val:   data/processed/val.csv   (salminen + raid, clean_text())
- max_length=256, lr=2e-5, epochs=3, batch_size=16, grad_accum=2 (effective 32)
- eval_batch_size=32, early_stopping_patience=1 on val macro_f1
- load_best_model_at_end=True, seed=42, data_seed=42
- id2label={0: 'human', 1: 'ai'}, label2id={'human': 0, 'ai': 1}
- fp16=True on CUDA GPUs with Tensor Cores (e.g., RTX 2050), fp16=False on GTX 1650/CPU.

Does NOT modify any existing report in ml/reports/ or dataset in data/processed/.
"""

from __future__ import annotations

import gc
import inspect
import json
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.src.data.cleaning import clean_text

MODEL_ID = "distilbert-base-uncased"
MAX_LENGTH = 256
SEED = 42
DATA_DIR = REPO_ROOT / "data" / "processed"
OUT_MODEL_DIR = REPO_ROOT / "api" / "models" / "authorship_distilbert_v2"
BACKUP_DIR = REPO_ROOT / "ml" / "checkpoints" / "backup_old_authorship_distilbert_v2"
RETRAIN_LOG_PATH = REPO_ROOT / "ml" / "reports" / "authorship_retrain_metadata.json"


class AuthorshipDataset(Dataset):
    def __init__(self, tokenizer, texts: list[str], labels: list[int]):
        enc = tokenizer(texts, truncation=True, max_length=MAX_LENGTH, padding=False)
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": int(self.labels[idx]),
        }


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    probs = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1)[:, 1].numpy()
    auc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else 0.0
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "roc_auc": auc,
    }


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.reset_peak_memory_stats()
    set_seed(SEED)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    use_fp16 = torch.cuda.is_available() and ("1650" not in gpu_name)
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'} | GPU: {gpu_name} | fp16={use_fp16}")
    print(f"PyTorch: {torch.__version__}")

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    train_main = train_df[train_df["source_dataset"].isin(["salminen", "raid"])].copy()
    val_main = val_df[val_df["source_dataset"].isin(["salminen", "raid"])].copy()

    train_main["text_clean"] = train_main["text"].fillna("").astype(str).apply(clean_text)
    val_main["text_clean"] = val_main["text"].fillna("").astype(str).apply(clean_text)

    y_tr = (train_main["authorship_label"] == "ai").astype(int).tolist()
    y_val = (val_main["authorship_label"] == "ai").astype(int).tolist()
    print(f"Train rows: {len(train_main)} | Val rows: {len(val_main)}")

    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_ID)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    print("Tokenizing train and val sets (max_length=256)...")
    train_ds = AuthorshipDataset(tokenizer, train_main["text_clean"].tolist(), y_tr)
    val_ds = AuthorshipDataset(tokenizer, val_main["text_clean"].tolist(), y_val)

    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=2,
        id2label={0: "human", 1: "ai"},
        label2id={"human": 0, "ai": 1},
    )

    tmp_work = Path(tempfile.mkdtemp(prefix="retrain_auth_distilbert_"))
    ckpt_dir = tmp_work / "ckpt"
    snap_dir = tmp_work / "best"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    tr_params = inspect.signature(Trainer.__init__).parameters

    kwargs = {
        "output_dir": str(ckpt_dir),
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
        "logging_steps": 200,
        "report_to": "none",
        "seed": SEED,
        "data_seed": SEED,
    }
    if "eval_strategy" in ta_params:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    trainer_kwargs = {
        "model": model,
        "args": TrainingArguments(**kwargs),
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=1)],
    }
    if "processing_class" in tr_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    print("Starting training...")
    t0 = time.time()
    trainer = Trainer(**trainer_kwargs)
    train_out = trainer.train()
    eval_metrics = trainer.evaluate(val_ds)
    elapsed_sec = time.time() - t0
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0

    print(
        f"Training complete in {elapsed_sec:.2f}s | Peak VRAM={peak_vram_gb:.4f} GB | "
        f"Val Macro F1={eval_metrics['eval_macro_f1']:.6f} | Val Acc={eval_metrics['eval_accuracy']:.6f} | "
        f"Val AUC={eval_metrics['eval_roc_auc']:.6f}"
    )

    trainer.save_model(str(snap_dir))
    tokenizer.save_pretrained(str(snap_dir))

    # Backup existing checkpoint outside api/models/ before replacing
    if OUT_MODEL_DIR.exists():
        if BACKUP_DIR.exists():
            shutil.rmtree(BACKUP_DIR)
        shutil.copytree(OUT_MODEL_DIR, BACKUP_DIR)
        print(f"Backed up previous checkpoint to: {BACKUP_DIR}")
        shutil.rmtree(OUT_MODEL_DIR)

    shutil.copytree(snap_dir, OUT_MODEL_DIR)
    print(f"Saved retrained checkpoint to: {OUT_MODEL_DIR}")

    epoch_evals = [e for e in trainer.state.log_history if "eval_macro_f1" in e]
    meta = {
        "timestamp": datetime.now().isoformat(),
        "model_id": MODEL_ID,
        "regime": "full_train_retrain",
        "gpu_name": gpu_name,
        "fp16": use_fp16,
        "pytorch_version": torch.__version__,
        "seed": SEED,
        "max_length": MAX_LENGTH,
        "learning_rate": 2e-5,
        "num_train_epochs": 3,
        "per_device_train_batch_size": 16,
        "gradient_accumulation_steps": 2,
        "effective_batch_size": 32,
        "per_device_eval_batch_size": 32,
        "early_stopping_patience": 1,
        "train_rows": int(len(train_main)),
        "val_rows": int(len(val_main)),
        "train_runtime_sec": float(elapsed_sec),
        "peak_vram_gb": peak_vram_gb,
        "train_loss": float(train_out.training_loss),
        "val_macro_f1": float(eval_metrics["eval_macro_f1"]),
        "val_accuracy": float(eval_metrics["eval_accuracy"]),
        "val_roc_auc": float(eval_metrics["eval_roc_auc"]),
        "val_loss": float(eval_metrics["eval_loss"]),
        "epoch_eval_history": epoch_evals,
        "backup_of_previous_checkpoint": str(BACKUP_DIR),
    }
    RETRAIN_LOG_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved retrain metadata to: {RETRAIN_LOG_PATH}")

    shutil.rmtree(tmp_work, ignore_errors=True)
    del trainer, model, train_ds, val_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
