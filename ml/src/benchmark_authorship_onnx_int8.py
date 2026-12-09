import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

from ml.src.data.cleaning import clean_text

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "api" / "models" / "authorship_distilbert_v2"
DATA_DIR = ROOT / "data" / "processed"
TMP_ONNX_DIR = ROOT / "ml" / "reports" / "tmp_onnx"
REPORT_PATH = ROOT / "ml" / "reports" / "onnx_int8_benchmark_v2.json"

BENCH_150W = (
    "We stayed at this downtown Chicago hotel for three nights during a conference and had a mixed experience. "
    "Check-in at the front desk took about twenty minutes because only one clerk was working, though she was polite "
    "and gave us a quiet room on the twelfth floor away from the elevators. The room itself was smaller than expected "
    "from the photos, with a firm mattress, clean sheets, and a bathroom whose shower pressure was decent once the water "
    "finally warmed up after two minutes. Housekeeping replaced the towels every morning and left fresh coffee pods. "
    "Breakfast in the lobby cafe was overpriced at eighteen dollars for eggs and toast, so we walked two blocks to a "
    "neighborhood diner instead. Overall it was an acceptable, convenient place to sleep near Millennium Park, even if "
    "the street noise from Michigan Avenue was noticeable early in the morning before work."
)


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_peak_rss_mb() -> float:
    try:
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def softmax_np(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def load_eval_slices() -> dict[str, tuple[list[str], np.ndarray | None]]:
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_df["text_clean"] = test_df["text"].fillna("").astype(str).map(clean_text)

    sal = test_df[test_df["source_dataset"] == "salminen"]
    raid = test_df[test_df["source_dataset"] == "raid"]

    hotel_ai = pd.read_csv(DATA_DIR / "synthetic_hotel_ai.csv")
    hotel_ai["text_clean"] = hotel_ai["text"].fillna("").astype(str).map(clean_text)

    hotel_plain = pd.read_csv(DATA_DIR / "synthetic_hotel_plain.csv")
    hotel_plain["text_clean"] = hotel_plain["text"].fillna("").astype(str).map(clean_text)

    return {
        "test_salminen": (
            sal["text_clean"].tolist(),
            (sal["authorship_label"] == "ai").astype(int).to_numpy(),
        ),
        "test_raid": (
            raid["text_clean"].tolist(),
            (raid["authorship_label"] == "ai").astype(int).to_numpy(),
        ),
        "synthetic_hotel_ai": (hotel_ai["text_clean"].tolist(), None),
        "synthetic_hotel_plain": (hotel_plain["text_clean"].tolist(), None),
    }


def compute_slice_metrics(probs: np.ndarray, y_true: np.ndarray | None) -> dict:
    preds = (probs >= 0.5).astype(int)
    if y_true is None:
        return {
            "n": int(len(probs)),
            "ai_recall_pct": float(100.0 * preds.sum() / len(probs)),
            "predicted_ai_count": int(preds.sum()),
            "mean_prob_ai": float(np.mean(probs)),
        }
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "human_f1": float(f1_score(y_true, preds, pos_label=0, zero_division=0)),
        "ai_f1": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        "ai_recall": float(recall_score(y_true, preds, pos_label=1, zero_division=0)),
        "ai_precision": float(precision_score(y_true, preds, pos_label=1, zero_division=0)),
    }


def export_and_quantize() -> tuple[Path, Path]:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import transformers.models.distilbert.modeling_distilbert as md

    TMP_ONNX_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = TMP_ONNX_DIR / "authorship_fp32.onnx"
    int8_path = TMP_ONNX_DIR / "authorship_int8.onnx"

    def _simple_bidir_mask(config, inputs_embeds, attention_mask, **kwargs):
        if attention_mask is None:
            return None
        return (1.0 - attention_mask[:, None, None, :].to(inputs_embeds.dtype)) * -1e4

    orig_mask_fn = md.create_bidirectional_mask
    md.create_bidirectional_mask = _simple_bidir_mask

    tok = DistilBertTokenizerFast.from_pretrained(str(MODEL_DIR))
    model = DistilBertForSequenceClassification.from_pretrained(str(MODEL_DIR), attn_implementation="eager")
    model.to(torch.device("cpu"))
    model.eval()

    dummy = tok(
        "Sample review text for ONNX export.",
        return_tensors="pt",
        truncation=True,
        max_length=256,
        padding="max_length",
    )

    export_kwargs = dict(
        model=model,
        args=(dummy["input_ids"], dummy["attention_mask"]),
        f=str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        opset_version=14,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(**export_kwargs, dynamo=False)
    except TypeError:
        torch.onnx.export(**export_kwargs)

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    return fp32_path, int8_path


def run_worker(backend: str, onnx_path: str, out_json: str) -> None:
    slices = load_eval_slices()
    bench_clean = clean_text(BENCH_150W)

    t_load0 = time.perf_counter()
    tok = DistilBertTokenizerFast.from_pretrained(str(MODEL_DIR))
    if backend == "pytorch":
        model = DistilBertForSequenceClassification.from_pretrained(str(MODEL_DIR))
        model.to(torch.device("cpu"))
        model.eval()

        def infer_probs(texts: list[str], batch_size: int = 32) -> np.ndarray:
            all_p = []
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
                    enc = tok(
                        texts[i : i + batch_size],
                        truncation=True,
                        max_length=256,
                        padding=True,
                        return_tensors="pt",
                    )
                    logits = model(**enc).logits
                    all_p.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
            return np.concatenate(all_p)
    else:
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])

        def infer_probs(texts: list[str], batch_size: int = 32) -> np.ndarray:
            all_p = []
            for i in range(0, len(texts), batch_size):
                enc = tok(
                    texts[i : i + batch_size],
                    truncation=True,
                    max_length=256,
                    padding=True,
                    return_tensors="np",
                )
                logits = sess.run(
                    ["logits"],
                    {
                        "input_ids": enc["input_ids"].astype(np.int64),
                        "attention_mask": enc["attention_mask"].astype(np.int64),
                    },
                )[0]
                all_p.append(softmax_np(logits)[:, 1])
            return np.concatenate(all_p)

    cold_load_sec = time.perf_counter() - t_load0

    # Uncached CPU latency on ~150-word review (single forward pass)
    t_lat0 = time.perf_counter()
    _ = infer_probs([bench_clean], batch_size=1)
    uncached_latency_sec = time.perf_counter() - t_lat0

    metrics = {}
    probs_map = {}
    for name, (texts, y_true) in slices.items():
        p = infer_probs(texts, batch_size=32)
        metrics[name] = compute_slice_metrics(p, y_true)
        probs_map[name] = p.tolist()

    peak_rss_mb = get_peak_rss_mb()

    Path(out_json).write_text(
        json.dumps(
            {
                "backend": backend,
                "cold_load_sec": cold_load_sec,
                "uncached_150w_latency_sec": uncached_latency_sec,
                "peak_rss_mb": peak_rss_mb,
                "metrics": metrics,
                "probs": probs_map,
            }
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["pytorch", "onnx_int8"], default=None)
    parser.add_argument("--onnx-path", default="")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    if args.worker:
        run_worker(args.worker, args.onnx_path, args.out_json)
        return

    fp32_path = TMP_ONNX_DIR / "authorship_fp32.onnx"
    int8_path = TMP_ONNX_DIR / "authorship_int8.onnx"
    if fp32_path.is_file() and int8_path.is_file():
        print("Reusing existing ONNX FP32 and INT8 artifacts in ml/reports/tmp_onnx/...")
    else:
        print("Exporting DistilBERT to ONNX FP32 and quantizing to INT8...")
        fp32_path, int8_path = export_and_quantize()
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"Exported FP32: {fp32_mb:.2f} MB | Quantized INT8: {int8_mb:.2f} MB")

    pt_json = TMP_ONNX_DIR / "pt_res.json"
    ox_json = TMP_ONNX_DIR / "ox_res.json"

    for backend, out_p in [("pytorch", pt_json), ("onnx_int8", ox_json)]:
        print(f"Running isolated {backend} benchmark worker...")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "ml.src.benchmark_authorship_onnx_int8",
                "--worker",
                backend,
                "--onnx-path",
                str(int8_path),
                "--out-json",
                str(out_p),
            ],
            cwd=str(ROOT),
            check=True,
        )

    pt = json.loads(pt_json.read_text(encoding="utf-8"))
    ox = json.loads(ox_json.read_text(encoding="utf-8"))

    max_abs_diff = 0.0
    for k in pt["probs"]:
        diff = float(np.max(np.abs(np.array(ox["probs"][k]) - np.array(pt["probs"][k]))))
        max_abs_diff = max(max_abs_diff, diff)

    delta_sal = ox["metrics"]["test_salminen"]["macro_f1"] - pt["metrics"]["test_salminen"]["macro_f1"]
    delta_raid = ox["metrics"]["test_raid"]["macro_f1"] - pt["metrics"]["test_raid"]["macro_f1"]
    passed_gate = (abs(delta_sal) <= 0.005) and (abs(delta_raid) <= 0.005)

    report = {
        "timestamp": datetime.now().isoformat(),
        "model_dir": str(MODEL_DIR),
        "onnx_fp32_size_mb": round(fp32_mb, 2),
        "onnx_int8_size_mb": round(int8_mb, 2),
        "pytorch": {
            "cold_load_sec": round(pt["cold_load_sec"], 3),
            "uncached_150w_latency_sec": round(pt["uncached_150w_latency_sec"], 4),
            "peak_rss_mb": round(pt["peak_rss_mb"], 2),
            "metrics": pt["metrics"],
        },
        "onnx_int8": {
            "cold_load_sec": round(ox["cold_load_sec"], 3),
            "uncached_150w_latency_sec": round(ox["uncached_150w_latency_sec"], 4),
            "peak_rss_mb": round(ox["peak_rss_mb"], 2),
            "metrics": ox["metrics"],
        },
        "comparison": {
            "delta_salminen_macro_f1": round(delta_sal, 6),
            "delta_raid_macro_f1": round(delta_raid, 6),
            "max_abs_prob_diff": round(max_abs_diff, 6),
            "adoption_gate_threshold": 0.005,
            "adopted": passed_gate,
            "decision": "adopt_onnx_int8" if passed_gate else "keep_pytorch",
        },
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    shutil.rmtree(TMP_ONNX_DIR, ignore_errors=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

