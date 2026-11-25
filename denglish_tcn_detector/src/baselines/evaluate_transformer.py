"""Evaluation and benchmarking for the RQ1 Transformer baseline.

Computes the same metrics as `evaluate.py` (accuracy, per-class P/R/F1,
macro/weighted-F1, confusion matrix, throughput, memory) and writes them to
an evaluation report JSON using the same schema, so results across the
TCN, BiLSTM-CRF, and Transformer models can be directly compared (RQ1/RQ3).

Usage:
    python src/baselines/evaluate_transformer.py --checkpoint ../checkpoints/best_transformer --test_data data/processed/test.json
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `dataset` importable
from dataset import ID2LABEL, PAD_LABEL_ID  # noqa: E402
from baselines.transformer_dataset import TransformerTokenDataset  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

try:
    import psutil
    _PROCESS = psutil.Process()
except ImportError:  # pragma: no cover
    psutil = None
    _PROCESS = None


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the Transformer baseline.")
    parser.add_argument("--checkpoint", type=str, required=True,
                         help="Directory saved by train_transformer.py (contains training_metadata.json).")
    parser.add_argument("--test_data", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--report_path", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    return parser.parse_args()


def current_memory_mb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    if _PROCESS is not None:
        return _PROCESS.memory_info().rss / (1024 ** 2)
    return None


@torch.no_grad()
def run_evaluation(model, loader, device):
    all_preds, all_labels = [], []
    total_tokens = 0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    elif _PROCESS is not None:
        _PROCESS.memory_info()

    start_time = time.perf_counter()
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        preds = logits.argmax(dim=-1)

        valid_mask = labels != PAD_LABEL_ID
        all_preds.append(preds[valid_mask].cpu().numpy())
        all_labels.append(labels[valid_mask].cpu().numpy())
        total_tokens += int(valid_mask.sum().item())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    peak_memory_mb = current_memory_mb()
    throughput = total_tokens / elapsed if elapsed > 0 else float("inf")

    all_preds = np.concatenate(all_preds) if all_preds else np.array([])
    all_labels = np.concatenate(all_labels) if all_labels else np.array([])
    return all_preds, all_labels, total_tokens, elapsed, throughput, peak_memory_mb


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Using device: %s", device)

    checkpoint_dir = Path(args.checkpoint)
    with open(checkpoint_dir / "training_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModelForTokenClassification.from_pretrained(checkpoint_dir).to(device)
    model.eval()
    logger.info(
        "Loaded transformer checkpoint from epoch %d (val_macro_f1=%.4f, base model=%s)",
        metadata["epoch"], metadata["val_macro_f1"], metadata["model_name"],
    )

    test_dataset = TransformerTokenDataset(args.test_data, tokenizer, max_length=metadata["max_length"])
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    all_preds, all_labels, total_tokens, elapsed, throughput, peak_memory_mb = run_evaluation(
        model, test_loader, device
    )
    if len(all_labels) == 0:
        raise ValueError(f"No evaluable tokens were found in {args.test_data}.")

    label_ids = sorted(ID2LABEL.keys())
    target_names = [ID2LABEL[i] for i in label_ids]

    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, labels=label_ids, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, labels=label_ids, average="weighted", zero_division=0)
    report_dict = classification_report(
        all_labels, all_preds, labels=label_ids, target_names=target_names, output_dict=True, zero_division=0,
    )
    report_text = classification_report(
        all_labels, all_preds, labels=label_ids, target_names=target_names, zero_division=0,
    )
    cm = confusion_matrix(all_labels, all_preds, labels=label_ids)

    logger.info("\n%s", report_text)
    logger.info("Overall accuracy: %.4f", accuracy)
    logger.info("Macro-F1: %.4f | Weighted-F1: %.4f", macro_f1, weighted_f1)
    logger.info("Confusion matrix (rows=true, cols=pred) %s:\n%s", target_names, cm)
    logger.info("Throughput: %.1f tokens/sec (%d tokens in %.3fs)", throughput, total_tokens, elapsed)
    if peak_memory_mb is not None:
        mem_kind = "peak GPU memory" if torch.cuda.is_available() else "resident memory (RSS)"
        logger.info("%s: %.2f MB", mem_kind, peak_memory_mb)

    report = {
        "model_type": "transformer",
        "model_name": metadata["model_name"],
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "labels": target_names,
        "throughput_tokens_per_sec": throughput,
        "total_tokens": total_tokens,
        "elapsed_seconds": elapsed,
        "peak_memory_mb": peak_memory_mb,
        "num_parameters": sum(p.numel() for p in model.parameters()),
    }

    report_path = Path(args.report_path) if args.report_path else checkpoint_dir.parent / f"{checkpoint_dir.name}_eval_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved full evaluation report to %s", report_path.absolute())


if __name__ == "__main__":
    main()
