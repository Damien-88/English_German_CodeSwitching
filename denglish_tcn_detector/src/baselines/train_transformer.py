"""Fine-tuning script for the RQ1 Transformer baseline.

Fine-tunes a pretrained multilingual Transformer (default:
`distilbert-base-multilingual-cased`, a distilled mBERT used here in place
of full mBERT/tsBERT to keep CPU fine-tuning time tractable) for token-level
DE/EN/NEUT classification, so its accuracy and throughput can be directly
compared against the project's 1D-TCN tagger and BiLSTM-CRF baseline (RQ1,
RQ3). Shares the paper's training conventions (Adam-family optimizer,
padding excluded from the loss, best-checkpoint-by-validation-macro-F1
selection) but uses considerably smaller, fine-tuning-appropriate learning
rates than the from-scratch TCN/BiLSTM-CRF models.

Usage:
    python src/baselines/train_transformer.py --data_dir data/processed --epochs 5 --batch_size 16
"""

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `dataset` importable
from dataset import ID2LABEL, LABEL2ID, PAD_LABEL_ID  # noqa: E402
from baselines.transformer_dataset import TransformerTokenDataset  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune the Transformer baseline (RQ1).")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--model_name", type=str, default="distilbert-base-multilingual-cased",
                         help="Pretrained multilingual Transformer to fine-tune.")
    parser.add_argument("--checkpoint_dir", type=str, default="../checkpoints")
    parser.add_argument("--checkpoint_name", type=str, default="best_transformer",
                         help="Subdirectory name (under checkpoint_dir) the model/tokenizer are saved to.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5, help="AdamW learning rate (fine-tuning scale).")
    parser.add_argument("--max_length", type=int, default=128, help="Max subword sequence length.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--num_workers", type=int, default=0)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def flatten_valid(logits, labels):
    preds = logits.argmax(dim=-1).view(-1)
    flat_labels = labels.view(-1)
    valid_mask = flat_labels != PAD_LABEL_ID
    return preds[valid_mask].cpu().numpy(), flat_labels[valid_mask].cpu().numpy()


@torch.no_grad()
def run_validation(model, loader, device):
    model.eval()
    total_loss, num_batches = 0.0, 0
    all_preds, all_labels = [], []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        total_loss += outputs.loss.item()
        num_batches += 1

        preds, flat_labels = flatten_valid(outputs.logits, labels)
        all_preds.append(preds)
        all_labels.append(flat_labels)

    all_preds = np.concatenate(all_preds) if all_preds else np.array([])
    all_labels = np.concatenate(all_labels) if all_labels else np.array([])

    accuracy = accuracy_score(all_labels, all_preds) if len(all_labels) else 0.0
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0) if len(all_labels) else 0.0
    return total_loss / max(num_batches, 1), accuracy, macro_f1


def main():
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Using device: %s", device)

    logger.info("Loading tokenizer/model: %s", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)
    logger.info("Model parameters: %d", sum(p.numel() for p in model.parameters()))

    train_dataset = TransformerTokenDataset(data_dir / "train.json", tokenizer, max_length=args.max_length)
    val_dataset = TransformerTokenDataset(data_dir / "val.json", tokenizer, max_length=args.max_length)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    checkpoint_dir = Path(args.checkpoint_dir) / args.checkpoint_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, num_batches = 0.0, 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in progress:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            outputs.loss.backward()
            optimizer.step()

            running_loss += outputs.loss.item()
            num_batches += 1
            progress.set_postfix(loss=running_loss / num_batches)

        train_loss = running_loss / max(num_batches, 1)
        val_loss, val_acc, val_macro_f1 = run_validation(model, val_loader, device)

        logger.info(
            "Epoch %d/%d — train_loss: %.4f | val_loss: %.4f | val_acc: %.4f | val_macro_f1: %.4f",
            epoch, args.epochs, train_loss, val_loss, val_acc, val_macro_f1,
        )
        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "val_accuracy": val_acc, "val_macro_f1": val_macro_f1,
        })

        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
            with open(checkpoint_dir / "training_metadata.json", "w", encoding="utf-8") as f:
                json.dump({
                    "model_type": "transformer",
                    "model_name": args.model_name,
                    "max_length": args.max_length,
                    "label2id": LABEL2ID,
                    "epoch": epoch,
                    "val_macro_f1": val_macro_f1,
                    "val_accuracy": val_acc,
                    "seed": args.seed,
                }, f, indent=2)
            logger.info("Saved new best checkpoint to %s (val_macro_f1=%.4f)", checkpoint_dir, val_macro_f1)

    with open(checkpoint_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    logger.info("Training complete. Best val_macro_f1=%.4f", best_val_f1)


if __name__ == "__main__":
    main()
