"""Dataset wrapper for the RQ1 Transformer baseline.

Unlike `dataset.DenglischDataset` (character-level, used by the TCN and
BiLSTM-CRF models), the Transformer baseline operates on WordPiece subwords
produced by a pretrained multilingual tokenizer. Each pre-tokenized sentence
is re-tokenized with `is_split_into_words=True`, and the original DE/EN/NEUT
label is assigned to only the first subword of each original token; the
remaining subwords (and special tokens such as [CLS]/[SEP]/padding) are
assigned `PAD_LABEL_ID` so they are excluded from the loss, matching the
convention used throughout the rest of this project.
"""

import json

import torch
from torch.utils.data import Dataset

from dataset import LABEL2ID, PAD_LABEL_ID


class TransformerTokenDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=128):
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        tokens = sample["tokens"]
        labels = sample["labels"]

        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
        )
        word_ids = encoding.word_ids()

        aligned_labels = []
        previous_word_id = None
        for word_id in word_ids:
            if word_id is None:
                aligned_labels.append(PAD_LABEL_ID)
            elif word_id != previous_word_id:
                aligned_labels.append(LABEL2ID[labels[word_id]])
            else:
                aligned_labels.append(PAD_LABEL_ID)  # subsequent subword of the same token
            previous_word_id = word_id

        return {
            "input_ids": torch.tensor(encoding["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoding["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(aligned_labels, dtype=torch.long),
        }
