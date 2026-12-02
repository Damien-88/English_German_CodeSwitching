import json

import torch

from baselines.transformer_dataset import TransformerTokenDataset
from dataset import LABEL2ID, PAD_LABEL_ID


class _FakeEncoding(dict):
    """Minimal stand-in for a Hugging Face `BatchEncoding`: supports
    dict-style access to `input_ids`/`attention_mask` plus `.word_ids()`."""

    def __init__(self, input_ids, attention_mask, word_ids):
        super().__init__(input_ids=input_ids, attention_mask=attention_mask)
        self._word_ids = word_ids

    def word_ids(self):
        return self._word_ids


class FakeTokenizer:
    """Deterministic stand-in for a WordPiece tokenizer.

    Splits any token longer than 4 characters into two "subword" pieces, and
    always emits a leading/trailing special token (word_id=None), so tests
    can exercise multi-subword alignment and special-token handling without
    downloading a real pretrained tokenizer.
    """

    CLS_ID, SEP_ID, PAD_ID = 101, 102, 0

    def __call__(self, tokens, is_split_into_words=True, truncation=True, max_length=10, padding="max_length"):
        input_ids = [self.CLS_ID]
        word_ids = [None]

        for word_idx, token in enumerate(tokens):
            pieces = [token] if len(token) <= 4 else [token[:2], token[2:]]
            for piece in pieces:
                input_ids.append(abs(hash(piece)) % 1000 + 10)
                word_ids.append(word_idx)

        input_ids.append(self.SEP_ID)
        word_ids.append(None)

        if truncation and len(input_ids) > max_length:
            input_ids = input_ids[: max_length - 1] + [self.SEP_ID]
            word_ids = word_ids[: max_length - 1] + [None]

        attention_mask = [1] * len(input_ids)
        pad_len = max_length - len(input_ids)
        if padding == "max_length" and pad_len > 0:
            input_ids += [self.PAD_ID] * pad_len
            attention_mask += [0] * pad_len
            word_ids += [None] * pad_len

        return _FakeEncoding(input_ids, attention_mask, word_ids)


def _write_dataset(tmp_path, records):
    path = tmp_path / "data.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_first_subword_gets_label_rest_get_pad(tmp_path):
    # "Kindergeldanspruch" (18 chars) splits into 2 fake subwords; short
    # tokens stay as a single subword.
    records = [{"tokens": ["Ich", "Kindergeldanspruch"], "labels": ["DE", "DE"]}]
    path = _write_dataset(tmp_path, records)
    dataset = TransformerTokenDataset(path, FakeTokenizer(), max_length=10)

    sample = dataset[0]
    word_ids = FakeTokenizer()(records[0]["tokens"], max_length=10).word_ids()

    # [CLS] is word_id=None -> PAD_LABEL_ID.
    assert sample["labels"][0].item() == PAD_LABEL_ID

    seen_words = set()
    for pos, word_id in enumerate(word_ids):
        if word_id is None:
            assert sample["labels"][pos].item() == PAD_LABEL_ID
        elif word_id not in seen_words:
            assert sample["labels"][pos].item() == LABEL2ID["DE"]
            seen_words.add(word_id)
        else:
            # Second+ subword of an already-seen word must be ignored.
            assert sample["labels"][pos].item() == PAD_LABEL_ID


def test_padding_positions_get_pad_label(tmp_path):
    records = [{"tokens": ["Ja"], "labels": ["DE"]}]
    path = _write_dataset(tmp_path, records)
    dataset = TransformerTokenDataset(path, FakeTokenizer(), max_length=10)

    sample = dataset[0]
    # [CLS] "Ja" [SEP] = 3 real positions; the remaining 7 are padding.
    assert sample["attention_mask"][3:].tolist() == [0] * 7
    assert sample["labels"][3:].tolist() == [PAD_LABEL_ID] * 7


def test_output_shapes_match_max_length(tmp_path):
    records = [
        {"tokens": ["Ich", "muss", "mergen"], "labels": ["DE", "DE", "EN"]},
        {"tokens": ["OK"], "labels": ["EN"]},
    ]
    path = _write_dataset(tmp_path, records)
    max_length = 12
    dataset = TransformerTokenDataset(path, FakeTokenizer(), max_length=max_length)

    for i in range(len(dataset)):
        sample = dataset[i]
        assert sample["input_ids"].shape == (max_length,)
        assert sample["attention_mask"].shape == (max_length,)
        assert sample["labels"].shape == (max_length,)
        assert sample["input_ids"].dtype == torch.long
        assert sample["labels"].dtype == torch.long


def test_multi_word_sentence_preserves_label_order(tmp_path):
    records = [{"tokens": ["Hallo", "Welt", "."], "labels": ["DE", "DE", "NEUT"]}]
    path = _write_dataset(tmp_path, records)
    dataset = TransformerTokenDataset(path, FakeTokenizer(), max_length=10)

    sample = dataset[0]
    recovered_labels = [
        int(label) for label in sample["labels"].tolist() if label != PAD_LABEL_ID
    ]
    assert recovered_labels == [LABEL2ID["DE"], LABEL2ID["DE"], LABEL2ID["NEUT"]]
