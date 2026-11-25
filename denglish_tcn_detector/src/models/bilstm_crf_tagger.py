"""BiLSTM-CRF sequence tagger baseline (Huang et al., 2015).

Used as the RQ1 recurrent-architecture baseline that the project paper
compares the 1D-TCN tagger against. Reuses the same `CharCNN` feature
extractor and char-level data pipeline as `TCNTagger` so the only
architectural difference under comparison is the sequence-modeling backbone
(bidirectional LSTM + CRF decoding vs. causal dilated TCN).
"""

import torch.nn as nn

from .char_cnn import CharCNN
from .crf import CRF


class BiLSTMCRFTagger(nn.Module):
    def __init__(
        self,
        char_vocab_size,
        num_classes=3,
        char_embed_dim=32,
        char_filter_sizes=(2, 3, 4),
        char_num_filters=64,
        lstm_hidden_dim=128,
        lstm_num_layers=1,
        dropout=0.2,
        padding_idx=0,
    ):
        super().__init__()
        self.char_encoder = CharCNN(
            vocab_size=char_vocab_size,
            embed_dim=char_embed_dim,
            filter_sizes=char_filter_sizes,
            num_filters=char_num_filters,
            padding_idx=padding_idx,
            dropout=dropout,
        )
        feature_dim = self.char_encoder.output_dim

        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(lstm_hidden_dim * 2, num_classes)
        self.crf = CRF(num_classes)

    def _emissions(self, char_ids, attention_mask=None):
        token_features = self.char_encoder(char_ids)
        if attention_mask is not None:
            token_features = token_features * attention_mask.unsqueeze(-1).to(token_features.dtype)
        lstm_out, _ = self.lstm(token_features)
        return self.classifier(self.dropout(lstm_out))

    def forward(self, char_ids, attention_mask=None):
        """Returns raw per-tag emission scores, shape (batch, seq_len, num_classes).

        Note: unlike `TCNTagger`, these are CRF emission scores rather than
        independent softmax logits; use `loss()`/`decode()` below rather than
        `argmax()` directly for training/inference.
        """
        return self._emissions(char_ids, attention_mask)

    def loss(self, char_ids, labels, attention_mask):
        emissions = self._emissions(char_ids, attention_mask)
        # The CRF only supports well-formed tag sequences, so padded
        # positions' labels (PAD_LABEL_ID) must never be read; replace them
        # with a valid placeholder tag (0) since `attention_mask` already
        # excludes those positions from the loss/decoding computation.
        safe_labels = labels.clone()
        safe_labels[~attention_mask] = 0
        return self.crf.neg_log_likelihood(emissions, safe_labels, attention_mask)

    def predict(self, char_ids, attention_mask):
        emissions = self._emissions(char_ids, attention_mask)
        return self.crf.decode(emissions, attention_mask)
