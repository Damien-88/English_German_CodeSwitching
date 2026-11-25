"""A minimal linear-chain Conditional Random Field (CRF) layer.

Implemented directly in PyTorch (forward algorithm for the negative
log-likelihood training loss, and Viterbi decoding for inference) rather than
pulling in a third-party CRF package, to keep this repository's dependency
footprint and licensing simple. Used by the BiLSTM-CRF baseline
(`models/bilstm_crf_tagger.py`) that the project paper compares the 1D-TCN
tagger against for RQ1 (Huang et al., 2015).
"""

import torch
import torch.nn as nn

IMPOSSIBLE = -10000.0


class CRF(nn.Module):
    """Linear-chain CRF over a fixed, small label set (here: DE/EN/NEUT).

    Args:
        num_tags: Number of output label classes.
    """

    def __init__(self, num_tags):
        super().__init__()
        self.num_tags = num_tags
        # transitions[i, j] = score of transitioning FROM tag i TO tag j.
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags) * 0.1)
        self.start_transitions = nn.Parameter(torch.randn(num_tags) * 0.1)
        self.end_transitions = nn.Parameter(torch.randn(num_tags) * 0.1)

    def _log_partition(self, emissions, mask):
        # emissions: (batch, seq_len, num_tags), mask: (batch, seq_len) bool.
        batch, seq_len, _ = emissions.shape
        score = self.start_transitions.unsqueeze(0) + emissions[:, 0]  # (batch, num_tags)

        for t in range(1, seq_len):
            # broadcast_score[b, i, j] = score so far ending in tag i, plus
            # transition i->j, plus the emission for tag j at time t.
            broadcast_score = score.unsqueeze(2) + self.transitions.unsqueeze(0) + emissions[:, t].unsqueeze(1)
            new_score = torch.logsumexp(broadcast_score, dim=1)
            step_mask = mask[:, t].unsqueeze(1)
            score = torch.where(step_mask, new_score, score)

        score = score + self.end_transitions.unsqueeze(0)
        return torch.logsumexp(score, dim=1)  # (batch,)

    def _sequence_score(self, emissions, tags, mask):
        batch, seq_len, _ = emissions.shape
        score = self.start_transitions[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)

        for t in range(1, seq_len):
            step_mask = mask[:, t]
            emit = emissions[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)
            trans = self.transitions[tags[:, t - 1], tags[:, t]]
            score = score + torch.where(step_mask, trans + emit, torch.zeros_like(score))

        seq_lengths = mask.sum(dim=1)
        last_tags = tags.gather(1, (seq_lengths - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
        score = score + self.end_transitions[last_tags]
        return score

    def neg_log_likelihood(self, emissions, tags, mask):
        """Returns the mean per-sequence negative log-likelihood loss."""
        gold_score = self._sequence_score(emissions, tags, mask)
        log_z = self._log_partition(emissions, mask)
        return (log_z - gold_score).mean()

    @torch.no_grad()
    def decode(self, emissions, mask):
        """Viterbi-decodes the most likely tag sequence for each example.

        Returns a LongTensor (batch, seq_len) padded with 0 beyond each
        sequence's real length (padded positions are ignored by callers via
        the same `mask` used elsewhere in the pipeline).
        """
        batch, seq_len, num_tags = emissions.shape
        history = []

        score = self.start_transitions.unsqueeze(0) + emissions[:, 0]  # (batch, num_tags)
        for t in range(1, seq_len):
            broadcast_score = score.unsqueeze(2) + self.transitions.unsqueeze(0)
            best_score, best_tag = broadcast_score.max(dim=1)  # over previous tag
            new_score = best_score + emissions[:, t]
            step_mask = mask[:, t].unsqueeze(1)
            score = torch.where(step_mask, new_score, score)
            history.append(best_tag)

        score = score + self.end_transitions.unsqueeze(0)
        best_last_score, best_last_tag = score.max(dim=1)

        seq_lengths = mask.sum(dim=1)
        best_tags = torch.zeros(batch, seq_len, dtype=torch.long, device=emissions.device)
        for b in range(batch):
            length = int(seq_lengths[b].item())
            if length == 0:
                continue
            tag = int(best_last_tag[b].item())
            path = [tag]
            # history[t-1] holds the best previous tag for position t (1-indexed into history list for t=1..seq_len-1)
            for t in range(length - 1, 0, -1):
                tag = int(history[t - 1][b, tag].item())
                path.append(tag)
            path.reverse()
            best_tags[b, :length] = torch.tensor(path, dtype=torch.long, device=emissions.device)

        return best_tags
