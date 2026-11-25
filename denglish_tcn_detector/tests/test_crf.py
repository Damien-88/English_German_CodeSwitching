import torch

from models.crf import CRF


def test_neg_log_likelihood_is_nonnegative():
    torch.manual_seed(0)
    crf = CRF(num_tags=3)
    emissions = torch.randn(4, 6, 3)
    tags = torch.randint(0, 3, (4, 6))
    mask = torch.ones(4, 6, dtype=torch.bool)

    loss = crf.neg_log_likelihood(emissions, tags, mask)
    # log_z (log of a sum over all paths, including the gold path) is always
    # >= the gold path's own score, so NLL = log_z - gold_score >= 0.
    assert loss.item() >= -1e-4


def test_decode_respects_mask_and_shape():
    torch.manual_seed(0)
    crf = CRF(num_tags=3)
    emissions = torch.randn(2, 5, 3)
    mask = torch.tensor([
        [True, True, True, False, False],
        [True, True, True, True, True],
    ])

    decoded = crf.decode(emissions, mask)
    assert decoded.shape == (2, 5)
    # Padded positions are left at the default fill value (0).
    assert torch.all(decoded[0, 3:] == 0)


def test_decode_finds_a_higher_or_equal_scoring_path_than_a_random_one():
    """Sanity check that Viterbi decoding isn't just returning an arbitrary
    sequence: a random alternative tag sequence should never outscore it."""
    torch.manual_seed(1)
    crf = CRF(num_tags=3)
    emissions = torch.randn(3, 7, 3)
    mask = torch.ones(3, 7, dtype=torch.bool)

    decoded = crf.decode(emissions, mask)
    decoded_score = crf._sequence_score(emissions, decoded, mask)

    random_tags = torch.randint(0, 3, (3, 7))
    random_score = crf._sequence_score(emissions, random_tags, mask)

    assert torch.all(decoded_score >= random_score - 1e-4)


def test_gradients_flow_through_neg_log_likelihood():
    crf = CRF(num_tags=3)
    emissions = torch.randn(2, 4, 3, requires_grad=True)
    tags = torch.randint(0, 3, (2, 4))
    mask = torch.ones(2, 4, dtype=torch.bool)

    loss = crf.neg_log_likelihood(emissions, tags, mask)
    loss.backward()

    assert emissions.grad is not None
    assert torch.isfinite(emissions.grad).all()
    assert crf.transitions.grad is not None
