import torch

from models.bilstm_crf_tagger import BiLSTMCRFTagger


def test_forward_emission_shape():
    model = BiLSTMCRFTagger(char_vocab_size=30, num_classes=3, char_embed_dim=8,
                              char_filter_sizes=(2, 3), char_num_filters=4, lstm_hidden_dim=8)
    model.eval()
    char_ids = torch.randint(2, 30, (2, 5, 6))
    mask = torch.ones(2, 5, dtype=torch.bool)

    emissions = model(char_ids, attention_mask=mask)
    assert emissions.shape == (2, 5, 3)


def test_loss_and_predict_run_end_to_end():
    model = BiLSTMCRFTagger(char_vocab_size=30, num_classes=3, char_embed_dim=8,
                              char_filter_sizes=(2, 3), char_num_filters=4, lstm_hidden_dim=8)
    char_ids = torch.randint(2, 30, (2, 5, 6))
    labels = torch.randint(0, 3, (2, 5))
    mask = torch.tensor([[True, True, True, False, False], [True] * 5])

    loss = model.loss(char_ids, labels, mask)
    loss.backward()
    assert torch.isfinite(loss)

    model.eval()
    predictions = model.predict(char_ids, mask)
    assert predictions.shape == (2, 5)
    assert torch.all(predictions[0, 3:] == 0)
