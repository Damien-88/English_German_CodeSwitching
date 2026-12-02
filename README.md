
# English_German_CodeSwitching

### Real-Time English–German Code-Switching Detection Using Lightweight 1D Temporal Convolutional Networks

My capstone research project on detecting real-time English-German code-switching using lightweight 1D Temporal Convolutional Networks.

This repository contains the official implementation and experimentation code for the **Fall 2026 CS 687 Capstone Project**. The project investigates parameter-efficient 1D Temporal Convolutional Networks (1D-TCNs) equipped with character-level CNN feature extractors for real-time token-level language identification in English-German mixed text ("Denglisch").

The project uses the **Denglisch Corpus of German-English Code-Switching** by Osmelak and Wintner (2023), a linguistic resource derived from Reddit interactions containing German-English code-switched text and word-level language annotations.

**Corpus source:** [HaifaCLG/Denglisch – GitHub Repository](https://github.com/HaifaCLG/Denglisch)

**Research publication:** [Osmelak and Wintner (2023) – ACL Anthology](https://aclanthology.org/2023.sigtyp-1.5/)

## Repository Layout

```text
English_German_CodeSwitching/
├── checkpoints/                 # Saved model weights (.pt)
├── denglish_tcn_detector/
│   ├── .vscode/
│   │   └── settings.json
│   ├── data/
│   │   ├── raw/                  # Original Denglisch corpus files
│   │   └── processed/            # Tokenized & mapped JSON/Parquet files
│   ├── src/
│   │   ├── __init__.py
│   │   ├── corpus_converter.py   # Converts the raw Denglisch CSV release into sentence-level JSON
│   │   ├── dataset.py            # PyTorch Dataset & character/token collators
│   │   ├── preprocess.py         # Cleans, validates, and splits the raw corpus
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   ├── char_cnn.py            # Character-level CNN feature extractor
│   │   │   ├── tcn_tagger.py          # 1D Temporal Convolutional Network sequence tagger
│   │   │   ├── crf.py                 # Linear-chain CRF layer (forward algorithm + Viterbi)
│   │   │   └── bilstm_crf_tagger.py   # BiLSTM-CRF baseline (RQ1)
│   │   ├── baselines/
│   │   │   ├── transformer_dataset.py     # WordPiece dataset/label-alignment for the Transformer baseline
│   │   │   ├── train_transformer.py       # Fine-tunes a multilingual Transformer (RQ1)
│   │   │   └── evaluate_transformer.py    # Same metrics/schema as evaluate.py, for direct comparison
│   │   ├── train.py              # Training loop (--model_type tcn|bilstm_crf), mixed precision & logging
│   │   └── evaluate.py           # Classification metrics and benchmarking
│   ├── config.yaml               # Model and training configurations
│   ├── conftest.py               # Adds src/ to sys.path for pytest
│   ├── notebooks/                # Data EDA, cross-model comparison, and trained-model error analysis
│   └── tests/                    # Unit tests for shape checking, padding, and the CRF layer
├── requirements.txt
└── README.md
```

## Project Overview

Standard autoregressive LLMs and heavy Transformer architectures pose latency and memory bottlenecks on resource-constrained edge devices. Recurrent architectures (like BiLSTM-CRF) encounter sequential processing constraints. This project explores whether a lightweight **1D-TCN** can match transformer-level token classification performance ($F_1$-score) while providing superior throughput (tokens/sec) and a reduced memory footprint.

### Target Classification Labels

- **DE**: German tokens and morphologically integrated forms.
- **EN**: English words and loanword insertions.
- **NEUT**: Punctuation, numbers, and neutral symbols.

The original corpus contains more detailed annotation categories, which will be consolidated into these three target labels during preprocessing.

---

## Getting Started

### Prerequisites

- Python 3.10+
- CUDA-enabled GPU (recommended for training)

### Installation

1. Clone the repository and navigate into the workspace:

   ```bash
   git clone https://github.com/Damien-88/English_German_CodeSwitching.git
   cd English_German_CodeSwitching
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Move into the project source directory, where the preprocessing, training, and evaluation scripts live:

   ```bash
   cd denglish_tcn_detector
   ```

---

## Project Architecture

```text
Input Sentence
      |
      v
   Tokenizer
      |
      v
 Character Embedding
      |
      v
[Character-Level CNN]
      |
      v
[1D Causal Dilated TCN]
      |
      v
 Linear + Softmax Tagging
      |
      v
 [DE, EN, NEUT]
```

- **Character-Level CNN (`src/models/char_cnn.py`)**: Extracts subword features, prefixes, and suffixes to handle productive compounding (*Komposita*) and mixed morphology (e.g., *mergen*). It uses character embeddings, convolutional filters of sizes 2, 3, and 4, and global max pooling to produce fixed-size token representations.
- **1D-TCN Backbone (`src/models/tcn_tagger.py`)**: Utilizes causal convolutions, dilation factors, and residual blocks to widen the receptive field without sequential inference bottlenecks.

### Initial TCN Configuration

The proposed initial architecture uses the following configurations:

| Parameter | Initial Configuration |
|---|---|
| Residual blocks | 4 |
| Convolutional layers per block | 2 |
| Kernel size | 3 |
| Channels per block | 128 |
| Dilation rates | 1, 2, 4, 8 |
| Dropout rate | 0.2 |
| Activation | ReLU |
| Weight normalization | Enabled |
| Residual connections | Enabled |

The resulting theoretical receptive field is 61 tokens, allowing the model to incorporate information from the current token and up to 60 preceding tokens.

### Baselines (RQ1)

Two baselines share the project's data pipeline and evaluation metrics so results are directly comparable to the 1D-TCN tagger:

- **BiLSTM-CRF (`src/models/bilstm_crf_tagger.py`)**: the same `CharCNN` feature extractor feeding a bidirectional LSTM and a linear-chain CRF decoding layer (`src/models/crf.py`, implemented directly in PyTorch), representing the recurrent architecture class (Huang et al., 2015) the paper contrasts the TCN against.
- **Transformer (`src/baselines/`)**: fine-tunes a pretrained multilingual Transformer (`distilbert-base-multilingual-cased` by default — a distilled mBERT used in place of full mBERT/tsBERT to keep CPU fine-tuning time tractable) for the same token-classification task via Hugging Face `transformers`.

---

## Usage

All commands below are run from `denglish_tcn_detector/` (see Installation step 4).

### Data Acquisition

The raw Denglisch Corpus files are **not** committed to this repository (they belong to Osmelak & Wintner, 2023). Download the manually annotated, "collapsed"-scheme release from the authors' GitHub repository and place it under `data/raw/`:

```bash
curl -L -o data/raw/Manu_corpus_collapsed.csv.zip https://raw.githubusercontent.com/HaifaCLG/Denglisch/main/corpus/Manu_corpus_collapsed.csv.zip
unzip data/raw/Manu_corpus_collapsed.csv.zip -d data/raw/
```

The larger, automatically annotated `corpus_collapsed.csv.zip` (~5M tokens) can be used the same way to grow the training split; see Section 5.3 of the project paper for the rationale behind prioritizing the manually annotated subset for validation/testing.

### Corpus Conversion

`src/corpus_converter.py` converts the official per-token CSV release (columns `source, user_name, sen_id, sen_num, token, categ`) into the sentence-level JSON format `preprocess.py` expects. It groups tokens into sentences by `(source, sen_id, sen_num)`, tags every sentence with a `comment_id` (`source:sen_id`) so comments never leak across splits, maps the corpus's collapsed annotation scheme onto the project's three target labels, and excludes tokens with no reliable single-language assignment:

| Original category | Meaning | Target label |
|---|---|---|
| `D`, `SD` | German / Shared-German | `DE` |
| `E`, `SE` | English / Shared-English | `EN` |
| `O` | Punctuation, numbers, symbols | `NEUT` |
| `M`, `SO` | Mixed morphology / Shared-Other (ambiguous) | *excluded* |

```bash
python src/corpus_converter.py --input data/raw/Manu_corpus_collapsed.csv --output data/raw/denglisch.json
```

The script logs the number of sentences/tokens retained and a full breakdown of excluded tokens by original category, as required by the paper's data-preparation methodology.

### Preprocessing

To clean the raw Denglisch corpus, map the original annotations to the project's three target labels, split the dataset into training, validation, and test subsets, and build the character vocabulary:

```bash
python src/preprocess.py --raw_data data/raw/denglisch.json --output_dir data/processed --train_ratio 0.8 --val_ratio 0.1 --test_ratio 0.1
```

The dataset will be divided into:

- Training: 80%
- Validation: 10%
- Testing: 10%

When the input records carry a `comment_id` (as produced by `corpus_converter.py`), the split is performed at the comment level so that all sentences from the same Reddit comment stay in the same split, preventing data leakage. A fixed random seed is used throughout to support reproducibility.

### Training

To train the 1D-TCN model on preprocessed Denglisch corpus data:

```bash
python src/train.py --data_dir data/processed --epochs 10 --batch_size 64 --lr 1e-3
```

The initial training configuration uses 10 epochs, a batch size of 64, a learning rate of 0.001, and the Adam optimizer, all overridable via `config.yaml` or the corresponding CLI flags. Mixed-precision training is enabled automatically on CUDA devices. The checkpoint with the best validation macro-F1 is saved to `../checkpoints/best_tcn.pt` along with the character vocabulary, label map, and architecture hyperparameters needed to reload it. Pass `--no_char_cnn` to run the character-CNN ablation described in RQ2 (saved separately to `../checkpoints/best_tcn_no_charcnn.pt`).

To train the **BiLSTM-CRF baseline** (RQ1) with the same data pipeline and CLI:

```bash
python src/train.py --model_type bilstm_crf --data_dir data/processed --epochs 10 --batch_size 64 --lr 1e-3
```

To fine-tune the **Transformer baseline** (RQ1):

```bash
python src/baselines/train_transformer.py --data_dir data/processed --epochs 5 --batch_size 16 --lr 2e-5
```

Transformer fine-tuning uses a much smaller learning rate and fewer epochs than the from-scratch models, matching standard BERT-family fine-tuning practice. The checkpoint (model + tokenizer + `training_metadata.json`) is saved to `../checkpoints/best_transformer/`.

`src/train.py` also accepts `--dropout`, `--tcn_channels` (TCN only), and `--lstm_hidden_dim` (BiLSTM-CRF only) to override `config.yaml` for hyperparameter tuning (see Analysis → Hyperparameter Tuning below); `src/baselines/train_transformer.py`'s `--lr` serves the same purpose for the Transformer baseline.

### Evaluation & Benchmarking

To evaluate token classification performance and measure inference throughput (tokens/sec):

```bash
python src/evaluate.py --checkpoint ../checkpoints/best_tcn.pt --test_data data/processed/test.json
```

`evaluate.py` dispatches on the checkpoint's saved `model_type`, so the same command evaluates either the TCN or BiLSTM-CRF checkpoints. For the Transformer baseline, use the matching script:

```bash
python src/baselines/evaluate_transformer.py --checkpoint ../checkpoints/best_transformer --test_data data/processed/test.json
```

The evaluation reports:

- Overall accuracy
- Per-class precision, recall, and F1-score
- Macro-F1
- Weighted-F1
- Confusion matrix
- Inference throughput (tokens/sec)
- Memory consumption (peak GPU memory, or resident set size on CPU)

A full JSON report using the same schema across all models is also written next to the checkpoint (e.g. `../checkpoints/best_tcn_eval_report.json`), enabling direct comparison across runs/baselines (see Analysis below).

### Testing

Unit tests cover tensor shapes, padding/masking behavior, causal-convolution correctness, the CRF layer (non-negative NLL, Viterbi decoding, gradient flow), label mapping, and comment-level data-leakage prevention:

```bash
python -m pytest tests
```

---

## Analysis

This section reports what was actually observed when the pipeline was run end-to-end on the
manually annotated Denglisch Corpus subset (`Manu_corpus_collapsed.csv`), combining the
exploratory/error-analysis notebooks (`notebooks/data_inspection.ipynb`, `notebooks/data_analysis.ipynb`,
`notebooks/model_error_analysis.ipynb`, `notebooks/model_comparison.ipynb`) with real training/evaluation runs of all four models
(TCN, char-CNN-ablated TCN, BiLSTM-CRF, Transformer). It is purely descriptive; interpretation of
what these numbers mean for the research questions is left to the Findings/Conclusion/Future Work
sections (to follow).

### Raw Corpus Composition

The manually annotated subset contains 75,013 token rows across 34 subreddit sources, grouped into
962 unique Reddit comments and ~4,202 sentences — closely matching the ~950 comments/~4,200
sentences reported by Osmelak & Wintner (2023). Under the corpus's collapsed annotation scheme,
token counts are:

| Category | Meaning | Count |
|---|---|---|
| `E` | English | 29,918 |
| `D` | German | 29,730 |
| `O` | Other (punctuation/numbers) | 12,505 |
| `SO` | Shared-Other (ambiguous) | 1,108 |
| `SD` | Shared-German | 807 |
| `SE` | Shared-English | 699 |
| `M` | Mixed morphology (ambiguous) | 246 |

### Corpus Conversion (`corpus_converter.py`)

Mapping these onto the project's `DE`/`EN`/`NEUT` labels and excluding the two ambiguous
categories (`M`, `SO`) retains 73,656 of 75,010 non-empty tokens (98.19%), with 1,354 tokens
(1.81%) excluded as having no reliable single-language assignment. The resulting label
distribution is close to balanced between the two languages: `EN` 30,617, `DE` 30,537, `NEUT`
12,502. 1,509 of 4,202 sentences (35.9%) contain both German and English tokens, confirming the
corpus is a genuine code-switching resource rather than one dominated by monolingual segments.

### Processed Dataset Integrity (Train/Val/Test)

| Split | Sentences | Tokens | Unique comments | DE % | EN % | NEUT % |
|---|---|---|---|---|---|---|
| train | 3,347 | 59,196 | 769 | 41.07 | 41.77 | 17.16 |
| val | 405 | 7,042 | 96 | 45.12 | 39.38 | 15.51 |
| test | 449 | 7,418 | 97 | 41.09 | 42.05 | 16.86 |

- **No comment-level leakage**: the 769/96/97 comment sets are pairwise disjoint, and combined
  split tokens (73,656) reconcile exactly with the converter's retained-token count.
- **Label balance holds across splits**: the random comment-level split did not introduce a
  meaningful label-distribution skew between train/val/test.
- **Token length is well covered** by `max_word_len=20`: mean token length is 4.6 characters, and
  only 0.40% of training tokens are long enough to be truncated.
- **Character vocabulary** (159 entries, including `<PAD>`/`<UNK>`) covers ASCII letters/digits/
  punctuation, German-specific letters (`ä ö ü ß Ä Ö Ü`), and a long tail of other Unicode (emoji,
  accented loanwords) present in the Reddit text. Out-of-vocabulary character rates on val/test are
  negligible (0.040% / 0.012%), so `<UNK>` fallback is rarely exercised.
- **Code-switching density** is consistent across splits (31.6–36.5% of sentences mix DE/EN),
  averaging 2.3–2.7 switch points per code-switched sentence — short, localized switches rather
  than pervasive mixing, matching Osmelak & Wintner's (2023) characterization of the corpus.

### Training & Evaluation Results

Four models were trained and evaluated on the same preprocessed splits with a shared evaluation harness: the full 1D-TCN (10 epochs, the paper's default configuration), the char-CNN-ablated TCN (RQ2, identical config/epochs), a BiLSTM-CRF baseline (RQ1, same char pipeline, 10 epochs), and a fine-tuned multilingual Transformer baseline (RQ1, `distilbert-base-multilingual-cased`, 5 epochs). All numbers below are on the held-out test split; full per-class reports live in `checkpoints/<name>_eval_report.json`, and `notebooks/model_comparison.ipynb` renders all of the comparisons below (plus per-class F1 charts, row-normalized confusion-matrix heatmaps for all four models, and a quality-vs-throughput efficiency-frontier plot) directly from those reports.

| Model | Accuracy | Macro-F1 | Weighted-F1 | Throughput (tok/s, CPU) | Peak RSS (MB) | Parameters |
|---|---|---|---|---|---|---|
| **1D-TCN (full)** | 96.82% | 0.9705 | 0.9682 | **15,681** | 632 | 468,643 |
| 1D-TCN (no char-CNN, RQ2 ablation) | 94.53% | 0.9532 | 0.9453 | 28,999 | 1,267 | 475,459 |
| BiLSTM-CRF (RQ1) | **97.95%** | **0.9810** | **0.9795** | 12,977 | 605 | 354,226 |
| Transformer / DistilmBERT (RQ1) | 98.94% | 0.9892 | 0.9894 | 657 | 903 | 134,736,387 |

**RQ1 — TCN vs. BiLSTM-CRF vs. Transformer:** the Transformer baseline reaches the highest accuracy (98.94%), with BiLSTM-CRF close behind (97.95%) and the TCN slightly lower (96.82%). All three are within ~2 points of each other on quality.

**RQ3 — throughput/memory trade-off:** the TCN's CPU throughput (15,681 tok/s) is **~24x faster** than the Transformer baseline (657 tok/s) for a ~1.2-point accuracy cost, and is also ~21% faster than BiLSTM-CRF at comparable memory. The Transformer has ~287x more parameters than the TCN. This is the trade-off the paper's motivation anticipated: the TCN is not the most accurate model, but it is by far the most throughput-efficient, with BiLSTM-CRF landing in between on both axes.

**RQ2 — character-CNN ablation:** removing the char-CNN costs 2.3 accuracy points / 1.7 macro-F1 points, confirming it provides a real, measurable benefit on top of the backbone. `notebooks/model_error_analysis.ipynb` traces *why*: the ablated model's error rate rises sharply with token length (2.9% for 1–3 characters → 10.5% for 11+ characters) while the full model's stays much flatter (2.0% → 5.0%), and 256 tokens (3.45% of all test tokens, averaging 6.5 characters vs. 4.5 overall) are correctly classified only when the char-CNN is present — concrete evidence the character-level features specifically help with longer, morphologically complex tokens (German compounds, inflected forms) rather than uniformly across all tokens.

Confusion matrix for the full TCN (rows = true, columns = predicted; order `DE, EN, NEUT`):

```text
          pred DE  pred EN  pred NEUT
true DE      2921      108         19
true EN        77     3025         17
true NEUT       4       11       1236
```

The dominant error mode is still DE↔EN confusion rather than confusion with `NEUT` (which is classified almost perfectly), consistent with prior work (Sterner & Teufel, 2023) identifying shared vocabulary and code-switch boundaries — not clearly monolingual tokens — as the primary difficulty in German-English language identification. `notebooks/model_error_analysis.ipynb` confirms this directly: tokens sitting at a DE↔EN switch point are far more error-prone (71.96% accuracy) than tokens inside a monolingual run (97.76% accuracy), for both the full and ablated models — and this pattern holds for BiLSTM-CRF (75.39% vs. 99.06%) and the Transformer (94.04% vs. 99.33%) too, confirming switch-boundary difficulty is a property of the task rather than an artifact of any one architecture. The same notebook section also shows the Transformer is dramatically more robust to token length than any from-scratch model (its subword tokenization decomposes long/compound tokens into familiar pretrained pieces), and identifies 78 test tokens (mostly proper nouns and shared vocabulary like *Kita*, *Obama*, *Hacker*, *Ubisoft*) that only the Transformer classifies correctly — concrete evidence of what pretrained multilingual knowledge contributes beyond what either from-scratch architecture learns from this corpus alone.

### Hyperparameter Tuning

The results above use the paper's initial/default configuration for every model. To check whether those defaults were leaving accuracy on the table, a bounded, staged hyperparameter search (learning rate → dropout → width, each stage keeping the previous stage's winner) was run for all four models, scored by validation macro-F1: a reduced-epoch sweep (5 epochs for the from-scratch TCN/BiLSTM-CRF, 2 epochs for the already-fast-converging Transformer) to rank candidates cheaply, then a full retrain of the winning configuration at the normal epoch count. This is reported as an **additional** study — the tuned checkpoints are saved separately (`checkpoints/best_<model>_tuned.pt` / `best_transformer_tuned/`) and do **not** replace the default-config numbers reported above or elsewhere in this README/the notebooks, so none of the previously-documented analysis needs to change.

| Model | Config | Accuracy | Macro-F1 | Best hyperparameters found |
|---|---|---|---|---|
| 1D-TCN | default | 96.82% | 0.9705 | `lr=1e-3, dropout=0.2, tcn_channels=128` |
| 1D-TCN | **tuned** | **97.06%** | **0.9728** | `lr=2e-3, dropout=0.3, tcn_channels=128` |
| BiLSTM-CRF | default | 97.95% | 0.9810 | `lr=1e-3, dropout=0.2, lstm_hidden_dim=128` |
| BiLSTM-CRF | **tuned** | **98.44%** | **0.9858** | `lr=2e-3, dropout=0.1, lstm_hidden_dim=128` |
| Transformer | default | 98.94% | 0.9892 | `lr=2e-5` |
| Transformer | **tuned** | 99.05% | 0.9897 | `lr=3e-5` |

The three models respond very differently to tuning: the TCN gains modestly (+0.23 macro-F1 points) from a higher learning rate and more dropout; BiLSTM-CRF gains the most (+0.48 points) from a higher learning rate and *less* dropout, closing most of the quality gap with the Transformer baseline while remaining ~21x faster on CPU; the Transformer barely moves (+0.05 points) and its tuned and default runs converge to the same validation macro-F1 (0.9941), indicating it was already near its ceiling on this corpus size regardless of which of the tested learning rates was used. Channel/hidden-dimension width changes did not improve either from-scratch model over the default 128, suggesting the bottleneck for both was optimization (learning rate/regularization) rather than capacity. Full per-config sweep results are saved in `checkpoints/tuning/*_sweep_results.json` for reproducibility.

### Qualitative Analysis of Excluded (Ambiguous) Tokens

`notebooks/data_inspection.ipynb` additionally runs the trained TCN on the 1,354 tokens excluded from training (`M`/`SO` categories) to see how it behaves on inherently ambiguous input it never saw labels for. The model still must commit to one of DE/EN/NEUT at inference time: it predicts `EN` for 735 of 1,108 `SO` (shared-other) tokens and `DE` for 157 of 246 `M` (mixed-morphology) tokens — plausible given the example excluded tokens (`etc`, `PKK`, `EU`, `TV`, `Dr.` for `SO`; blended forms for `M`), but these predictions have no ground truth to validate against and are reported only as a qualitative characterization of model behavior.

---

## Research Questions Addressed

- **RQ1**: TCN vs. BiLSTM-CRF vs. Transformer $F_1$-score comparison. **Addressed**: Transformer (DistilmBERT) 0.9892 macro-F1 > BiLSTM-CRF 0.9810 > TCN 0.9705 — all three within ~2 points, with the TCN trading some accuracy for throughput (see RQ3). Train via `src/train.py --model_type {tcn,bilstm_crf}` and `src/baselines/train_transformer.py`; see `notebooks/model_comparison.ipynb` for the full visual comparison.
- **RQ2**: Impact of character-level CNN extraction on complex word boundaries (e.g., German-English compounds). **Addressed**: removing the char-CNN (`--no_char_cnn`) costs 1.7 macro-F1 points overall, with the gap concentrated in longer tokens and 256 test tokens (avg. 6.5 characters) only classified correctly when the char-CNN is present — see `notebooks/model_error_analysis.ipynb`.
- **RQ3**: Throughput and memory footprint trade-offs on low-latency streaming pipelines. **Addressed**: the TCN is ~24x faster than the Transformer baseline on CPU (15,681 vs. 657 tokens/sec) for a ~2-point accuracy cost, and ~21% faster than BiLSTM-CRF at comparable memory, reported by `src/evaluate.py` / `src/baselines/evaluate_transformer.py` and visualized in `notebooks/model_comparison.ipynb`.

---

## References

Osmelak, D., & Wintner, S. (2023). The Denglisch corpus of German-English code-switching. *Proceedings of the 5th Workshop on Research in Computational Linguistic Typology and Multilingual NLP*, 42–51. https://doi.org/10.18653/v1/2023.sigtyp-1.5

---

## License

This project is developed for academic research under the City University of Seattle CS 687 Capstone curriculum.