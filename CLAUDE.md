# CLAUDE.md - Multi-label vulnerability classifier for FHEVM smart contracts

## Research context

This codebase builds and compares four deep learning architectures for detecting vulnerabilities in confidential smart contracts built on the FHEVM framework (Zama). Each contract is scored against three labels from the Smart Contract OWASP Top 10:

- `ACL`: ACL Misconfiguration
- `AOU`: Arithmetic Overflow/Underflow
- `CBR`: Callback Replay

This is a multi-label problem, not multi-class. A contract can carry zero, one, two, or all three labels at once. A contract with no vulnerability has the label vector `[0, 0, 0]`.

Reference material:

- FHEVM documentation: https://docs.zama.org/protocol/solidity-guides
- OpenZeppelin's FHEVM security audit writeup: https://www.openzeppelin.com/news/a-developers-guide-to-fhevm-security

## Dataset

The dataset is four CSV files: train and test, each split into an X file (input) and a y file (labels).

```
dataset/
├── X_train.csv
├── y_train.csv
├── X_test.csv
└── y_test.csv
```

### X_train.csv / X_test.csv

One row per contract.

| column | type | description |
|---|---|---|
| `id` | string/int | contract identifier. Keep it if available so contracts stay traceable through augmentation. |
| `opcode_sequence` | string | disassembled EVM opcode sequence as a single space-separated string, for example `"PUSH1 MSTORE CALLDATASIZE JUMPI PUSH2 ..."` |

Sequence length varies per contract. Keep it variable-length at load time. Padding and truncation happen later, during feature extraction, not in the loader.

### y_train.csv / y_test.csv

One row per contract, same order as the paired X file.

| column | type | description |
|---|---|---|
| `id` | string/int | must match the `id` in the paired X file, same row |
| `ACL` | int (0/1) | ACL Misconfiguration present |
| `AOU` | int (0/1) | Arithmetic Overflow/Underflow present |
| `CBR` | int (0/1) | Callback Replay present |

A safe contract has `ACL = AOU = CBR = 0`.

### Alignment and validation rules

- Row `i` in `X_train.csv` corresponds to row `i` in `y_train.csv`. Same for the test split.
- The loader asserts `len(X_train) == len(y_train)` and `len(X_test) == len(y_test)`, and checks that `id` columns match row by row when present.
- Never combine train and test rows when fitting TF-IDF, Word2Vec, or SecBERT. Fit only on train, then transform both splits.
- Before training, print the label distribution per split (counts for each of the 8 possible `[ACL, AOU, CBR]` combinations). Some combinations are rare because of how the dataset was augmented, and that imbalance is the reason the macro metrics matter as much as the micro ones.

## Repository structure

```
project/
├── CLAUDE.md
├── dataset/
│   ├── X_train.csv
│   ├── y_train.csv
│   ├── X_test.csv
│   └── y_test.csv
├── features/
│   ├── tfidf_vectorizer.pkl
│   ├── word2vec.model
│   ├── X_train_tfidf.npy
│   ├── X_test_tfidf.npy
│   ├── X_train_w2v_seq.npy
│   ├── X_test_w2v_seq.npy
│   ├── X_train_secbert.npy
│   ├── X_test_secbert.npy
│   └── meta.json
├── notebooks/
│   ├── 00_feature_extraction.ipynb
│   ├── 01_lstm.ipynb
│   ├── 02_bilstm.ipynb
│   ├── 03_bigru.ipynb
│   └── 04_bilstm_att.ipynb
├── src/
│   ├── data.py
│   ├── features.py
│   ├── models.py
│   └── metrics.py
├── configs/
│   ├── lstm.yaml
│   ├── bilstm.yaml
│   ├── bigru.yaml
│   └── bilstm_att.yaml
└── results/
    ├── lstm/
    ├── bilstm/
    ├── bigru/
    └── bilstm_att/
```

Each model gets its own notebook so the four can be run and reviewed independently, but they share the same `src/` modules for data loading, feature loading, the output head, and metrics, so the comparison stays apples-to-apples. All notebooks are written and run on Kaggle, with a P100 or T4 GPU accelerator.

## Step 1: feature extraction notebook (00_feature_extraction.ipynb)

Run this once. It turns `opcode_sequence` strings into the three feature representations and caches them under `features/`, so the four model notebooks never recompute TF-IDF, Word2Vec, or SecBERT.

1. **Load and validate.** Load `X_train.csv`, `y_train.csv`, `X_test.csv`, `y_test.csv`. Run the alignment checks described above. Tokenize `opcode_sequence` by whitespace into a list of opcode mnemonics per contract.

2. **TF-IDF**
   - `TfidfVectorizer` with a custom tokenizer/analyzer that treats each opcode mnemonic as one token (do not split on characters), `ngram_range=(1, 2)`, `max_features=1000`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`.
   - EVM has only about 110 distinct opcodes, so the raw bigram space is small and most of it is noise that shows up in one or two contracts. `min_df` drops those rare bigrams, `max_df` drops the ones present in nearly every contract (no signal either way), and `sublinear_tf` keeps a long run of repeated opcodes from dominating the vector. 5000 features was mostly empty columns the classifier could memorize, so 1000 is the cap now.
   - Fit on `X_train` tokens only, transform both `X_train` and `X_test`.
   - Save the fitted vectorizer to `tfidf_vectorizer.pkl` and the matrices to `X_train_tfidf.npy` / `X_test_tfidf.npy`, shape `(n_samples, tfidf_vocab_size)`.

3. **Word2Vec**
   - Train a skip-gram model (`sg=1`), `vector_size=128`, on the tokenized `X_train` opcode sequences only.
   - EVM has roughly 140 mnemonics plus any FHEVM-specific pseudo-opcodes, so a small vocabulary with `min_count=1` is reasonable. Pick `window` accordingly (5 is a sensible starting point).
   - Save the trained model to `word2vec.model`.
   - For both splits, map each opcode token to its 128-dim embedding, giving a `(T, 128)` array per contract where `T` is the sequence length. Pick `max_seq_len` (for example the 95th percentile of train sequence lengths), then pad or truncate every sequence to that length. Save `X_train_w2v_seq.npy` / `X_test_w2v_seq.npy`, shape `(n_samples, max_seq_len, 128)`. Also save the true (pre-padding) lengths, since the RNN models need them for packing and masking.
   - Opcodes seen in test but not in train (should be rare on a fixed EVM opcode set) map to a zero vector.
   - The embedding is a warm start, not a fixed lookup. The model loads these vectors with `freeze=False`, so they keep adjusting during training at a smaller learning rate and with no weight decay. The vocabulary is tiny, so this adds almost nothing to the parameter count.
   - At training time the model drops whole token vectors after the lookup (`Dropout(0.1)` over the embedded sequence). When the augmented sequences are near-copies of their originals, the model can otherwise win on train by keying on one exact opcode being present; dropping tokens removes that crutch and is the regularizer that matters most for this dataset.

4. **SecBERT**
   - Load a pretrained SecBERT encoder (for example `jackaduma/SecBERT` from Hugging Face).
   - For each contract, slide a window over the opcode sequence (window size 512, stride 256), encode each window, mean-pool the token embeddings within a window, then mean-pool across windows to get one 768-dim vector per contract.
   - SecBERT runs in inference mode only, no gradient, since it produces a precomputed feature shared by all four notebooks. This step is the slowest part of the pipeline. Run it on the GPU, batch the windows, and use `torch.cuda.amp.autocast()` to halve the memory footprint on a T4.
   - Save `X_train_secbert.npy` / `X_test_secbert.npy`, shape `(n_samples, 768)`.
   - Standardize the 768 dims with a `StandardScaler` fit on train only, then apply the same shift and scale to test. The dims come out on very different scales and the head sends them through a `Linear` before any LayerNorm, so without this a few high-variance dims would dominate that projection. Zero-variance dims (for example when SecBERT is skipped and the block is all zeros) are left untouched.

5. **Save metadata.** Write `meta.json` with `max_seq_len`, `tfidf_vocab_size`, `w2v_dim`, `secbert_dim`, and the opcode vocabulary from Word2Vec, so the model notebooks load consistent dimensions without recomputation.

## Step 2: model notebooks

Notebooks `01_lstm.ipynb` through `04_bilstm_att.ipynb` follow the same outline. Only the encoder block (section 4) differs between them.

### Notebook outline

1. **Setup.** Imports, set the random seed (numpy, torch, python `random`) from the model's config file. Set the device:
   ```python
   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   ```
   On Kaggle this resolves to a P100 or T4. Both have 16 GB of VRAM, which is enough for batch size 32 with these feature sizes; if a notebook is run on a T4 with `torch.cuda.amp` enabled, training time drops further.

2. **Load data.** Load cached features from `features/` and labels from `dataset/` via `src/data.py`. Build PyTorch `Dataset`/`DataLoader` objects where each batch item is `(tfidf_vec, w2v_seq, seq_len, secbert_vec, y)`.

3. **Train/validation split.** Split a validation set out of train, stratified by label combination where possible, otherwise a fixed random split using the fixed seed. This is for early stopping and checkpoint selection. The test set stays untouched until final evaluation.

4. **Model definition** (architecture-specific, see below). All four models implement the same interface: `forward(tfidf_vec, w2v_seq, seq_len, secbert_vec) -> logits[3]`.

5. **Output head** (identical across all four models, defined once in `src/models.py` and imported, not redefined per notebook):
   - Send each feature block through its own projection first: `Linear(d_block, proj_dim) -> LayerNorm -> ReLU -> Dropout(0.5)`, with the same `proj_dim` (64) for the encoder state, the TF-IDF vector, and the SecBERT vector.
   - Concatenate the three projected blocks (3 * proj_dim) and pass them through `Linear -> LayerNorm -> ReLU -> Dropout(0.5)`.
   - Final linear layer with 3 output units, no activation (raw logits). Output order is fixed: `[ACL, AOU, CBR]`.

   Projecting each block before combining them is the main fix for the head. The blocks have very different widths and scales: TF-IDF is wide and sparse, SecBERT is 768 dense dims, and the recurrent state is whatever the encoder produced. Concatenating the raw blocks and feeding them to one large `Linear` lets the widest block (TF-IDF) set the gradient and pushes the head past four million weights, which a training set of a few thousand contracts will memorize. Sending each block to the same narrow width first puts them on equal footing and brings the whole model down to a few hundred thousand parameters. LayerNorm is used instead of BatchNorm because the batches are small and the validation set is tiny, so per-batch statistics are noisy; LayerNorm normalizes each sample on its own. Dropout is 0.5 here, up from 0.3, since the input is still larger than the dataset is big.

6. **Loss.** `BCEWithLogitsLoss` on the 3 logits against the 3-dim label vector. Each label gets its own sigmoid rather than a softmax over the three, which is what allows more than one label to be active at once, and what lets a contract with `[1, 0, 1]` be scored correctly on both active labels independently of the third.
   - Pass `pos_weight`, computed on the training labels as `neg_count / pos_count` per label, so a missed positive on a rarer label costs as much as the many easy negatives. Without it the loss is dominated by the majority-negative examples and the model leans toward predicting 0.
   - Apply light label smoothing (0.05) to the targets during training only. It pulls the targets a little off 0 and 1 so the model stops driving the logits to extremes on the training labels, which is one of the ways a small dataset overfits.

7. **Optimizer and schedule.**
   - `AdamW` with `weight_decay=3e-4` on everything except the Word2Vec embedding. The decoupled weight decay is the main brake on the head memorizing the training set; the original Adam run had no weight decay at all, which let the weights grow without limit.
   - The Word2Vec embedding goes in its own parameter group at a smaller learning rate (`1e-4`) and no weight decay, so the pretrained opcode vectors drift slowly instead of being overwritten. SecBERT stays a frozen, precomputed feature and contributes no trainable parameters.
   - `lr=1e-3` for the encoder and head. Cosine annealing over the run.
   - Up to 40 epochs, batch size 32, gradients clipped to a maximum norm of 1.
   - Early stopping with patience 8 epochs, monitored on validation macro-F1.

8. **Training loop.** Track train loss plus train and validation F1 (both micro and macro) each epoch, and watch the train-minus-val macro-F1 gap, which is the overfitting signal. Save the checkpoint with the best validation macro-F1 to `results/<model_name>/best_model.pt`. Macro weights each label equally, so it catches a collapse on a rare label that micro would hide behind the common ones.

9. **Test evaluation.** Tune a decision threshold per label on the validation set (a small grid search that maximizes each label's F1), then apply those thresholds to the test set. A flat 0.5 assumes each label fires about half the time, which these do not. Report metrics at both 0.5 and the tuned thresholds so the gain is visible, and never let the test set take part in choosing the thresholds. Use `src/metrics.py` (see below) on the test set. Save metrics to `results/<model_name>/metrics.json` and any plots under `results/<model_name>/`.

10. **Summary cell.** A final markdown cell listing the hyperparameters used, the best epoch, and the headline metrics, so the four notebooks can be compared side by side without rerunning anything.

### Architecture-specific encoder (section 4)

All four models take `w2v_seq` (shape `(batch, max_seq_len, 128)`) as the recurrent input, with `seq_len` used for packing or masking. `tfidf_vec` and `secbert_vec` (768-dim) skip the recurrent encoder and join in the output head, where each is projected to `proj_dim` first. The hidden size `H` is a config value (96), kept consistent across the four configs. The encoders use a single layer; on a dataset this size one layer is easier to regularize than two, and the extra depth was not buying generalization.

The three recurrent models pool over the full output sequence rather than reading a single terminal hidden state. A masked mean-pool plus max-pool runs over every timestep (padding excluded via `seq_len`): mean keeps the overall mix of opcodes, max keeps the single strongest signal, and together they stop an opcode near the start of a long sequence from being forgotten by the time the encoder reaches the end. Pooling adds no recurrent parameters; the only size change is the encoder representation that enters the head, which the per-block projection compresses back down anyway, so it does not meaningfully raise the parameter count or the overfitting risk.

**01_lstm.ipynb (LSTM).** `nn.LSTM(input_size=128, hidden_size=H, num_layers=1, batch_first=True)`, applied to a `pack_padded_sequence` built from `w2v_seq` and `seq_len`. The sequence representation is the masked mean+max pool over all timesteps, dimension `2H`. This is the simplest encoder in the set and acts as the baseline: opcode order matters (a `CALL` immediately followed by a state write looks different from the same opcodes in reverse order), and a plain LSTM is the minimal architecture that reads that order at all. Pooling matters most here, since a unidirectional cell otherwise leans entirely on its last step.

**02_bilstm.ipynb (Bi-LSTM).** `nn.LSTM(..., bidirectional=True)` run over all timesteps, then the same masked mean+max pool over the `2H`-wide outputs, dimension `4H`. Reading the opcode sequence in both directions matters because the opcode that signals a problem (for example a missing ACL check) can sit either before or after the operation it should guard, and a forward-only LSTM only ever sees one of those orderings clearly.

**03_bigru.ipynb (Bi-GRU).** `nn.GRU(..., bidirectional=True)`, same bidirectional setup and mean+max pool as above but with GRU cells (two gates instead of three, no separate cell state), dimension `4H`. This is included as the lighter-weight counterpart to Bi-LSTM: fewer parameters per layer, which on a dataset of roughly a thousand base contracts (plus augmentation) can reduce overfitting without giving up the bidirectional context.

**04_bilstm_att.ipynb (Bi-LSTM-ATT).** `nn.LSTM(..., bidirectional=True)` run over all timesteps, producing `(batch, max_seq_len, 2H)`, followed by attention pooling: a tanh-gated scorer (`Linear(2H, H) -> Tanh -> Linear(H, 1)`) applied at every timestep, softmax over the sequence dimension (masked to `-inf` at padded positions using `seq_len`), then a weighted sum over the `2H`-dim outputs. A masked max-pool branch runs alongside it and is concatenated, dimension `4H`, so the single strongest opcode signal is guaranteed through even if attention spreads its weight. The tanh layer lets the scorer weigh combinations of hidden units rather than a single fixed direction, so it can pick out an opcode that matters only in context. This replaces "the last hidden state summarizes everything" with "the model learns which opcodes in the sequence matter most for this contract." For vulnerability patterns that depend on a small number of specific opcodes located anywhere in a long sequence (a particular `SSTORE`/`CALL` pair for callback replay, for instance), attention pooling avoids the dilution that the last hidden state suffers on long sequences.

## Evaluation metrics

The primary metrics follow the evaluation section of the draft, computed on the test set for all four models:

- **Hamming loss**: the fraction of individual `[ACL, AOU, CBR]` label decisions that are wrong, across all contracts and labels.
- **Exact match ratio**: the fraction of contracts whose entire predicted label set matches the ground truth exactly. This is the strict metric: a contract with one label missed counts as wrong even if the other two labels are correct.
- **Precision, recall, F1**, both micro (pooled across all three labels) and macro (averaged per label), per label and overall. Macro-F1 is the metric used for checkpoint selection and early stopping during training.
- **Jaccard index**: the average overlap between the predicted and true label sets per contract.
- **Micro AUC-ROC**, computed one-vs-rest per label and pooled.
- **Coverage error** and **label ranking average precision (LRAP)**, which evaluate the ranking of the three sigmoid scores rather than the thresholded predictions, and reflect whether the true labels surface near the top of the model's confidence ordering.

For Hamming loss, exact match ratio, precision, recall, F1, and Jaccard index, use the per-label thresholds tuned on the validation set, and report the same metrics at a flat 0.5 alongside them so the gain from tuning is visible. AUC-ROC, coverage error, and LRAP are threshold-free and use the raw sigmoid scores.

As a secondary diagnostic, also compute the one-vs-rest confusion matrix per label, since macro-F1 alone does not show whether errors on a rare label combination are false positives or false negatives.

Produce one comparison table across the four models as the final artifact, either as a notebook cell output or `results/comparison.csv`.

## Coding conventions

- Python 3.10+, PyTorch for all models.
- Hyperparameters (hidden size, learning rate, batch size, epochs, dropout, `max_seq_len` override, seed) live in `configs/<model_name>.yaml`. Notebooks read from there, nothing hardcoded inline in a cell.
- Set the random seed (numpy, torch, python `random`) at the start of every notebook run, from the config.
- `src/data.py`, `src/features.py`, `src/models.py`, `src/metrics.py` are shared and imported by all notebooks. Anything needed by more than one notebook belongs there, not copy-pasted into cells.
- Each model notebook runs standalone end to end given the cached features in `features/` and the dataset CSVs, without depending on the other three notebooks having run first.
- Checkpoints and metrics write to `results/<model_name>/`. On Kaggle, point this at `/kaggle/working/results/<model_name>/` so the files persist as notebook output.