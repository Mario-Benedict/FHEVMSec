"""
Run this once to (re)generate the 4 Kaggle notebooks:
    python generate_notebooks.py

Each notebook is standalone, with no imports from external files.
Upload your 4 CSVs as a Kaggle dataset, then drop any notebook in and run.

Memory note: Word2Vec is stored as an integer token-id array (N, max_len) plus
an nn.Embedding lookup, NOT a dense (N, max_len, 128) float array. For 5000+
token sequences the dense version runs to tens of GB and kills the kernel.
"""

import json
from pathlib import Path

OUT = Path("notebooks")
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def md(text):
    return {"cell_type": "markdown", "metadata": {},
            "source": text.strip()}

def code(text):
    return {"cell_type": "code", "execution_count": None,
            "metadata": {}, "outputs": [], "source": text.strip()}

def notebook(*cells):
    return {
        "cells": list(cells),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }

# ---------------------------------------------------------------------------
# Shared cells (same in all 4 notebooks)
# ---------------------------------------------------------------------------

CELL_INSTALL = """\
import subprocess
subprocess.run(['pip', 'install', '-q', 'gensim'], check=True)
print('gensim installed')
"""

CELL_IMPORTS = """\
import os, json, random, pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

SEED = CFG['seed']
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', device)
os.makedirs(CFG['results_dir'], exist_ok=True)
"""

CELL_UTILS = """\
# ---------------------------------------------------------------------------
# Data
#
# Column names are auto-detected so the notebook works with either schema:
#   opcodes : 'opcode_sequence' or 'opcode'
#   labels  : ['ACL','AOU','CBR'] or
#             ['acl_misconfig','arithmetic_overflow_underflow','callback_replay']
# Output label order is always [ACL, AOU, CBR].
# ---------------------------------------------------------------------------

def _opcode_col(df):
    for c in ['opcode_sequence', 'opcode', 'opcodes', 'bytecode']:
        if c in df.columns:
            return c
    for c in df.columns:           # fallback: first non-id column
        if c != 'id':
            return c
    raise ValueError(f'no opcode column found in {list(df.columns)}')

def _label_cols(df):
    for cols in (['ACL', 'AOU', 'CBR'],
                 ['acl_misconfig', 'arithmetic_overflow_underflow', 'callback_replay']):
        if all(c in df.columns for c in cols):
            return cols
    cols = [c for c in df.columns if c != 'id']   # fallback: assume ACL,AOU,CBR order
    assert len(cols) == 3, f'expected 3 label columns, got {cols}'
    return cols

def load_raw(dataset_dir):
    d = Path(dataset_dir)
    X_tr = pd.read_csv(d / 'X_train.csv')
    y_tr = pd.read_csv(d / 'y_train.csv')
    X_va = pd.read_csv(d / 'X_val.csv')
    y_va = pd.read_csv(d / 'y_val.csv')
    X_te = pd.read_csv(d / 'X_test.csv')
    y_te = pd.read_csv(d / 'y_test.csv')

    assert len(X_tr) == len(y_tr), f'row mismatch train: {len(X_tr)} vs {len(y_tr)}'
    assert len(X_va) == len(y_va), f'row mismatch val: {len(X_va)} vs {len(y_va)}'
    assert len(X_te) == len(y_te), f'row mismatch test: {len(X_te)} vs {len(y_te)}'
    if 'id' in X_tr.columns and 'id' in y_tr.columns:
        assert (X_tr['id'].values == y_tr['id'].values).all(), 'id mismatch in train'
        assert (X_va['id'].values == y_va['id'].values).all(), 'id mismatch in val'
        assert (X_te['id'].values == y_te['id'].values).all(), 'id mismatch in test'

    lc = _label_cols(y_tr)
    print(f'opcode column: {_opcode_col(X_tr)!r}   label columns: {lc}')
    y_tr_arr = y_tr[lc].values.astype(np.float32)
    y_va_arr = y_va[lc].values.astype(np.float32)
    y_te_arr = y_te[lc].values.astype(np.float32)

    for arr, split in [(y_tr_arr, 'train'), (y_va_arr, 'val'), (y_te_arr, 'test')]:
        counts = {}
        for row in arr.astype(int):
            k = tuple(row)
            counts[k] = counts.get(k, 0) + 1
        print(f'label counts ({split}, n={len(arr)}):')
        for k, v in sorted(counts.items()):
            print(f'  ACL={k[0]} AOU={k[1]} CBR={k[2]}: {v}')

    return X_tr, y_tr_arr, X_va, y_va_arr, X_te, y_te_arr

def tokenize(X):
    return [str(s).split() for s in X[_opcode_col(X)]]

# ---------------------------------------------------------------------------
# Dataset / DataLoader  (w holds integer token ids, not dense vectors)
# ---------------------------------------------------------------------------

class OpcodeDataset(Dataset):
    def __init__(self, tfidf, ids, lens, secbert, y):
        self.t = torch.from_numpy(tfidf.astype(np.float32))
        self.w = torch.from_numpy(ids.astype(np.int64))
        self.l = torch.from_numpy(lens.astype(np.int64))
        self.s = torch.from_numpy(secbert.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.t[i], self.w[i], self.l[i], self.s[i], self.y[i]

def make_loaders(data_tr, data_val, data_te, bs):
    return (
        DataLoader(OpcodeDataset(*data_tr),  bs, shuffle=True),
        DataLoader(OpcodeDataset(*data_val), bs, shuffle=False),
        DataLoader(OpcodeDataset(*data_te),  bs, shuffle=False),
    )

# ---------------------------------------------------------------------------
# TF-IDF
# ---------------------------------------------------------------------------

def build_tfidf(seqs, max_features=1000):
    # EVM has only ~110 opcode mnemonics, so the raw bigram space is small and
    # most of it is noise that appears in one or two contracts. min_df drops the
    # rare bigrams, max_df drops the ones in nearly every contract (no signal),
    # and sublinear_tf dampens runs of repeated opcodes so a long PUSH/DUP stretch
    # does not swamp the vector. 1000 features is plenty for this vocabulary;
    # 5000 was mostly empty columns the head could overfit to.
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(
        tokenizer=str.split, analyzer='word',
        ngram_range=(1, 2), max_features=max_features, token_pattern=None,
        min_df=2, max_df=0.95, sublinear_tf=True,
    )
    vec.fit([' '.join(t) for t in seqs])
    return vec

def apply_tfidf(vec, seqs):
    return vec.transform([' '.join(t) for t in seqs]).toarray().astype(np.float32)

# ---------------------------------------------------------------------------
# Word2Vec  ->  integer token-id array + embedding matrix
#
# We do NOT build a dense (N, max_len, 128) float array. For 5000+ token
# sequences that runs to tens of GB and kills the kernel during the train/val
# slice. Instead we store (N, max_len) int64 token ids (~100x smaller) and let
# an nn.Embedding do the 128-d lookup on the GPU per batch. Same numbers.
# ---------------------------------------------------------------------------

def build_w2v(seqs, dim=128, window=5):
    from gensim.models import Word2Vec
    return Word2Vec(sentences=seqs, vector_size=dim, window=window,
                    sg=1, min_count=1, workers=4)

def build_embedding(model, dim=128):
    # id 0 is reserved for padding / out-of-vocab and maps to a zero vector
    vocab = {tok: i + 1 for i, tok in enumerate(model.wv.index_to_key)}
    emb = np.zeros((len(vocab) + 1, dim), dtype=np.float32)
    for tok, idx in vocab.items():
        emb[idx] = model.wv[tok]
    return vocab, emb

def seqs_to_ids(seqs, vocab, max_len):
    n = len(seqs)
    ids  = np.zeros((n, max_len), dtype=np.int64)   # 0 = pad / oov
    lens = np.zeros(n, dtype=np.int64)
    for i, tokens in enumerate(seqs):
        tl = min(len(tokens), max_len)
        lens[i] = max(tl, 1)                         # at least 1 for pack_padded
        for j in range(tl):
            ids[i, j] = vocab.get(tokens[j], 0)      # unseen opcode -> zero vector
    return ids, lens

# ---------------------------------------------------------------------------
# SecBERT  (sliding window, mean-pool)
# ---------------------------------------------------------------------------

def encode_secbert(seqs, model_name, window=512, stride=256, bs=32, dev=None):
    from transformers import AutoTokenizer, AutoModel
    if dev is None:
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tok  = AutoTokenizer.from_pretrained(model_name)
    bert = AutoModel.from_pretrained(model_name).to(dev).eval()
    out  = []
    for i, tokens in enumerate(seqs):
        if i % 50 == 0:
            print(f'  secbert {i}/{len(seqs)}')
        ids = tok.encode(' '.join(tokens), add_special_tokens=False)

        # chop into overlapping windows
        windows, s = [], 0
        while s < len(ids):
            e = min(s + window - 2, len(ids))
            windows.append(ids[s:e])
            if e == len(ids): break
            s += stride
        if not windows:
            windows = [[]]

        vecs = []
        for b in range(0, len(windows), bs):
            batch = windows[b : b + bs]
            enc = tok([tok.decode(w) for w in batch],
                      return_tensors='pt', padding=True,
                      truncation=True, max_length=window)
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=dev.type == 'cuda'):
                h = bert(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1).float()
            vecs.append(((h * mask).sum(1) / mask.sum(1)).cpu().float().numpy())

        out.append(np.concatenate(vecs, axis=0).mean(0))
    return np.stack(out).astype(np.float32)

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_prob, thr=0.5):
    from sklearn.metrics import (
        hamming_loss, precision_recall_fscore_support,
        roc_auc_score, coverage_error,
        label_ranking_average_precision_score,
    )
    y_pred = (y_prob >= thr).astype(int)
    r = {}

    r['hamming_loss']      = float(hamming_loss(y_true, y_pred))
    r['exact_match_ratio'] = float((y_pred == y_true).all(axis=1).mean())

    for avg in ('micro', 'macro'):
        p, rc, f, _ = precision_recall_fscore_support(
            y_true, y_pred, average=avg, zero_division=0)
        r[f'p_{avg}'] = float(p)
        r[f'r_{avg}'] = float(rc)
        r[f'f1_{avg}'] = float(f)

    pp, rr, ff, ss = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0)
    for i, lb in enumerate(['ACL', 'AOU', 'CBR']):
        r[f'p_{lb}']   = float(pp[i])
        r[f'r_{lb}']   = float(rr[i])
        r[f'f1_{lb}']  = float(ff[i])
        r[f'sup_{lb}'] = int(ss[i])

    inter = (y_pred & y_true).sum(1).astype(float)
    union = (y_pred | y_true).sum(1).astype(float)
    r['jaccard'] = float(np.where(union == 0, 1.0, inter / union).mean())

    try:
        r['auc_micro'] = float(roc_auc_score(y_true, y_prob, average='micro'))
    except ValueError:
        r['auc_micro'] = None

    r['coverage_error'] = float(coverage_error(y_true, y_prob))
    r['lrap']           = float(label_ranking_average_precision_score(y_true, y_prob))
    return r

def print_metrics(r):
    print('\\n' + '-' * 40)
    print(f"hamming loss:       {r['hamming_loss']:.4f}")
    print(f"exact match:        {r['exact_match_ratio']:.4f}")
    print(f"jaccard:            {r['jaccard']:.4f}")
    print(f"micro F1:           {r['f1_micro']:.4f}")
    print(f"macro F1:           {r['f1_macro']:.4f}")
    print(f"AUC-ROC (micro):    {r['auc_micro']}")
    print(f"coverage error:     {r['coverage_error']:.4f}")
    print(f"LRAP:               {r['lrap']:.4f}")
    print('\\n  per label:')
    for lb in ['ACL', 'AOU', 'CBR']:
        print(f"  {lb}  P={r[f'p_{lb}']:.3f}  R={r[f'r_{lb}']:.3f}  "
              f"F1={r[f'f1_{lb}']:.3f}  n={r[f'sup_{lb}']}")

# ---------------------------------------------------------------------------
# Shared output head  (same across all 4 models)
#
# Each of the three inputs goes through its own small projection before they
# meet. The reason is scale and size: the TF-IDF block is wide and sparse, the
# SecBERT block is 768 dense dims, and the RNN state is whatever the encoder
# produced. Concatenating the raw blocks and feeding them to one big Linear lets
# the widest block set the gradient and pushes the head past four million
# weights, which a few thousand training rows will simply memorize. Sending each
# block to the same narrow width first puts them on equal footing and keeps the
# classifier small enough for the data to support.
#
# LayerNorm rather than BatchNorm: the batches are small and the val set is tiny,
# so per-batch statistics wobble. LayerNorm normalizes each sample on its own and
# does not care about batch size.
# ---------------------------------------------------------------------------

def masked_mean(outputs, slen):
    # Average the RNN outputs over the real (non-padding) timesteps. The last
    # hidden state carries the full sequence through one vector but tends to
    # forget opcodes near the start of long contracts. Mean pooling keeps the
    # overall opcode mix without widening the representation (same dim D as the
    # last hidden state), so the head's enc_proj stays the same size as before.
    # outputs is (B, T, D); the result is (B, D).
    T    = outputs.size(1)
    keep = torch.arange(T, device=outputs.device).unsqueeze(0) < slen.unsqueeze(1)
    m    = keep.unsqueeze(-1).float()
    return (outputs * m).sum(1) / m.sum(1).clamp(min=1.0)


def masked_max(outputs, slen):
    # Max-pool over the real timesteps. Picks the strongest signal for each
    # hidden dimension regardless of where it sits in the sequence. Complementary
    # to attention, which spreads weight across many timesteps.
    # outputs is (B, T, D); the result is (B, D).
    T    = outputs.size(1)
    keep = torch.arange(T, device=outputs.device).unsqueeze(0) < slen.unsqueeze(1)
    return outputs.masked_fill(~keep.unsqueeze(-1), float('-inf')).max(1)[0]


def masked_mean_max(outputs, slen):
    # Mean keeps the overall opcode mix; max keeps the single strongest signal.
    # On these long sequences (mean ~4000 opcodes) mean pooling alone dilutes a
    # sparse pattern like the SSTORE/CALL pair behind a callback replay, so the
    # max branch is what keeps that signal from being averaged into nothing.
    # outputs is (B, T, D); the result is (B, 2D).
    return torch.cat([masked_mean(outputs, slen), masked_max(outputs, slen)], dim=-1)


class OutputHead(nn.Module):
    def __init__(self, enc_dim, dropout=0.5, tfidf_dim=1000, sec_dim=768, proj_dim=64):
        super().__init__()

        def branch(d_in):
            return nn.Sequential(
                nn.Linear(d_in, proj_dim),
                nn.LayerNorm(proj_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )

        self.enc_proj   = branch(enc_dim)
        self.tfidf_proj = branch(tfidf_dim)
        self.sec_proj   = branch(sec_dim)

        self.classifier = nn.Sequential(
            nn.Linear(3 * proj_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, 3),   # 3 logits: ACL, AOU, CBR
        )

    def forward(self, enc, tfidf, sec):
        x = torch.cat(
            [self.enc_proj(enc), self.tfidf_proj(tfidf), self.sec_proj(sec)],
            dim=-1,
        )
        return self.classifier(x)
"""

CELL_LOAD_DATA = """\
def resolve_dataset_dir(cfg_path):
    # try the configured path plus common Kaggle / local layouts; pick the one
    # that actually contains X_train.csv
    cands = [
        cfg_path,
        cfg_path.rstrip('/') + '/dataset',
        '/kaggle/input/fhevmsec',
        '/kaggle/input/fhevmsec/dataset',
        '../dataset', 'dataset',
    ]
    for c in cands:
        if os.path.exists(os.path.join(c, 'X_train.csv')):
            return c
    raise FileNotFoundError(
        'X_train.csv not found. Tried: ' + str(cands) +
        '. Set CFG[\\'dataset_dir\\'] to the folder holding the 6 CSV files.')

DATASET_DIR = resolve_dataset_dir(CFG['dataset_dir'])
print('using dataset dir:', DATASET_DIR)

X_tr_df, y_tr, X_va_df, y_va, X_te_df, y_te = load_raw(DATASET_DIR)
train_seqs = tokenize(X_tr_df)
val_seqs   = tokenize(X_va_df)
test_seqs  = tokenize(X_te_df)
print(f'train: {len(train_seqs)}  val: {len(val_seqs)}  test: {len(test_seqs)} contracts')
"""

CELL_FEATURES = """\
print('TF-IDF ...')
tfidf_vec = build_tfidf(train_seqs, CFG['tfidf_features'])   # fit on train only
X_tr_tf   = apply_tfidf(tfidf_vec, train_seqs)
X_va_tf   = apply_tfidf(tfidf_vec, val_seqs)
X_te_tf   = apply_tfidf(tfidf_vec, test_seqs)
print(f'  train {X_tr_tf.shape}  val {X_va_tf.shape}  test {X_te_tf.shape}')

print('Word2Vec ...')
w2v_model   = build_w2v(train_seqs, CFG['w2v_dim'], CFG['w2v_window'])  # fit on train only
max_seq_len = int(np.percentile([len(s) for s in train_seqs], CFG['seq_pct']))
vocab, emb_matrix = build_embedding(w2v_model, CFG['w2v_dim'])
print(f'  vocab {len(w2v_model.wv)}  max_seq_len {max_seq_len}  emb {emb_matrix.shape}')

X_tr_w2v, tr_lens = seqs_to_ids(train_seqs, vocab, max_seq_len)
X_va_w2v, va_lens = seqs_to_ids(val_seqs,   vocab, max_seq_len)
X_te_w2v, te_lens = seqs_to_ids(test_seqs,  vocab, max_seq_len)
print(f'  id arrays: train {X_tr_w2v.shape}  val {X_va_w2v.shape}  test {X_te_w2v.shape}')

if CFG['use_secbert']:
    print('SecBERT (slow, runs on GPU) ...')
    X_tr_sec = encode_secbert(train_seqs, CFG['secbert'], dev=device)
    X_va_sec = encode_secbert(val_seqs,   CFG['secbert'], dev=device)
    X_te_sec = encode_secbert(test_seqs,  CFG['secbert'], dev=device)
else:
    print('SecBERT skipped, using zero vectors')
    X_tr_sec = np.zeros((len(train_seqs), 768), np.float32)
    X_va_sec = np.zeros((len(val_seqs),   768), np.float32)
    X_te_sec = np.zeros((len(test_seqs),  768), np.float32)

print(f'SecBERT  train {X_tr_sec.shape}  val {X_va_sec.shape}  test {X_te_sec.shape}')

# SecBERT dims come out on very different scales, and the head sends them through
# a Linear before any LayerNorm, so a few high-variance dims would otherwise
# dominate that projection. Standardize per dimension using train statistics
# only, then apply the same shift and scale to val and test. Zero-variance dims
# (for example when SecBERT is skipped and the block is all zeros) are left alone.
from sklearn.preprocessing import StandardScaler
sec_scaler = StandardScaler().fit(X_tr_sec)
X_tr_sec = sec_scaler.transform(X_tr_sec).astype(np.float32)
X_va_sec = sec_scaler.transform(X_va_sec).astype(np.float32)
X_te_sec = sec_scaler.transform(X_te_sec).astype(np.float32)
print('features done')
"""

CELL_SPLIT = """\
# The val set is already split out, so just load it; there is nothing to split here.
print(f'train {len(y_tr)}  val {len(y_va)}  test {len(y_te)}')

train_loader, val_loader, test_loader = make_loaders(
    (X_tr_tf, X_tr_w2v, tr_lens, X_tr_sec, y_tr),
    (X_va_tf, X_va_w2v, va_lens, X_va_sec, y_va),
    (X_te_tf, X_te_w2v, te_lens, X_te_sec, y_te),
    CFG['batch_size'],
)
"""

CELL_TRAIN_SETUP = """\
# Read the tfidf/secbert widths from the arrays, not from the config.
# TfidfVectorizer(max_features=N) is only a cap; the real vocab can come out
# smaller, so hardcoding the head size would eventually break.
model = VulnModel(CFG, emb_matrix, X_tr_tf.shape[1], X_tr_sec.shape[1]).to(device)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(model)
print(f'\\ntrainable parameters: {n_params:,}')

# Each label has more negatives than positives, and the rare two-label combos
# make that worse. pos_weight scales the positive term of each label by its
# neg/pos ratio, so a missed positive on a rare label costs as much as the many
# easy negatives. Computed on train only.
pos = y_tr.sum(axis=0)
neg = len(y_tr) - pos
pos_weight = torch.tensor(neg / np.clip(pos, 1, None),
                          dtype=torch.float32, device=device)
# ACL is nearly balanced in training, so its auto neg/pos ratio is ~1 and gives
# no recall push. The multiplier lifts it past what the data alone would give.
pos_weight[0] *= CFG.get('acl_pw_scale', 1.0)
print('pos_weight [ACL, AOU, CBR]:', [round(w, 3) for w in pos_weight.tolist()])
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# Two parameter groups. The Word2Vec embedding was pretrained, so it gets a
# smaller learning rate and no weight decay and drifts slowly. Everything else
# trains at the normal rate with L2 decay, which is the main brake on the head
# memorizing the training set.
embed_ids    = {id(p) for p in model.embed.parameters()}
embed_params = [p for p in model.embed.parameters() if p.requires_grad]
other_params = [p for p in model.parameters()
                if id(p) not in embed_ids and p.requires_grad]
optimizer = torch.optim.AdamW([
    {'params': other_params, 'lr': CFG['lr'],       'weight_decay': CFG['weight_decay']},
    {'params': embed_params, 'lr': CFG['lr_embed'], 'weight_decay': 0.0},
])
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG['epochs'])
"""

CELL_TRAIN_LOOP = """\
results_path    = Path(CFG['results_dir'])
checkpoint_path = results_path / 'best_model.pt'

best_val_f1  = -1.0
best_epoch   = 0
patience_ctr = 0
history      = []

def run_epoch(loader, train=True):
    model.train(train)
    total_loss, all_probs, all_labels = 0.0, [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for tfidf, ids, slen, sec, y in loader:
            tfidf, ids, slen, sec, y = (
                tfidf.to(device), ids.to(device),
                slen.to(device),  sec.to(device), y.to(device),
            )
            logits = model(tfidf, ids, slen, sec)
            # Label smoothing pulls the targets a little off 0 and 1 so the model
            # stops driving the logits to extremes on the training labels, which
            # is one of the ways a small dataset overfits. Training only.
            target = y
            if train and CFG['label_smoothing'] > 0:
                eps = CFG['label_smoothing']
                target = y * (1 - eps) + 0.5 * eps
            loss = criterion(logits, target)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip'])
                optimizer.step()
            total_loss += loss.item() * len(y)
            all_probs.append(torch.sigmoid(logits).cpu().detach().numpy())
            all_labels.append(y.cpu().numpy())
    probs  = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    pred   = (probs >= 0.5).astype(int)
    # Track both. Macro weights each label equally and is the one we select on,
    # because micro lets the common labels hide a collapse on the rare ones.
    f1_micro = f1_score(labels, pred, average='micro', zero_division=0)
    f1_macro = f1_score(labels, pred, average='macro', zero_division=0)
    return total_loss / len(loader.dataset), f1_micro, f1_macro

for epoch in range(1, CFG['epochs'] + 1):
    tr_loss,  tr_micro,  tr_macro  = run_epoch(train_loader, train=True)
    val_loss, val_micro, val_macro = run_epoch(val_loader,   train=False)
    scheduler.step()

    history.append({'epoch': epoch,
                    'tr_loss': tr_loss,   'tr_micro': tr_micro,   'tr_macro': tr_macro,
                    'val_loss': val_loss, 'val_micro': val_micro, 'val_macro': val_macro})
    gap = tr_macro - val_macro   # widening gap is the overfitting signal
    print(f'epoch {epoch:02d}  loss tr {tr_loss:.4f} val {val_loss:.4f}  '
          f'macroF1 tr {tr_macro:.4f} val {val_macro:.4f}  gap {gap:+.3f}')

    if val_macro > best_val_f1:
        best_val_f1, best_epoch, patience_ctr = val_macro, epoch, 0
        torch.save(model.state_dict(), checkpoint_path)
        print(f'  saved (val macro-F1={val_macro:.4f})')
    else:
        patience_ctr += 1
        if patience_ctr >= CFG['patience']:
            print(f'stopping early at epoch {epoch}')
            break

json.dump(history, open(results_path / 'history.json', 'w'), indent=2)
print(f'best val macro-F1: {best_val_f1:.4f} at epoch {best_epoch}')
"""

CELL_EVALUATE = """\
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model.eval()

def predict(loader):
    probs, labels = [], []
    with torch.no_grad():
        for tfidf, ids, slen, sec, y in loader:
            logits = model(tfidf.to(device), ids.to(device), slen.to(device), sec.to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels).astype(int)

val_prob, val_true = predict(val_loader)
y_prob,   y_true   = predict(test_loader)

# Pick a cutoff per label on the validation set, then reuse it on test. A flat
# 0.5 assumes each label fires about half the time; these labels do not, so a
# per-label cutoff recovers F1 that 0.5 throws away. The test set never takes
# part in choosing the thresholds.
def tune_thresholds(y_true, y_prob, grid=np.arange(0.10, 0.86, 0.05)):
    thr = np.full(y_true.shape[1], 0.5)
    for i in range(y_true.shape[1]):
        best_f, best_t = -1.0, 0.5
        for t in grid:
            f = f1_score(y_true[:, i], (y_prob[:, i] >= t).astype(int), zero_division=0)
            if f > best_f:
                best_f, best_t = f, t
        thr[i] = best_t
    return thr

thr = tune_thresholds(val_true, val_prob)
print('tuned thresholds [ACL, AOU, CBR]:', [round(t, 2) for t in thr.tolist()])

# Show both so the gain from tuning is visible.
print('\\n=== test metrics @ 0.5 ===')
print_metrics(compute_metrics(y_true, y_prob, thr=0.5))
print('\\n=== test metrics @ tuned thresholds ===')
metrics = compute_metrics(y_true, y_prob, thr=thr)
print_metrics(metrics)

json.dump(
    {k: (v if v is not None else 'N/A') for k, v in metrics.items()},
    open(results_path / 'metrics.json', 'w'), indent=2,
)
print(f"saved to {results_path / 'metrics.json'}")

from sklearn.metrics import confusion_matrix, roc_curve, auc
y_pred = (y_prob >= thr).astype(int)

# --- 1. Per-label binary confusion matrices -----------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
fig.suptitle(f"{CFG['model_name']}: per-label confusion matrices")
for ax, label, i in zip(axes, ['ACL', 'AOU', 'CBR'], range(3)):
    cm = confusion_matrix(y_true[:, i], y_pred[:, i])
    ax.imshow(cm, cmap='Blues')
    ax.set_title(label)
    ax.set_xlabel('predicted')
    ax.set_ylabel('actual')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(c, r, cm[r, c], ha='center', va='center',
                    color='white' if cm[r, c] > cm.max() / 2 else 'black')
plt.tight_layout()
plt.savefig(results_path / 'confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()

# --- 2. Label-combination confusion matrix (8x8) ------------------------------
# Each of the 8 possible [ACL, AOU, CBR] combos gets an index 0-7.
# The cell (i, j) shows how many contracts with true combo i were predicted as combo j.
# This catches errors the per-label matrices miss, like [ACL] read as [ACL+AOU].
COMBO_LABELS = [f'[{a},{o},{c}]' for a in range(2) for o in range(2) for c in range(2)]

def combo_idx(arr):
    # converts (N,3) binary array to (N,) int in 0-7
    return arr[:, 0] * 4 + arr[:, 1] * 2 + arr[:, 2]

true_idx = combo_idx(y_true)
pred_idx = combo_idx(y_pred)
combo_cm = np.zeros((8, 8), dtype=int)
for t, p in zip(true_idx, pred_idx):
    combo_cm[t, p] += 1

fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(combo_cm, cmap='Blues')
ax.set_xticks(range(8)); ax.set_xticklabels(COMBO_LABELS, rotation=45, ha='right', fontsize=9)
ax.set_yticks(range(8)); ax.set_yticklabels(COMBO_LABELS, fontsize=9)
ax.set_xlabel('predicted combo')
ax.set_ylabel('true combo')
ax.set_title(f"{CFG['model_name']}: label combination confusion matrix")
vmax = combo_cm.max()
for r in range(8):
    for c in range(8):
        v = combo_cm[r, c]
        if v > 0:
            ax.text(c, r, str(v), ha='center', va='center', fontsize=8,
                    color='white' if v > vmax / 2 else 'black')
plt.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout()
plt.savefig(results_path / 'combo_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

# diagonal = exact matches, off-diagonal = which combos get confused with which
exact = combo_cm.diagonal().sum()
print(f'exact combo matches: {exact}/{len(y_true)} ({exact/len(y_true):.1%})')
print('most common misclassifications:')
off = [(combo_cm[r,c], COMBO_LABELS[r], COMBO_LABELS[c])
       for r in range(8) for c in range(8) if r != c and combo_cm[r,c] > 0]
for cnt, true_lbl, pred_lbl in sorted(off, reverse=True)[:5]:
    print(f'  true {true_lbl} -> pred {pred_lbl}: {cnt}')

# --- 3. ROC curves (per-label + micro-averaged) --------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f"{CFG['model_name']}: ROC curves")

# left: per-label
ax = axes[0]
colors = ['#e41a1c', '#377eb8', '#4daf4a']
for i, (label, color) in enumerate(zip(['ACL', 'AOU', 'CBR'], colors)):
    fpr, tpr, _ = roc_curve(y_true[:, i], y_prob[:, i])
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=color, linewidth=2, label=f'{label}  AUC={roc_auc:.3f}')
ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8)
ax.set_xlabel('false positive rate')
ax.set_ylabel('true positive rate')
ax.set_title('per-label ROC')
ax.legend()
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])

# right: micro-averaged (flatten all labels into one curve)
ax = axes[1]
fpr_micro, tpr_micro, _ = roc_curve(y_true.ravel(), y_prob.ravel())
auc_micro = auc(fpr_micro, tpr_micro)
ax.plot(fpr_micro, tpr_micro, color='darkorange', linewidth=2,
        label=f'micro-avg  AUC={auc_micro:.3f}')
ax.fill_between(fpr_micro, tpr_micro, alpha=0.15, color='darkorange')
ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8)
ax.set_xlabel('false positive rate')
ax.set_ylabel('true positive rate')
ax.set_title('micro-averaged ROC')
ax.legend()
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])

plt.tight_layout()
plt.savefig(results_path / 'roc_curves.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'micro-avg AUC-ROC: {auc_micro:.4f}')

# --- 4. Training curves (loss + macro F1) ------------------------------------
# The gap between the train and val curves is the thing to watch. A train macro-F1
# that keeps climbing while val flattens or drops is the model starting to
# memorize; the early-stopping checkpoint is taken from before that point.
epochs_done = [h['epoch'] for h in history]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
fig.suptitle(f"{CFG['model_name']} training curves")

ax1.plot(epochs_done, [h['tr_loss']  for h in history], label='train loss')
ax1.plot(epochs_done, [h['val_loss'] for h in history], label='val loss')
ax1.set_xlabel('epoch')
ax1.set_ylabel('BCE loss')
ax1.set_title('loss')
ax1.legend()

ax2.plot(epochs_done, [h['tr_macro']  for h in history], label='train macro-F1')
ax2.plot(epochs_done, [h['val_macro'] for h in history], label='val macro-F1')
ax2.set_xlabel('epoch')
ax2.set_ylabel('macro F1')
ax2.set_title('macro F1')
ax2.legend()

plt.tight_layout()
plt.savefig(results_path / 'training_curve.png', dpi=150, bbox_inches='tight')
plt.show()
"""

# ---------------------------------------------------------------------------
# Model-specific content (the only part that changes between the 4 notebooks)
# ---------------------------------------------------------------------------

# Shared preamble inside every model class __init__: the Word2Vec embedding,
# used as a warm start rather than a fixed lookup. freeze=False lets the opcode
# vectors keep adjusting while the rest of the model trains. The vocabulary is
# only about a hundred EVM mnemonics, so this adds few parameters, and the
# optimizer gives the embedding a smaller learning rate and no weight decay so it
# drifts from the pretrained vectors slowly instead of being overwritten.
EMBED_INIT = """\
        self.embed = nn.Embedding.from_pretrained(
            torch.from_numpy(emb_matrix), freeze=False, padding_idx=0)
        # Drop whole token vectors during training. When the augmented sequences
        # are near-copies of their originals, the model can win on train by
        # keying on one exact opcode being present; dropping tokens takes that
        # crutch away and is the regularizer that matters most here.
        self.emb_drop = nn.Dropout(cfg['emb_dropout'])"""

MODELS = {
    "01_lstm": {
        "title": "# LSTM",
        "desc": (
            "A plain LSTM that reads the opcode sequence left to right. Rather "
            "than trust the last hidden state to remember the whole contract, it "
            "mean- and max-pools over every step, so an opcode near the start "
            "still reaches the classifier. It is the simplest of the four models "
            "and the baseline the others are compared against."
        ),
        "cfg": """\
CFG = {
    # model
    'model_name':     'lstm',
    'hidden_size':    96,
    'num_layers':     1,
    'dropout':        0.5,
    'proj_dim':       64,

    # training
    'seed':           42,
    'lr':             1e-3,
    'lr_embed':       1e-4,    # smaller rate for the pretrained opcode embedding
    'batch_size':     32,
    'epochs':         40,
    'patience':       8,
    'grad_clip':      1.0,
    'weight_decay':   3e-4,    # L2 on everything except the embedding
    'label_smoothing': 0.05,
    'acl_pw_scale':    1.0,      # neutral: neg/pos + tuned thresholds handle the mild imbalance
    'emb_dropout':     0.1,      # token-level dropout on the opcode embedding
    # features
    'tfidf_features': 1000,
    'w2v_dim':        128,
    'w2v_window':     5,
    'seq_pct':        95,       # percentile used to pick max sequence length
    'secbert':        'jackaduma/SecBERT',
    'use_secbert':    True,     # set False to skip (~30 min saved, lower accuracy)

    # paths: change dataset_dir to match your Kaggle dataset name
    'dataset_dir':    '/kaggle/input/datasets/mariobenedict/fhevmsec',
    'results_dir':    '/kaggle/working/results/lstm',
}""",
        "model_class": """\
class VulnModel(nn.Module):
    def __init__(self, cfg, emb_matrix, tfidf_dim, sec_dim):
        super().__init__()
        H        = cfg['hidden_size']
        rnn_drop = 0.2 if cfg['num_layers'] > 1 else 0.0
""" + EMBED_INIT + """
        self.rnn  = nn.LSTM(emb_matrix.shape[1], H, cfg['num_layers'],
                            batch_first=True, dropout=rnn_drop)
        # mean+max pool over the H-dim outputs gives 2H; enc_proj compresses it
        # straight back to proj_dim, so the parameter count barely moves
        self.head = OutputHead(2 * H, cfg['dropout'], tfidf_dim, sec_dim, cfg['proj_dim'])

    def forward(self, tfidf, ids, slen, sec):
        w2v           = self.emb_drop(self.embed(ids))   # (B, T, 128) lookup on GPU
        packed        = pack_padded_sequence(w2v, slen.cpu(),
                                             batch_first=True, enforce_sorted=False)
        out_packed, _ = self.rnn(packed)
        outputs, _    = pad_packed_sequence(out_packed, batch_first=True)
        rep = masked_mean_max(outputs, slen)
        return self.head(rep, tfidf, sec)""",
        "summary": """\
## Results

| setting | value |
|---|---|
| model | LSTM |
| encoder output | masked mean+max pool over all steps, size 2H |
| hidden size | 96, 1 layer |
| feature head | each block projected to 64 dims, then combined |
| dropout | 0.5 in the head, plus 0.1 token dropout on the embedding |
| loss | BCE with per-label pos_weight, label smoothing 0.05 |
| optimizer | AdamW, lr 1e-3 (embedding 1e-4), weight decay 3e-4, cosine annealing |
| batch size | 32 |
| training | up to 40 epochs, stop after 8 with no gain in val macro-F1 |
| selection | best val macro-F1, then per-label thresholds tuned on val |

Outputs saved to `results/lstm/`.""",
    },

    "02_bilstm": {
        "title": "# Bi-LSTM",
        "desc": (
            "A bidirectional LSTM. It reads the sequence forward and backward, "
            "then mean- and max-pools over both directions across every step. A "
            "missing access check can sit on either side of the operation it "
            "should guard, so reading both directions helps catch it, and pooling "
            "keeps the signal wherever it lands in the sequence."
        ),
        "cfg": """\
CFG = {
    # model
    'model_name':     'bilstm',
    'hidden_size':    96,
    'num_layers':     1,
    'dropout':        0.5,
    'proj_dim':       64,

    # training
    'seed':           42,
    'lr':             1e-3,
    'lr_embed':       1e-4,    # smaller rate for the pretrained opcode embedding
    'batch_size':     32,
    'epochs':         40,
    'patience':       8,
    'grad_clip':      1.0,
    'weight_decay':   3e-4,    # L2 on everything except the embedding
    'label_smoothing': 0.05,
    'acl_pw_scale':    1.0,      # neutral: neg/pos + tuned thresholds handle the mild imbalance
    'emb_dropout':     0.1,      # token-level dropout on the opcode embedding
    # features
    'tfidf_features': 1000,
    'w2v_dim':        128,
    'w2v_window':     5,
    'seq_pct':        95,
    'secbert':        'jackaduma/SecBERT',
    'use_secbert':    True,

    # paths: change dataset_dir to match your Kaggle dataset name
    'dataset_dir':    '/kaggle/input/datasets/mariobenedict/fhevmsec',
    'results_dir':    '/kaggle/working/results/bilstm',
}""",
        "model_class": """\
class VulnModel(nn.Module):
    def __init__(self, cfg, emb_matrix, tfidf_dim, sec_dim):
        super().__init__()
        H        = cfg['hidden_size']
        rnn_drop = 0.2 if cfg['num_layers'] > 1 else 0.0
""" + EMBED_INIT + """
        self.rnn  = nn.LSTM(emb_matrix.shape[1], H, cfg['num_layers'],
                            batch_first=True, bidirectional=True, dropout=rnn_drop)
        # mean+max pool over the 2H outputs gives 4H; enc_proj compresses it back
        # to proj_dim, so the parameter count barely moves
        self.head = OutputHead(4 * H, cfg['dropout'], tfidf_dim, sec_dim, cfg['proj_dim'])

    def forward(self, tfidf, ids, slen, sec):
        w2v           = self.emb_drop(self.embed(ids))
        packed        = pack_padded_sequence(w2v, slen.cpu(),
                                             batch_first=True, enforce_sorted=False)
        out_packed, _ = self.rnn(packed)
        outputs, _    = pad_packed_sequence(out_packed, batch_first=True)
        rep = masked_mean_max(outputs, slen)
        return self.head(rep, tfidf, sec)""",
        "summary": """\
## Results

| setting | value |
|---|---|
| model | Bi-LSTM |
| encoder output | masked mean+max pool over both directions, size 4H |
| hidden size | 96 per direction (192 total), 1 layer |
| feature head | each block projected to 64 dims, then combined |
| dropout | 0.5 in the head, plus 0.1 token dropout on the embedding |
| loss | BCE with per-label pos_weight, label smoothing 0.05 |
| optimizer | AdamW, lr 1e-3 (embedding 1e-4), weight decay 3e-4, cosine annealing |
| batch size | 32 |
| training | up to 40 epochs, stop after 8 with no gain in val macro-F1 |
| selection | best val macro-F1, then per-label thresholds tuned on val |

Outputs saved to `results/bilstm/`.""",
    },

    "03_bigru": {
        "title": "# Bi-GRU",
        "desc": (
            "A bidirectional GRU with the same mean+max pooling as the Bi-LSTM, "
            "but with fewer parameters per layer, since a GRU has two gates "
            "instead of three and no separate cell state. On a small dataset the "
            "lighter cell is one less thing to overfit with."
        ),
        "cfg": """\
CFG = {
    # model
    'model_name':     'bigru',
    'hidden_size':    96,
    'num_layers':     1,
    'dropout':        0.5,
    'proj_dim':       64,

    # training
    'seed':           42,
    'lr':             1e-3,
    'lr_embed':       1e-4,    # smaller rate for the pretrained opcode embedding
    'batch_size':     32,
    'epochs':         40,
    'patience':       8,
    'grad_clip':      1.0,
    'weight_decay':   3e-4,    # L2 on everything except the embedding
    'label_smoothing': 0.05,
    'acl_pw_scale':    1.0,      # neutral: neg/pos + tuned thresholds handle the mild imbalance
    'emb_dropout':     0.1,      # token-level dropout on the opcode embedding
    # features
    'tfidf_features': 1000,
    'w2v_dim':        128,
    'w2v_window':     5,
    'seq_pct':        95,
    'secbert':        'jackaduma/SecBERT',
    'use_secbert':    True,

    # paths: change dataset_dir to match your Kaggle dataset name
    'dataset_dir':    '/kaggle/input/datasets/mariobenedict/fhevmsec',
    'results_dir':    '/kaggle/working/results/bigru',
}""",
        "model_class": """\
class VulnModel(nn.Module):
    def __init__(self, cfg, emb_matrix, tfidf_dim, sec_dim):
        super().__init__()
        H        = cfg['hidden_size']
        rnn_drop = 0.2 if cfg['num_layers'] > 1 else 0.0
""" + EMBED_INIT + """
        self.rnn  = nn.GRU(emb_matrix.shape[1], H, cfg['num_layers'],
                           batch_first=True, bidirectional=True, dropout=rnn_drop)
        # mean+max pool over the 2H outputs gives 4H; enc_proj compresses it back
        # to proj_dim, so the parameter count barely moves
        self.head = OutputHead(4 * H, cfg['dropout'], tfidf_dim, sec_dim, cfg['proj_dim'])

    def forward(self, tfidf, ids, slen, sec):
        w2v           = self.emb_drop(self.embed(ids))
        packed        = pack_padded_sequence(w2v, slen.cpu(),
                                             batch_first=True, enforce_sorted=False)
        out_packed, _ = self.rnn(packed)
        outputs, _    = pad_packed_sequence(out_packed, batch_first=True)
        rep = masked_mean_max(outputs, slen)
        return self.head(rep, tfidf, sec)""",
        "summary": """\
## Results

| setting | value |
|---|---|
| model | Bi-GRU |
| encoder output | masked mean+max pool over both directions, size 4H |
| hidden size | 96 per direction (192 total), 1 layer |
| feature head | each block projected to 64 dims, then combined |
| dropout | 0.5 in the head, plus 0.1 token dropout on the embedding |
| loss | BCE with per-label pos_weight, label smoothing 0.05 |
| optimizer | AdamW, lr 1e-3 (embedding 1e-4), weight decay 3e-4, cosine annealing |
| batch size | 32 |
| training | up to 40 epochs, stop after 8 with no gain in val macro-F1 |
| selection | best val macro-F1, then per-label thresholds tuned on val |

Outputs saved to `results/bigru/`.""",
    },

    "04_bilstm_att": {
        "title": "# Bi-LSTM + Attention",
        "desc": (
            "A bidirectional LSTM with attention pooling. A small tanh-gated scorer "
            "reads every timestep and decides which opcodes matter most, and a "
            "max-pool branch runs alongside it so the single strongest signal is "
            "never averaged away. That helps when the signal is a few specific "
            "opcodes buried in a long sequence, like the SSTORE/CALL pair behind a "
            "callback replay, which the last hidden state tends to wash out."
        ),
        "cfg": """\
CFG = {
    # model
    'model_name':     'bilstm_att',
    'hidden_size':    96,
    'num_layers':     1,
    'dropout':        0.5,
    'proj_dim':       64,

    # training
    'seed':           42,
    'lr':             1e-3,
    'lr_embed':       1e-4,    # smaller rate for the pretrained opcode embedding
    'batch_size':     32,
    'epochs':         40,
    'patience':       8,
    'grad_clip':      1.0,
    'weight_decay':   3e-4,    # L2 on everything except the embedding
    'label_smoothing': 0.05,
    'acl_pw_scale':    1.0,      # neutral: neg/pos + tuned thresholds handle the mild imbalance
    'emb_dropout':     0.1,      # token-level dropout on the opcode embedding
    # features
    'tfidf_features': 1000,
    'w2v_dim':        128,
    'w2v_window':     5,
    'seq_pct':        95,
    'secbert':        'jackaduma/SecBERT',
    'use_secbert':    True,

    # paths: change dataset_dir to match your Kaggle dataset name
    'dataset_dir':    '/kaggle/input/datasets/mariobenedict/fhevmsec',
    'results_dir':    '/kaggle/working/results/bilstm_att',
}""",
        "model_class": """\
class AttentionPool(nn.Module):
    def __init__(self, H):
        super().__init__()
        # A single Linear can only rank timesteps by a fixed direction in hidden
        # space. The tanh layer in between lets the scorer weigh combinations of
        # hidden units, so it can pick out an opcode that matters only in context
        # rather than one that is always important.
        self.scorer = nn.Sequential(
            nn.Linear(H, H // 2),
            nn.Tanh(),
            nn.Linear(H // 2, 1),
        )

    def forward(self, outputs, slen):
        scores = self.scorer(outputs).squeeze(-1)       # (batch, T)
        T      = outputs.size(1)
        # mask out padding so it gets zero attention weight
        mask   = torch.arange(T, device=outputs.device).unsqueeze(0) >= slen.unsqueeze(1)
        scores = scores.masked_fill(mask, float('-inf'))
        w      = torch.softmax(scores, dim=-1).unsqueeze(-1)
        return (outputs * w).sum(1)                     # (batch, H)


class VulnModel(nn.Module):
    def __init__(self, cfg, emb_matrix, tfidf_dim, sec_dim):
        super().__init__()
        H        = cfg['hidden_size']
        rnn_drop = 0.2 if cfg['num_layers'] > 1 else 0.0
""" + EMBED_INIT + """
        self.rnn  = nn.LSTM(emb_matrix.shape[1], H, cfg['num_layers'],
                            batch_first=True, bidirectional=True, dropout=rnn_drop)
        self.att  = AttentionPool(2 * H)
        # attention pool gives 2H, plus a masked max-pool branch of 2H = 4H
        self.head = OutputHead(4 * H, cfg['dropout'], tfidf_dim, sec_dim, cfg['proj_dim'])

    def forward(self, tfidf, ids, slen, sec):
        w2v           = self.emb_drop(self.embed(ids))
        packed        = pack_padded_sequence(w2v, slen.cpu(),
                                             batch_first=True, enforce_sorted=False)
        out_packed, _ = self.rnn(packed)
        outputs, _    = pad_packed_sequence(out_packed, batch_first=True)
        # attention picks the timesteps it cares about; max-pool guarantees the
        # single strongest signal is never averaged away. The two are complementary.
        mx  = masked_max(outputs, slen)
        rep = torch.cat([self.att(outputs, slen), mx], dim=-1)
        return self.head(rep, tfidf, sec)""",
        "summary": """\
## Results

| setting | value |
|---|---|
| model | Bi-LSTM + Attention |
| encoder output | attention pool plus max pool over all timesteps, size 4H |
| hidden size | 96 per direction (192 total), 1 layer |
| feature head | each block projected to 64 dims, then combined |
| dropout | 0.5 in the head, plus 0.1 token dropout on the embedding |
| loss | BCE with per-label pos_weight, label smoothing 0.05 |
| optimizer | AdamW, lr 1e-3 (embedding 1e-4), weight decay 3e-4, cosine annealing |
| batch size | 32 |
| training | up to 40 epochs, stop after 8 with no gain in val macro-F1 |
| selection | best val macro-F1, then per-label thresholds tuned on val |

Outputs saved to `results/bilstm_att/`.""",
    },
}

# ---------------------------------------------------------------------------
# Assemble and write
# ---------------------------------------------------------------------------

for filename, m in MODELS.items():
    nb = notebook(
        md(f"{m['title']}\n\n{m['desc']}"),

        md("## Config\n\nChange `dataset_dir` to match your Kaggle dataset name. "
           "Everything else can stay as-is for a first run."),
        code(m["cfg"]),

        md("## Setup"),
        code(CELL_INSTALL),
        code(CELL_IMPORTS),

        md("## Utilities\n\nAll the helper functions live here: data loading, "
           "feature extraction, metrics, and the shared output head."),
        code(CELL_UTILS),

        md("## Load data"),
        code(CELL_LOAD_DATA),

        md("## Feature extraction\n\n"
           "TF-IDF and Word2Vec finish in under a minute. Word2Vec is stored as "
           "an integer token-id array plus an embedding lookup, so it stays small "
           "in RAM even for long sequences. SecBERT is the slow part, about 30 "
           "minutes on a T4. To test the pipeline quickly, set `use_secbert` to "
           "`False` in the config above.\n\n"
           "All three feature extractors fit on the training split only and then "
           "transform val and test. Nothing from val or test leaks back into the "
           "fitted vocabulary or embeddings."),
        code(CELL_FEATURES),

        md("## Model\n\n"
           "Only the encoder changes between the four notebooks. Everything after "
           "it is shared. The output head sends each feature block (the encoder "
           "state, the TF-IDF vector, and the SecBERT vector) through its own small "
           "projection before combining them, so no single block dominates and the "
           "head stays small enough for a dataset of a few thousand contracts."),
        code(m["model_class"]),

        md("## Split and loaders"),
        code(CELL_SPLIT),

        md("## Build model"),
        code(CELL_TRAIN_SETUP),

        md("## Training"),
        code(CELL_TRAIN_LOOP),

        md("## Evaluation"),
        code(CELL_EVALUATE),

        md(m["summary"]),
    )
    path = OUT / f"{filename}.ipynb"
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"written: {path}")

print("\ndone")
