"""
Data loading + feature extraction for fastText.

Features for each document are just integer ids:
  - word ids          : [0, nwords)
  - hashed n-grams    : [nwords, nwords + buckets)   (bigrams, trigrams...)
  - char n-grams      : also hashed into the same buckets (only used for my subword extension)

Everything is stored as one flat int32 array + offsets so batching is cheap.
"""
import os
import re
import time
import csv
from collections import Counter

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")

DATASETS = {
    "ag": "ag_news_csv",
    "dbpedia": "dbpedia_csv",
    "yelp_p": "yelp_review_polarity_csv",
    "yahoo": "yahoo_answers_csv",
}

# ---------------------------------------------------------------------------
# tokenization
# basically the same normalization as the official classification-example.sh
# (lowercase + split punctuation off). I did it with regex instead of sed.
# ---------------------------------------------------------------------------
_punct = re.compile(r"([.,!?()'])")
_drop = re.compile(r"[\";:]")
_ws = re.compile(r"\s+")


def tokenize(text):
    text = text.lower()
    text = text.replace("\\n", " ").replace("<br />", " ")
    text = _drop.sub(" ", text)
    text = _punct.sub(r" \1 ", text)
    return _ws.split(text.strip())


def read_csv(path):
    labels, docs = [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f):
            labels.append(int(row[0]) - 1)  # labels in the csv are 1-indexed
            docs.append(tokenize(" ".join(row[1:])))
    return np.array(labels, dtype=np.int64), docs


# ---------------------------------------------------------------------------
# hashing
# ---------------------------------------------------------------------------
def fnv1a(s):
    # same 32 bit FNV-1a hash that fastText uses for strings
    h = 2166136261
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def char_ngrams(word, minn=3, maxn=5):
    w = "<" + word + ">"
    out = []
    for n in range(minn, maxn + 1):
        for i in range(len(w) - n + 1):
            out.append(w[i:i + n])
    return out


def word_ngram_hashes(ids, n, buckets):
    """hash consecutive word ids into buckets. vectorized version of the
    h = h * 116049371 + id trick from fastText's addWordNgrams"""
    ids = ids.astype(np.uint64)
    out = []
    for k in range(2, n + 1):
        if len(ids) < k:
            break
        h = ids[: len(ids) - k + 1].copy()
        with np.errstate(over="ignore"):
            for j in range(1, k):
                h = h * np.uint64(116049371) + ids[j: len(ids) - k + 1 + j]
        out.append(h % np.uint64(buckets))
    if not out:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate(out).astype(np.int64)


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------
class Vocab:
    def __init__(self, docs, min_count=1):
        cnt = Counter()
        for d in docs:
            cnt.update(d)
        self.words = [w for w, c in cnt.most_common() if c >= min_count]
        self.w2i = {w: i for i, w in enumerate(self.words)}

    def __len__(self):
        return len(self.words)


class Featurizer:
    """turns a token list into feature ids"""

    def __init__(self, vocab, ngrams=1, buckets=2_000_000, subwords=False, minn=3, maxn=5):
        self.vocab = vocab
        self.ngrams = ngrams
        self.buckets = buckets
        self.subwords = subwords
        self.minn, self.maxn = minn, maxn
        self.nwords = len(vocab)
        self._sub_cache = {}

    @property
    def nfeatures(self):
        if self.ngrams == 1 and not self.subwords:
            return self.nwords + 1  # +1 dummy so empty docs dont crash
        return self.nwords + self.buckets

    def subword_ids(self, w):
        if w not in self._sub_cache:
            self._sub_cache[w] = [self.nwords + fnv1a(g) % self.buckets
                                  for g in char_ngrams(w, self.minn, self.maxn)]
        return self._sub_cache[w]

    def __call__(self, tokens):
        w2i = self.vocab.w2i
        ids = [w2i[t] for t in tokens if t in w2i]
        feats = list(ids)
        if self.subwords:
            # every token (also OOV ones!) contributes its char n-grams.
            # subwords="oov" -> only OOV tokens get char n-grams (my hybrid, see typo_robustness.py)
            for t in tokens:
                if t and (self.subwords != "oov" or t not in w2i):
                    feats.extend(self.subword_ids(t))
        if self.ngrams > 1 and len(ids) > 1:
            # NOTE: fastText computes n-grams over in-vocab words only, OOV tokens are skipped. doing the same.
            h = word_ngram_hashes(np.array(ids), self.ngrams, self.buckets) + self.nwords
            feats.extend(h.tolist())
        if not feats:
            feats = [self.nfeatures - 1]
        return feats


def encode(docs, feat):
    # docs can be a generator
    lens = [0]
    chunks = []
    for d in docs:
        f = feat(d)
        chunks.append(np.asarray(f, dtype=np.int32))
        lens.append(len(f))
    return np.concatenate(chunks), np.cumsum(lens)


class Encoded:
    def __init__(self, flat, offsets, labels):
        self.flat, self.offsets, self.labels = flat, offsets, labels

    def __len__(self):
        return len(self.labels)

    def batch(self, idx):
        """returns (flat features, per-example offsets, labels) for EmbeddingBag"""
        starts = self.offsets[idx]
        lens = self.offsets[idx + 1] - starts
        total = lens.sum()
        bag_off = np.zeros(len(idx), dtype=np.int64)
        bag_off[1:] = np.cumsum(lens)[:-1]
        # vectorized gather of the variable length slices
        pos = np.arange(total) - np.repeat(bag_off, lens) + np.repeat(starts, lens)
        return self.flat[pos], bag_off, self.labels[idx]

    def subset(self, idx):
        x, off, y = self.batch(np.asarray(idx))
        offs = np.append(off, len(x))
        return Encoded(x, offs, y)


def train_val_split(enc, val_frac=0.05, seed=123):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(enc))
    nv = int(len(enc) * val_frac)
    return enc.subset(np.sort(perm[nv:])), enc.subset(np.sort(perm[:nv]))


_raw_cache = {}


def load_raw(name):
    if name in _raw_cache:
        return _raw_cache[name]
    d = os.path.join(DATA_DIR, DATASETS[name])
    t = time.time()
    ytr, Xtr = read_csv(os.path.join(d, "train.csv"))
    yte, Xte = read_csv(os.path.join(d, "test.csv"))
    print(f"[data] read {name}: {len(Xtr)} train / {len(Xte)} test  ({time.time()-t:.1f}s)")
    _raw_cache[name] = (Xtr, ytr, Xte, yte)
    return _raw_cache[name]


def iter_csv(path):
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f):
            yield int(row[0]) - 1, tokenize(" ".join(row[1:]))


def load(name, ngrams=1, buckets=2_000_000, subwords=False, min_count=1, cache=True):
    """returns train/test Encoded + featurizer. results get cached in cache/ because
    tokenizing yahoo every time takes forever.

    v2: streams the csv twice (1. count words, 2. featurize) instead of keeping every token list
    in memory. the old version got OOM killed on yahoo (1.4M docs as python lists = ~14GB...)"""
    key = f"{name}_n{ngrams}_b{buckets}_s{subwords if subwords == 'oov' else int(subwords)}_m{min_count}"
    cpath = os.path.join(CACHE_DIR, key + ".npz")
    d = os.path.join(DATA_DIR, DATASETS[name])
    vpath = os.path.join(CACHE_DIR, f"{name}_vocab.npz")
    os.makedirs(CACHE_DIR, exist_ok=True)

    if os.path.exists(vpath):
        z = np.load(vpath, allow_pickle=True)
        words, counts, ytr, yte = list(z["words"]), z["counts"], z["ytr"], z["yte"]
    else:
        t = time.time()
        cnt, ytr = Counter(), []
        for y, toks in iter_csv(os.path.join(d, "train.csv")):
            cnt.update(toks)
            ytr.append(y)
        yte = [y for y, _ in iter_csv(os.path.join(d, "test.csv"))]
        words = [w for w, _ in cnt.most_common()]
        counts = np.array([cnt[w] for w in words])
        ytr, yte = np.array(ytr), np.array(yte)
        np.savez(vpath, words=np.array(words, dtype=object), counts=counts, ytr=ytr, yte=yte)
        print(f"[data] built vocab for {name}: {len(words)} words ({time.time()-t:.1f}s)")

    vocab = Vocab.__new__(Vocab)
    vocab.words = [w for w, c in zip(words, counts) if c >= min_count]
    vocab.w2i = {w: i for i, w in enumerate(vocab.words)}
    feat = Featurizer(vocab, ngrams, buckets, subwords)

    if cache and os.path.exists(cpath):
        z = np.load(cpath)
        tr = Encoded(z["trf"], z["tro"], ytr)
        te = Encoded(z["tef"], z["teo"], yte)
    else:
        t = time.time()
        tr = Encoded(*encode((toks for _, toks in iter_csv(os.path.join(d, "train.csv"))), feat), ytr)
        te = Encoded(*encode((toks for _, toks in iter_csv(os.path.join(d, "test.csv"))), feat), yte)
        print(f"[data] featurized {key} in {time.time()-t:.1f}s")
        if cache:
            np.savez(cpath, trf=tr.flat, tro=tr.offsets, tef=te.flat, teo=te.offsets)
    nclass = int(ytr.max()) + 1
    return tr, te, feat, nclass
