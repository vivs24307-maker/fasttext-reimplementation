"""
Extension 1: how robust is fastText to typos, and do char n-grams fix it?

Plain fastText has a closed word vocabulary. A typo like "acqusition" is OOV -> the word is just
dropped (and the bigrams around it too). The follow-up fastText paper (Bojanowski et al. 2017)
represents words as bags of character n-grams, which they used for word vectors. Here I plug
char n-grams (3-5) into the classifier and test on corrupted test sets.

Models (all h=10, bigrams, 5 epochs, 2M buckets):
  word            : original fastText
  word+aug        : original fastText, trained on clean + typo'd copy of train (p=0.2)
  subword         : + char 3-5 grams
  subword+aug     : both
  hybrid+aug      : (added after the first results) char n-grams ONLY for OOV tokens. the full subword
                    model loses ~1 point on clean text because 13 subword vectors per word dilute
                    the average. hybrid = exactly the word model on clean text. needs the augmentation
                    though, otherwise the subword vectors never see a training signal.
"""
import json
import os

import numpy as np

from ftx.data import load, load_raw, encode, Encoded
from ftx.noise import corrupt
from ftx.train import train, evaluate

DS = "ag"
BUCKETS = 2_000_000
NOISE = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
OUT = f"results/typo_{DS}.json"
R = json.load(open(OUT)) if os.path.exists(OUT) else {}

Xtr, ytr, Xte, yte = load_raw(DS)
Xtr_noisy = corrupt(Xtr, 0.2, seed=1)
noisy_tests = {p: corrupt(Xte, p, seed=42) for p in NOISE}


def concat(a, b):
    return Encoded(np.concatenate([a.flat, b.flat]),
                   np.concatenate([a.offsets, b.offsets[1:] + a.offsets[-1]]),
                   np.concatenate([a.labels, b.labels]))


for name, sub, aug in [("word", False, False), ("word+aug", False, True),
                       ("subword", True, False), ("subword+aug", True, True),
                       ("hybrid+aug", "oov", True)]:
    if name in R:
        continue
    tr, te, feat, K = load(DS, ngrams=2, buckets=BUCKETS, subwords=sub)
    if aug:
        tr = concat(tr, Encoded(*encode(Xtr_noisy, feat), ytr))
    model, r = train(tr, te, feat.nfeatures, K, lr=0.25, verbose=False)
    accs = {}
    for p in NOISE:
        enc = Encoded(*encode(noisy_tests[p], feat), yte)
        accs[str(p)] = float(evaluate(model, enc))
    # how many test tokens are OOV at each noise level (for the word model this is what kills it)
    oov = {str(p): float(np.mean([t not in feat.vocab.w2i for d in noisy_tests[p] for t in d])) for p in NOISE}
    R[name] = {"acc": accs, "oov_rate": oov, "train_time": r["train_time"], "train_size": len(tr)}
    print(name, " ".join(f"{p}:{100*a:.2f}" for p, a in accs.items()), f"train {r['train_time']:.0f}s", flush=True)
    json.dump(R, open(OUT, "w"), indent=2)
