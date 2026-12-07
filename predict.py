"""
small interactive demo of the attention-fastText model trained on AG news.
type a news headline, it prints the predicted topic + highlights the words it looked at.

    python attention_exp.py --datasets ag     # trains + saves cache/ag_attn.pt (~20s)
    python predict.py
    python predict.py "apple unveils new ipod with color screen"
"""
import sys

import numpy as np
import torch

from ftx.data import load, tokenize
from ftx.model import FastText

CLASSES = ["World", "Sports", "Business", "Sci/Tech"]

_, _, feat, K = load("ag", ngrams=2, buckets=10_000_000)
model = FastText(feat.nfeatures, 10, K, pool="attn")
model.load_state_dict(torch.load("cache/ag_attn.pt"))
model.eval()


def explain(text):
    toks = tokenize(text)
    w2i = feat.vocab.w2i
    pos = [i for i, t in enumerate(toks) if t in w2i]
    with torch.no_grad():
        h, a = model.doc_vec(torch.tensor(feat(toks)), torch.tensor([0]), return_weights=True)
        probs = torch.softmax(model.out(h), 1)[0].numpy()
    a = a.numpy()
    tw = np.zeros(len(toks))
    for j, i in enumerate(pos):
        tw[i] += a[j]
    for j in range(len(pos) - 1):
        tw[pos[j]] += a[len(pos) + j] / 2
        tw[pos[j + 1]] += a[len(pos) + j] / 2
    return toks, tw, probs


def show(text):
    toks, tw, probs = explain(text)
    m = tw.max() if len(tw) and tw.max() > 0 else 1
    out = []
    for t, w in zip(toks, tw):
        r = w / m
        if r > 0.6:
            out.append(f"\033[1;41m{t}\033[0m")   # red background = looked at it a lot
        elif r > 0.3:
            out.append(f"\033[1;33m{t}\033[0m")   # yellow
        else:
            out.append(f"\033[2m{t}\033[0m")      # dim
    print(" ".join(out))
    for k in np.argsort(-probs):
        bar = "#" * int(30 * probs[k])
        print(f"  {CLASSES[k]:9s} {100*probs[k]:5.1f}% {bar}")
    oov = [t for t in toks if t not in feat.vocab.w2i]
    if oov:
        print(f"  (unknown words ignored: {', '.join(oov)})")


if len(sys.argv) > 1:
    show(" ".join(sys.argv[1:]))
else:
    print("type a headline (ctrl-c to quit)")
    while True:
        try:
            show(input("> "))
        except (KeyboardInterrupt, EOFError):
            break
