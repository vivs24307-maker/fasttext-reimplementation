"""
Use the attention weights of the attention-fastText model as explanations.

1. highlights some test docs -> plots/explanations.html
2. top attended words per class
3. sanity check if the weights mean anything ("deletion test"): delete the word with the
   highest attention vs a random word and see how much accuracy drops. if attention is
   meaningful, deleting the top word should hurt way more.

needs cache/ag_attn.pt (written by attention_exp.py)
"""
import html
import random
from collections import defaultdict

import numpy as np
import torch

from ftx.data import load, load_raw, encode, Encoded, word_ngram_hashes
from ftx.model import FastText
from ftx.train import evaluate

CLASSES = ["World", "Sports", "Business", "Sci/Tech"]

tr, te, feat, K = load("ag", ngrams=2, buckets=10_000_000)
_, _, Xte, yte = load_raw("ag")
model = FastText(feat.nfeatures, 10, K, pool="attn")
model.load_state_dict(torch.load("cache/ag_attn.pt"))
model.eval()


def token_weights(tokens):
    """attention weight per token. a bigram's weight is split between its 2 words."""
    w2i = feat.vocab.w2i
    pos = [i for i, t in enumerate(tokens) if t in w2i]
    ids = [w2i[tokens[i]] for i in pos]
    feats = feat(tokens)
    with torch.no_grad():
        x = torch.tensor(feats)
        h, a = model.doc_vec(x, torch.tensor([0]), return_weights=True)
        lp = torch.log_softmax(model.out(h), 1)[0]
    a = a.numpy()
    tw = np.zeros(len(tokens))
    for j, i in enumerate(pos):
        tw[i] += a[j]
    for j in range(len(ids) - 1):  # bigrams come after the unigrams, in order
        tw[pos[j]] += a[len(ids) + j] / 2
        tw[pos[j + 1]] += a[len(ids) + j] / 2
    return tw, int(lp.argmax())


# ---- 1. html with highlighted examples -------------------------------------
rng = random.Random(0)
idxs = rng.sample(range(len(Xte)), 25)
rows = []
for i in idxs:
    tw, pred = token_weights(Xte[i])
    m = tw.max() if tw.max() > 0 else 1
    spans = " ".join(f'<span style="background: rgba(255,80,0,{w/m:.2f})">{html.escape(t)}</span>'
                     for t, w in zip(Xte[i], tw))
    ok = "✓" if pred == yte[i] else "✗"
    rows.append(f"<p><b>{ok} pred={CLASSES[pred]} / true={CLASSES[yte[i]]}</b><br>{spans}</p>")
with open("plots/explanations.html", "w") as f:
    f.write("<html><meta charset='utf-8'><body style='font-family:sans-serif;max-width:900px'>"
            "<h2>attention-fastText on AG news: which words did it look at?</h2>"
            "<p>darker = higher attention weight (bigram weights split onto their two words)</p>"
            + "\n".join(rows) + "</body></html>")
print("wrote plots/explanations.html")

# ---- 2. top attended words per class ------------------------------------------
sums = defaultdict(lambda: np.zeros(K))
cnts = defaultdict(lambda: np.zeros(K))
for toks, y in zip(Xte, yte):
    tw, _ = token_weights(toks)
    for t, w in zip(toks, tw):
        sums[t][y] += w
        cnts[t][y] += 1
top = {}
for k in range(K):
    cand = [(sums[t][k] / cnts[t][k], t) for t in sums if cnts[t][k] >= 15]
    top[CLASSES[k]] = [t for _, t in sorted(cand, reverse=True)[:12]]
    print(f"{CLASSES[k]:9s}: {', '.join(top[CLASSES[k]])}")
# and the words it ignores the most
allw = [(sums[t].sum() / cnts[t].sum(), t) for t in sums if cnts[t].sum() >= 50]
ignored = [t for _, t in sorted(allw)[:15]]
print("most ignored:", ", ".join(ignored))

# ---- 3. deletion test ----------------------------------------------------------
docs_top, docs_rand = [], []
rng = random.Random(1)
for toks in Xte:
    tw, _ = token_weights(toks)
    j = int(tw.argmax())
    docs_top.append(toks[:j] + toks[j + 1:])
    r = rng.randrange(len(toks))
    docs_rand.append(toks[:r] + toks[r + 1:])
base = evaluate(model, te)
acc_top = evaluate(model, Encoded(*encode(docs_top, feat), yte))
acc_rand = evaluate(model, Encoded(*encode(docs_rand, feat), yte))
print(f"deletion test: full {100*base:.2f} | -top attended word {100*acc_top:.2f} | -random word {100*acc_rand:.2f}")

import json
json.dump({"top_words": top, "most_ignored": ignored,
           "deletion": {"full": base, "minus_top_word": acc_top, "minus_random_word": acc_rand}},
          open("results/explain_ag.json", "w"), indent=2, default=float)
