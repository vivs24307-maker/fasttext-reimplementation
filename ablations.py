"""
Ablations on the design choices of fastText.  Most of these on AG news because it's small
enough to run a lot of configs. Some also on yelp_p (sentiment, where word order matters more).

  1. n-gram order        : 1, 2, 3, 4
  2. hidden dim h        : 2 ... 200
  3. hash buckets        : 10k ... 10M  (how much do collisions hurt?)
  4. lr schedule         : linear decay vs constant, and number of epochs
  5. softmax vs hierarchical softmax  (acc + time)
  6. min word count      : pruning the vocab
  7. seeds               : how noisy is all of this?

usage: python ablations.py --which ngrams,dim,...   (default = all)
"""
import argparse
import json
import os

import numpy as np

from ftx.data import load
from ftx.train import train

p = argparse.ArgumentParser()
p.add_argument("--which", default="ngrams,dim,buckets,schedule,loss,mincount,seeds")
p.add_argument("--out", default="results/ablations.json")
args = p.parse_args()

R = json.load(open(args.out)) if os.path.exists(args.out) else {}


def save():
    json.dump(R, open(args.out, "w"), indent=2)


def run(name, ds, ngrams=2, buckets=10_000_000, min_count=1, **kw):
    if name in R:
        return R[name]
    tr, te, feat, K = load(ds, ngrams=ngrams, buckets=buckets, min_count=min_count)
    kw.setdefault("lr", 0.25)
    _, r = train(tr, te, feat.nfeatures, K, verbose=False, **kw)
    out = {"dataset": ds, "ngrams": ngrams, "buckets": buckets, "min_count": min_count,
           "nparams": feat.nfeatures * kw.get("dim", 10), **{k: v for k, v in kw.items()},
           "test_acc": r["test_acc"], "train_time": r["train_time"], "test_time": r["test_time"],
           "history": r["history"]}
    print(f"{name:40s} acc={100*r['test_acc']:.2f}  train={r['train_time']:.1f}s", flush=True)
    R[name] = out
    save()
    return out


which = args.which.split(",")

if "ngrams" in which:
    for ds in ["ag", "yelp_p"]:
        for n in [1, 2, 3, 4]:
            run(f"ngrams/{ds}/n{n}", ds, ngrams=n)

if "dim" in which:
    for ds in ["ag"]:
        for d in [2, 5, 10, 20, 50, 100]:  # h=200 with 10M buckets = 8GB, got OOM killed
            run(f"dim/{ds}/h{d}", ds, ngrams=2, dim=d)

if "buckets" in which:
    for ds in ["ag", "yelp_p"]:
        for b in [10_000, 100_000, 1_000_000, 10_000_000]:
            run(f"buckets/{ds}/b{b}", ds, ngrams=2, buckets=b)

if "schedule" in which:
    for ds in ["ag"]:
        for ep in [1, 2, 5, 10, 20]:
            run(f"schedule/{ds}/decay_ep{ep}", ds, epochs=ep, lr_decay=True, eval_every_epoch=False)
            run(f"schedule/{ds}/const_ep{ep}", ds, epochs=ep, lr_decay=False)
        # constant lr needs a smaller lr probably, try that too so it's fair
        for ep in [5, 10]:
            run(f"schedule/{ds}/const_lr0.05_ep{ep}", ds, epochs=ep, lr_decay=False, lr=0.05)

if "loss" in which:
    for ds in ["ag", "dbpedia", "yahoo"]:
        for loss in ["softmax", "hs"]:
            run(f"loss/{ds}/{loss}", ds, ngrams=2, loss=loss)

if "mincount" in which:
    for mc in [1, 2, 5, 10]:
        run(f"mincount/ag/mc{mc}", "ag", ngrams=2, min_count=mc)

if "seeds" in which:
    for ng in [1, 2]:
        for s in range(5):
            run(f"seeds/ag/n{ng}/s{s}", "ag", ngrams=ng, seed=s)
    for ng in [1, 2]:
        accs = [R[f"seeds/ag/n{ng}/s{s}"]["test_acc"] for s in range(5)]
        print(f"ag ngram={ng}: {100*np.mean(accs):.2f} +- {100*np.std(accs):.2f}")
