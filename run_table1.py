"""
Reproduce Table 1 of the paper (sentiment / topic classification) on the 4 datasets I could
download: AG news, DBpedia, Yelp polarity, Yahoo answers.

lr is picked from {0.05, 0.1, 0.25, 0.5} on a 5% validation split of train (paper says they
tuned on a validation set too), then retrained on full train and evaluated on test.
h=10, 5 epochs, 10M buckets, same as the paper.
"""
import argparse
import json
import os

from ftx.data import load, train_val_split
from ftx.train import train, evaluate

PAPER = {  # Table 1 numbers from the paper
    "ag": {1: 91.5, 2: 92.5},
    "dbpedia": {1: 98.1, 2: 98.6},
    "yelp_p": {1: 93.8, 2: 95.7},
    "yahoo": {1: 72.0, 2: 72.3},
}

p = argparse.ArgumentParser()
p.add_argument("--datasets", default="ag,dbpedia,yelp_p,yahoo")
p.add_argument("--lrs", default="0.05,0.1,0.25,0.5")
p.add_argument("--out", default="results/table1.json")
args = p.parse_args()

results = json.load(open(args.out)) if os.path.exists(args.out) else {}
for ds in args.datasets.split(","):
    for ng in [1, 2]:
        key = f"{ds}_ngram{ng}"
        if key in results:
            print("skip", key)
            continue
        tr, te, feat, K = load(ds, ngrams=ng, buckets=10_000_000)
        trn, val = train_val_split(tr)
        val_scores = {}
        for lr in map(float, args.lrs.split(",")):
            _, r = train(trn, val, feat.nfeatures, K, lr=lr, verbose=False)
            val_scores[lr] = r["test_acc"]
            print(f"{key} lr={lr} val_acc={r['test_acc']:.4f}", flush=True)
        best_lr = max(val_scores, key=val_scores.get)
        _, r = train(tr, te, feat.nfeatures, K, lr=best_lr, verbose=True)
        results[key] = {"dataset": ds, "ngrams": ng, "best_lr": best_lr, "val_scores": val_scores,
                        "test_acc": r["test_acc"], "train_time": r["train_time"],
                        "test_time": r["test_time"], "paper": PAPER[ds][ng]}
        print(f"==> {key}: test acc {100*r['test_acc']:.2f} (paper {PAPER[ds][ng]})  "
              f"train {r['train_time']:.0f}s", flush=True)
        json.dump(results, open(args.out, "w"), indent=2)
