"""
Extension 2: attention pooling instead of averaging.

fastText averages all word/ngram vectors, so "the" counts as much as "touchdown".
The model can learn to shrink vectors of useless words, but the averaging still dilutes
the signal for long documents. Idea: one learned vector u (h numbers, so only 10 extra params!),
    a_t = softmax_t(u . e_t),   doc = sum_t a_t e_t
which is basically the attention from Yang et al. 2016 (HAN) but without any RNN.
Side benefit: a_t tells you which words the model looked at -> explanations for free (explain.py).

Compares mean vs attention on accuracy and train/test time.
"""
import argparse
import json
import os

import torch

from ftx.data import load
from ftx.train import train

p = argparse.ArgumentParser()
p.add_argument("--datasets", default="ag,yelp_p,dbpedia")
args = p.parse_args()

OUT = "results/attention.json"
R = json.load(open(OUT)) if os.path.exists(OUT) else {}
os.makedirs("cache", exist_ok=True)

for ds in args.datasets.split(","):
    tr, te, feat, K = load(ds, ngrams=2, buckets=10_000_000)
    for pool in ["mean", "attn"]:
        for lr in [0.1, 0.25]:
            key = f"{ds}/{pool}/lr{lr}"
            # the AG attention model is needed by predict.py / explain.py, so retrain it if the
            # saved weights are missing (e.g. fresh clone: results are in git, cache/ is not)
            need_model = pool == "attn" and ds == "ag" and lr == 0.25 and not os.path.exists("cache/ag_attn.pt")
            if key in R and not need_model:
                continue
            model, r = train(tr, te, feat.nfeatures, K, lr=lr, pool=pool, verbose=False)
            R[key] = {"test_acc": r["test_acc"], "train_time": r["train_time"], "test_time": r["test_time"]}
            print(f"{key:28s} acc {100*r['test_acc']:.2f}  train {r['train_time']:.0f}s  test {r['test_time']:.1f}s", flush=True)
            json.dump(R, open(OUT, "w"), indent=2)
            if pool == "attn" and ds == "ag" and lr == 0.25:
                torch.save(model.state_dict(), "cache/ag_attn.pt")
