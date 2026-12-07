"""
Softmax vs hierarchical softmax: training speed as a function of number of classes K.

The paper's tag prediction experiment (YFCC100M, 312k tags) is where hs really matters, but I
can't download that dataset (it's huge + needs an account). So instead: synthetic benchmark.
Only the output layer is timed (the embedding part is identical for both).
Labels are drawn from a zipf distribution like real tags, so the huffman tree actually helps.
"""
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from ftx.model import HierarchicalSoftmax

torch.set_num_threads(4)
dim, bs, nsteps = 10, 64, 200
out = []
for K in [10, 100, 1_000, 10_000, 100_000, 300_000]:
    rng = np.random.RandomState(0)
    p = 1.0 / np.arange(1, K + 1) ** 1.1
    p /= p.sum()
    counts = (p * 1e7).astype(np.int64) + 1
    labels = torch.from_numpy(rng.choice(K, size=(nsteps, bs), p=p))
    H = torch.randn(nsteps, bs, dim)

    # full softmax
    W = torch.zeros(K, dim, requires_grad=True)
    opt = torch.optim.SGD([W], lr=0.1)
    t = time.time()
    for i in range(nsteps):
        opt.zero_grad()
        F.cross_entropy(H[i] @ W.t(), labels[i], reduction="sum").backward()
        opt.step()
    t_soft = (time.time() - t) / (nsteps * bs)

    # hierarchical softmax
    hs = HierarchicalSoftmax(dim, counts)
    opt = torch.optim.SGD(hs.parameters(), lr=0.1)
    t = time.time()
    for i in range(nsteps):
        opt.zero_grad()
        hs.loss(H[i], labels[i]).backward()
        opt.step()
    t_hs = (time.time() - t) / (nsteps * bs)

    depths = np.array(hs.depths)
    avg_depth = float((depths * p).sum())
    r = {"K": K, "softmax_us_per_ex": 1e6 * t_soft, "hs_us_per_ex": 1e6 * t_hs,
         "speedup": t_soft / t_hs, "hs_avg_depth": avg_depth, "hs_max_depth": int(depths.max())}
    out.append(r)
    print(f"K={K:>7}  softmax {1e6*t_soft:8.1f}us/ex   hs {1e6*t_hs:6.1f}us/ex   "
          f"speedup {t_soft/t_hs:6.1f}x   (expected path len {avg_depth:.1f}, max {depths.max()})", flush=True)

json.dump(out, open("results/hs_speed.json", "w"), indent=2)
