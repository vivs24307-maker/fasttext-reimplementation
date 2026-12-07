import os
import time

import numpy as np
import torch

from .model import FastText


def evaluate(model, data, bs=4096):
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(data), bs):
            idx = np.arange(i, min(i + bs, len(data)))
            x, off, y = data.batch(idx)
            lp = model(torch.from_numpy(x).long(), torch.from_numpy(off))
            correct += (lp.argmax(1).numpy() == y).sum()
    model.train()
    return correct / len(data)


def train(tr, te, nfeatures, nclass, dim=10, epochs=5, lr=0.25, bs=64, lr_decay=True,
          pool="mean", loss="softmax", seed=0, reduce="sum", att_lr_scale=0.01, verbose=True, eval_every_epoch=False, threads=None):
    """
    SGD with linearly decaying learning rate like in the paper.

    The real fastText does Hogwild SGD with batch size 1. Doing bs=1 in pytorch is
    painfully slow (python overhead per step), so I use small minibatches and SUM the
    loss over the batch instead of averaging, so that the per-example step size is
    roughly the same as fastText's lr. With bs=64 this worked basically the same as
    bs=1 on AG news (checked, see notes in README).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads or int(os.environ.get("FT_THREADS", 4)))

    counts = np.bincount(tr.labels, minlength=nclass)
    model = FastText(nfeatures, dim, nclass, pool=pool, loss=loss, class_counts=counts)
    # the attention vector u is shared by every token of every doc in the batch, so with the summed
    # loss its gradient is huge and it blew up (u went to ~1e7 with lr=0.25). giving it its own
    # smaller lr fixed it. (see README, "things that went wrong")
    att = [p for n, p in model.named_parameters() if n == "att"]
    rest = [p for n, p in model.named_parameters() if n != "att"]
    groups = [{"params": rest, "scale": 1.0}]
    if att:
        groups.append({"params": att, "scale": att_lr_scale})
    opt = torch.optim.SGD(groups, lr=lr)

    n = len(tr)
    steps_per_epoch = (n + bs - 1) // bs
    total = steps_per_epoch * epochs
    step = 0
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        perm = np.random.permutation(n)
        run_loss = 0.0
        for b in range(steps_per_epoch):
            idx = perm[b * bs:(b + 1) * bs]
            x, off, y = tr.batch(idx)
            cur_lr = lr * (1 - step / total) if lr_decay else lr
            for g in opt.param_groups:
                g["lr"] = cur_lr * g["scale"]
            opt.zero_grad()
            l = model.loss(torch.from_numpy(x).long(), torch.from_numpy(off), torch.from_numpy(y))
            if reduce == "sum":
                l.backward()
            else:
                (l / len(idx)).backward()
            opt.step()
            run_loss += l.item() / len(idx)
            step += 1
        rec = {"epoch": ep + 1, "loss": run_loss / steps_per_epoch, "time": time.time() - t0}
        if eval_every_epoch:
            rec["test_acc"] = evaluate(model, te)
        hist.append(rec)
        if verbose:
            print(f"  epoch {ep+1}/{epochs} loss {rec['loss']:.4f} "
                  + (f"acc {rec['test_acc']:.4f} " if "test_acc" in rec else "")
                  + f"({rec['time']:.1f}s)")
    train_time = time.time() - t0
    t1 = time.time()
    acc = evaluate(model, te)
    test_time = time.time() - t1
    return model, {"test_acc": float(acc), "train_time": train_time, "test_time": test_time, "history": hist}
