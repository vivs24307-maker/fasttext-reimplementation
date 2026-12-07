"""makes all the figures in plots/ from the json files in results/"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("plots", exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


# ---- table 1: mine vs paper ----
T = jload("results/table1.json")
if T:
    ds = ["ag", "dbpedia", "yelp_p", "yahoo"]
    ds = [d for d in ds if f"{d}_ngram2" in T]
    fig, ax = plt.subplots(1, len(ds), figsize=(3.2 * len(ds), 3.2))
    for a, d in zip(ax, ds):
        mine = [100 * T[f"{d}_ngram{n}"]["test_acc"] for n in (1, 2)]
        paper = [T[f"{d}_ngram{n}"]["paper"] for n in (1, 2)]
        a.bar([0, 3], paper, width=0.9, label="paper", color="lightgray")
        a.bar([1, 4], mine, width=0.9, label="mine", color="tab:blue")
        a.set_xticks([0.5, 3.5], ["unigram", "+bigram"])
        lo = min(mine + paper)
        a.set_ylim(lo - 2, max(mine + paper) + 1)
        a.set_title(d)
    ax[0].set_ylabel("test acc (%)")
    ax[0].legend()
    plt.tight_layout()
    plt.savefig("plots/table1_vs_paper.png")
    plt.close()

# ---- ablations ----
A = jload("results/ablations.json")
if A:
    def series(prefix, keyfn):
        ks = [k for k in A if k.startswith(prefix)]
        pts = sorted((keyfn(A[k]), 100 * A[k]["test_acc"]) for k in ks)
        return [p[0] for p in pts], [p[1] for p in pts]

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for d in ["ag", "yelp_p"]:
        x, y = series(f"ngrams/{d}/", lambda r: r["ngrams"])
        if x:
            ax[0].plot(x, y, "o-", label=d)
    ax[0].set_xlabel("max n-gram order"); ax[0].set_ylabel("test acc (%)"); ax[0].legend()
    ax[0].set_title("n-grams")

    x, y = series("dim/ag/", lambda r: r["dim"])
    ax[1].semilogx(x, y, "o-", base=2)
    ax[1].set_xlabel("hidden dim h"); ax[1].set_title("embedding dim (AG, bigrams)")

    for d in ["ag", "yelp_p"]:
        x, y = series(f"buckets/{d}/", lambda r: r["buckets"])
        if x:
            ax[2].semilogx(x, y, "o-", label=d)
    ax[2].set_xlabel("# hash buckets"); ax[2].set_title("hashing trick (bigrams)"); ax[2].legend()
    plt.tight_layout()
    plt.savefig("plots/ablations.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    for sched, lab in [("decay", "linear decay, lr=0.25"), ("const", "constant, lr=0.25")]:
        x, y = series(f"schedule/ag/{sched}_ep", lambda r: r["epochs"])
        ax.plot(x, y, "o-", label=lab)
    ax.set_xlabel("epochs"); ax.set_ylabel("test acc (%)"); ax.legend(); ax.set_title("lr schedule (AG)")
    plt.tight_layout()
    plt.savefig("plots/schedule.png")
    plt.close()

# ---- hs speed ----
H = jload("results/hs_speed.json")
if H:
    K = [r["K"] for r in H]
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.loglog(K, [r["softmax_us_per_ex"] for r in H], "o-", label="softmax")
    ax.loglog(K, [r["hs_us_per_ex"] for r in H], "o-", label="hierarchical softmax")
    ax.set_xlabel("number of classes K"); ax.set_ylabel("train time per example (µs)")
    ax.legend(); ax.set_title("output layer cost")
    plt.tight_layout()
    plt.savefig("plots/hs_speed.png")
    plt.close()

# ---- typos ----
Ty = jload("results/typo_ag.json")
if Ty:
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for name, r in Ty.items():
        ps = sorted(r["acc"], key=float)
        ax.plot([100 * float(p) for p in ps], [100 * r["acc"][p] for p in ps], "o-", label=name)
    ax.set_xlabel("% of words with a typo (test set)"); ax.set_ylabel("test acc (%)")
    ax.set_title("typo robustness (AG news)"); ax.legend()
    plt.tight_layout()
    plt.savefig("plots/typo_robustness.png")
    plt.close()

print("done")
