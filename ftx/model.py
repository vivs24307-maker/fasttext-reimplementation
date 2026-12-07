"""
fastText model (Joulin et al. 2016) + hierarchical softmax + my attention pooling variant.

    doc -> lookup feature embeddings (A) -> average -> linear (B) -> softmax

That's literally it. The paper's point is that this rank-constrained linear model
is about as good as CNNs/RNNs on these datasets while being way faster.
"""
import heapq

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FastText(nn.Module):
    def __init__(self, nfeatures, dim, nclass, pool="mean", loss="softmax", class_counts=None):
        super().__init__()
        self.dim, self.nclass, self.pool = dim, nclass, pool
        # fastText initializes the input matrix uniform(-1/dim, 1/dim) and the output matrix to zeros
        if pool == "mean":
            self.emb = nn.EmbeddingBag(nfeatures, dim, mode="mean", sparse=True)
        else:
            # need per-token vectors for attention so plain Embedding
            self.emb = nn.Embedding(nfeatures, dim, sparse=True)
            self.att = nn.Parameter(torch.zeros(dim))  # zeros -> starts out as plain averaging
        nn.init.uniform_(self.emb.weight, -1.0 / dim, 1.0 / dim)

        self.loss_type = loss
        if loss == "softmax":
            self.out = nn.Linear(dim, nclass, bias=False)
            nn.init.zeros_(self.out.weight)
        elif loss == "hs":
            self.hs = HierarchicalSoftmax(dim, class_counts if class_counts is not None else np.ones(nclass))
        else:
            raise ValueError(loss)

    # -- pooling ---------------------------------------------------------------
    def doc_vec(self, x, offsets, return_weights=False):
        if self.pool == "mean":
            return self.emb(x, offsets)
        # attention pooling: score_t = <u, e_t>, softmax inside each doc, weighted sum
        e = self.emb(x)                                         # (N, d)
        B = offsets.shape[0]
        seg = torch.repeat_interleave(torch.arange(B), torch.diff(offsets, append=torch.tensor([x.shape[0]])))
        s = e @ self.att                                        # (N,)
        smax = torch.full((B,), -1e9).scatter_reduce(0, seg, s, reduce="amax", include_self=True)
        w = torch.exp(s - smax[seg])
        z = torch.zeros(B).index_add(0, seg, w)
        w = w / z[seg]
        h = torch.zeros(B, self.dim).index_add(0, seg, w.unsqueeze(1) * e)
        if return_weights:
            return h, w
        return h

    # -- heads -------------------------------------------------------------------
    def forward(self, x, offsets):
        """returns class log-probabilities (B, K)"""
        h = self.doc_vec(x, offsets)
        if self.loss_type == "softmax":
            return F.log_softmax(self.out(h), dim=1)
        return self.hs.log_probs(h)

    def loss(self, x, offsets, y, reduction="sum"):
        h = self.doc_vec(x, offsets)
        if self.loss_type == "softmax":
            return F.cross_entropy(self.out(h), y, reduction=reduction)
        return self.hs.loss(h, y, reduction=reduction)


class HierarchicalSoftmax(nn.Module):
    """Huffman-tree hierarchical softmax (section 2.1 of the paper).
    Frequent classes get short paths so the expected cost is ~ O(h log K) instead of O(hK)."""

    def __init__(self, dim, counts):
        super().__init__()
        K = len(counts)
        self.K = K
        paths, codes = build_huffman(np.asarray(counts, dtype=np.float64))
        D = max(len(p) for p in paths)
        P = np.zeros((K, D), dtype=np.int64)
        C = np.zeros((K, D), dtype=np.float32)
        M = np.zeros((K, D), dtype=np.float32)
        for k in range(K):
            P[k, :len(paths[k])] = paths[k]
            C[k, :len(codes[k])] = codes[k]
            M[k, :len(paths[k])] = 1
        self.register_buffer("paths", torch.from_numpy(P))
        self.register_buffer("codes", torch.from_numpy(C))
        self.register_buffer("mask", torch.from_numpy(M))
        self.depths = [len(p) for p in paths]
        # K-1 internal nodes, each has a vector
        self.nodes = nn.Embedding(max(K - 1, 1), dim, sparse=True)
        nn.init.zeros_(self.nodes.weight)

    def loss(self, h, y, reduction="sum"):
        p, c, m = self.paths[y], self.codes[y], self.mask[y]   # (B, D)
        # only touches the nodes on the path of the true class -> that's where the speedup comes from
        logits = (self.nodes(p) * h.unsqueeze(1)).sum(-1)       # (B, D)
        l = (F.binary_cross_entropy_with_logits(logits, c, reduction="none") * m).sum(1)
        return l.sum() if reduction == "sum" else l.mean()

    def log_probs(self, h):
        # for evaluation just compute the prob of every leaf. fine for small K.
        # (the paper does a DFS with pruning for top-1 when K is huge, see hs_speed.py)
        s = h @ self.nodes.weight.t()                           # (B, K-1)
        s = s[:, self.paths]                                     # (B, K, D)
        sign = 2 * self.codes - 1                                # BCE target is the code, so code 1 -> +logit
        lp = F.logsigmoid(s * sign) * self.mask
        return lp.sum(-1)


def build_huffman(counts):
    """standard huffman coding. returns for each leaf the list of internal node ids
    from root to leaf and the binary code (0 = left, 1 = right)."""
    K = len(counts)
    if K == 1:
        return [[0]], [[0]]
    heap = [(c, i) for i, c in enumerate(counts)]
    heapq.heapify(heap)
    parent = {}
    nxt = K
    while len(heap) > 1:
        c1, a = heapq.heappop(heap)
        c2, b = heapq.heappop(heap)
        parent[a] = (nxt, 0)
        parent[b] = (nxt, 1)
        heapq.heappush(heap, (c1 + c2, nxt))
        nxt += 1
    root = nxt - 1
    paths, codes = [], []
    for k in range(K):
        p, c = [], []
        n = k
        while n != root:
            par, bit = parent[n]
            p.append(par - K)  # internal nodes numbered 0..K-2
            c.append(bit)
            n = par
        paths.append(p[::-1])
        codes.append(c[::-1])
    return paths, codes
