"""
synthetic typos for the robustness experiment.
each word (len >= 3, alphabetic) gets corrupted with prob p by one random edit:
swap two neighbouring chars / delete a char / insert a char / replace a char.
"""
import random
import string

letters = string.ascii_lowercase


def typo(w, rng):
    i = rng.randrange(len(w))
    op = rng.choice(["swap", "del", "ins", "sub"])
    if op == "swap" and len(w) > 1:
        i = min(i, len(w) - 2)
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    if op == "del":
        return w[:i] + w[i + 1:]
    if op == "ins":
        return w[:i] + rng.choice(letters) + w[i:]
    return w[:i] + rng.choice(letters) + w[i + 1:]


def corrupt_doc(tokens, p, rng):
    return [typo(t, rng) if (len(t) >= 3 and t.isalpha() and rng.random() < p) else t for t in tokens]


def corrupt(docs, p, seed=0):
    rng = random.Random(seed)
    return [corrupt_doc(d, p, rng) for d in docs]
