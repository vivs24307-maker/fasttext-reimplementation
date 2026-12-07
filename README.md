# Bag of Tricks for Efficient Text Classification — reimplementation + ablations + extensions

Paper of the week: **Joulin, Grave, Bojanowski, Mikolov (2016), "Bag of Tricks for Efficient Text Classification"** ([arXiv:1607.01759](https://arxiv.org/abs/1607.01759)), aka the fastText classifier.

What I did:
1. **Reimplemented fastText from scratch in PyTorch** (no `fasttext` library): bag of words + hashed n-grams, averaged embeddings, linear classifier, SGD with linearly decaying lr, Huffman-tree hierarchical softmax.
2. **Reproduced Table 1** on 4 of the 8 datasets → all within ~0.2% of the paper.
3. **Ablations**: n-gram order, embedding dim, number of hash buckets, lr schedule/epochs, softmax vs hierarchical softmax (accuracy + speed up to 300k classes), min word count, seed variance.
4. **Built on top** of it:
   - **Typo robustness**: fastText breaks on misspelled words (OOV) → added char n-gram subwords + a hybrid "subwords only for OOV words" version, tested on synthetic typos.
   - **Attention pooling**: replaced the average with a learned attention (only +10 parameters) → small accuracy gain on AG and free word-level explanations. Plus a small CLI demo (`predict.py`).

Everything runs on a laptop CPU (I used 4 cores, no GPU).

---

## 1. The model in one paragraph

A document is a bag of features: word ids + hashed n-gram ids (bigram `(w1,w2)` → `hash(w1,w2) mod 10M`). Each feature has an embedding of size `h=10`, the doc vector is the **average** of them, then a linear layer + softmax. Trained with plain SGD where lr decays linearly to 0 over training. That's it — no nonlinearity, no word order except what bigrams give. The paper's claim is that this gets about the same accuracy as char-CNNs / deep models on these benchmarks while training in seconds instead of hours.

Code:
| file | what |
|---|---|
| `ftx/data.py` | tokenization, vocab, n-gram hashing (same `h*116049371+id` trick as fastText), char n-grams (FNV-1a), flat array batching |
| `ftx/model.py` | `FastText` (mean or attention pooling), `HierarchicalSoftmax` + Huffman tree |
| `ftx/train.py` | SGD with linear lr decay, evaluation |
| `run_table1.py` | Table 1 reproduction |
| `ablations.py`, `hs_speed.py` | ablations |
| `typo_robustness.py`, `attention_exp.py`, `explain.py`, `predict.py` | extensions |
| `make_plots.py` | figures in `plots/` |

### Setup
```bash
pip install -r requirements.txt
bash scripts/download_data.sh          # ~1.3GB, AG / DBpedia / Yelp polarity / Yahoo answers
python run_table1.py
python ablations.py
python hs_speed.py
python typo_robustness.py
python attention_exp.py && python explain.py
python make_plots.py
python predict.py "nasa launches new mars rover"
```

### One implementation detail that matters: batching
Real fastText does Hogwild SGD with **batch size 1**. In PyTorch that's super slow (python overhead every step), so I used minibatches of 64 but **summed** the loss over the batch instead of averaging. Then every example still takes a step of size ~lr like in fastText. I checked this before doing anything else (`results/batch_sanity.txt`):

| batch | loss reduction | lr | AG acc | time |
|---|---|---|---|---|
| 1 | – | 0.25 | 90.88 (only 1 epoch, too slow) | 46s/epoch |
| 16 | mean | 0.25 | 89.61 | 20s |
| 16 | sum | 0.25 | 91.18 | 19s |
| 64 | sum | 0.25 | **91.30** | **7s** |

With `mean` the effective lr is 16x smaller and it undertrains. Downside of summing: lr=0.5 diverged once (AG unigrams), which wouldn't happen with bs=1. Since lr is picked on validation anyway this didn't matter.

---

## 2. Reproducing Table 1

Setup same as the paper: h=10, 5 epochs, 10M buckets, lr chosen on a 5% validation split of train (from {0.05,0.1,0.25,0.5} for AG, {0.1, 0.25} for the bigger ones because of time).

| dataset | #train | #classes | unigram (paper) | unigram (mine) | +bigram (paper) | +bigram (mine) | my train time |
|---|---|---|---|---|---|---|---|
| AG news | 120k | 4 | 91.5 | **91.30** | 92.5 | **92.34** | 6s / 8s |
| DBpedia | 560k | 14 | 98.1 | **98.29** | 98.6 | **98.58** | 35s / 47s |
| Yelp polarity | 560k | 2 | 93.8 | **93.64** | 95.7 | **95.62** | 53s / 79s |
| Yahoo answers | 1.4M | 10 | 72.0 | **71.88** | 72.3 | **72.33** | 104s / 142s |

![table1](plots/table1_vs_paper.png)

Everything is within 0.2% of the paper. Seed noise on AG is ±0.04 (unigram) / ±0.10 (bigram) over 5 seeds, so the differences are basically noise. Bigrams help most on sentiment (Yelp +2.0) and least on topic classification (DBpedia +0.3), which makes sense — "not good" matters for sentiment but for topic the words alone are enough.

Speed: the paper reports seconds with the C++ code on many threads; my PyTorch version is slower (DBpedia/Yelp were run with 2 threads because I had other stuff running) but still trains on 1.4M docs in ~2 min on a CPU. For comparison the char-CNN baselines in the paper take hours on a GPU.

I couldn't do Sogou / Yelp full / Amazon (didn't have the disk/time) or the YFCC100M tag prediction experiment (dataset is huge and needs registration) — see the hierarchical softmax section for how I approximated that part.

---

## 3. Ablations

All on AG news (+ Yelp P where it's interesting), bigrams, h=10, lr=0.25, 5 epochs unless stated. Raw numbers in `results/ablations.json`.

![ablations](plots/ablations.png)

**n-gram order**

| max n | AG | Yelp P |
|---|---|---|
| 1 | 91.30 | 93.64 |
| 2 | 92.34 | 95.62 |
| 3 | **92.47** | 95.84 |
| 4 | 92.30 | **95.87** |

Bigrams give most of the gain. Trigrams add a bit more on Yelp (paper also used trigrams for some sentiment results), 4-grams don't help — they're too sparse and just add collisions.

**Embedding dim h**

| h | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|
| AG | 90.50 | 92.29 | 92.34 | 92.37 | 92.37 | 92.38 |

Surprising (for me) how small h can be. h=5 is already as good as h=100. The model is "rank-constrained" (paper section 2) and with 4 classes the rank of the final classifier is at most 4 anyway, so h>4 isn't really needed. h=2 is a real bottleneck though. (h=200 with 10M buckets = 8GB of parameters and got OOM-killed, so I stopped at 100.)

**Hashing trick: number of buckets**

| buckets | 10k | 100k | 1M | 10M |
|---|---|---|---|---|
| AG | 90.84 | 92.04 | 92.30 | 92.34 |
| Yelp P | 94.44 | 95.30 | 95.61 | 95.62 |

With 10k buckets basically every bucket is shared by hundreds of bigrams and you lose most of the bigram gain on AG (90.84 is *worse* than unigrams only, 91.30 — the colliding bigrams add noise). 1M buckets is enough, 10M (the paper's value) is almost identical but 10x more memory.

**lr schedule and epochs**

| epochs | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| linear decay (lr 0.25) | 91.17 | 92.17 | 92.34 | **92.51** | 92.46 |
| constant (lr 0.25) | 91.28 | 91.46 | 91.50 | 91.86 | 91.88 |
| constant (lr 0.05) | – | – | 92.20 | 92.24 | – |

![schedule](plots/schedule.png)

Linear decay matters: with a constant lr=0.25 it stays ~0.8 lower even after 20 epochs, because it keeps bouncing around. A small constant lr closes most of the gap but not all. More epochs than 5 helps slightly (92.51 at 10) — the paper's 5 epochs is a speed/accuracy choice.

**min word count**: 1 → 92.34, 2 → 92.34, 5 → 92.29, 10 → 92.32. Rare words don't matter for accuracy, but pruning them shrinks the vocab a lot. So you could use a smaller model for free.

**Softmax vs hierarchical softmax (accuracy)**

| | AG (4 cl.) | DBpedia (14) | Yahoo (10) |
|---|---|---|---|
| softmax | 92.34 (8.6s) | 98.58 (43s) | 72.05 (145s) |
| hierarchical softmax | 92.05 (10.4s) | 98.24 (52s) | 71.65 (157s) |

HS loses 0.3-0.4% and is *slower* here. With ≤14 classes the full softmax is tiny, so there's nothing to save. HS is only meant for many classes:

**Softmax vs HS (speed vs number of classes)** — synthetic benchmark (`hs_speed.py`), output layer only, zipf-distributed labels like real tags, h=10:

| K | softmax µs/example | HS µs/example | speedup | avg path length |
|---|---|---|---|---|
| 10 | 3.3 | 5.0 | 0.7x | 2.9 |
| 1,000 | 5.0 | 6.3 | 0.8x | 6.8 |
| 10,000 | 45.9 | 5.2 | 8.9x | 8.4 |
| 100,000 | 406 | 6.1 | 67x | 9.7 |
| 300,000 | 1243 | 6.8 | **183x** | 10.3 |

![hs](plots/hs_speed.png)

HS cost stays flat (~O(log K), and since the Huffman tree gives frequent classes short paths the *expected* path is only ~10 for 300k classes) while softmax grows linearly. 300k is about the number of tags in the paper's YFCC100M experiment, so this is where their big speedup comes from. Below ~1000 classes the overhead of gathering paths isn't worth it.

---

## 4. Building on top

### 4a. Typo robustness with subword features

**Motivation.** fastText has a closed vocabulary: a typo like `acqusition` isn't in the vocab so the word is silently dropped (and the bigrams around it). Real text (tweets, reviews, OCR) has lots of typos. The authors' follow-up paper (Bojanowski et al. 2017, "Enriching word vectors with subword information") represents a word as its char n-grams — I plugged that into the classifier and stress-tested it.

**Setup** (`typo_robustness.py`): AG news, bigrams, 2M buckets. Each test word (alphabetic, len ≥ 3) gets one random edit (swap / delete / insert / substitute a char) with probability p. Models:
- `word` — original fastText
- `word+aug` — trained on train + a typo'd copy of train (p=0.2)
- `subword` — + char 3–5 grams of every token, hashed into the same buckets
- `subword+aug` — both
- `hybrid+aug` — **my variant**: char n-grams *only* for OOV tokens (more below)

| % words with typo → | 0 | 5 | 10 | 20 | 30 | 50 |
|---|---|---|---|---|---|---|
| word | 92.29 | 91.97 | 91.59 | 91.03 | 89.86 | 86.57 |
| word+aug | **92.32** | **92.12** | **91.87** | **91.45** | 90.54 | 87.66 |
| subword | 91.28 | 91.18 | 90.75 | 90.87 | 90.62 | 89.55 |
| subword+aug | 91.62 | 91.34 | 91.30 | 91.07 | **90.72** | **89.88** |
| hybrid+aug | 92.24 | 92.01 | 91.75 | 91.14 | 90.33 | 88.70 |

(OOV rate of the test tokens goes from 0.9% clean to 30% at p=0.5.)

![typos](plots/typo_robustness.png)

What I learned:
- fastText is already fairly robust to *some* typos — news headlines are redundant enough that losing 10% of the words costs <1%.
- Subwords make the accuracy curve **much flatter** (−1.7 from 0→50% vs −5.7 for word), so at heavy noise they win by 3.3%.
- But subwords **cost ~1% on clean text**. My guess: every word now contributes ~13 char n-gram vectors to the average, so the actual word vector (and the bigrams) get diluted.
- So I tried the **hybrid**: only OOV tokens get char n-grams. On clean text it is basically the word model (92.24), and at 50% typos it still recovers about half of the gap (88.70 vs 86.57). It needs the augmentation though — otherwise OOV words never appear in training and the subword vectors never get trained.
- Data augmentation alone (`word+aug`) is the best option up to ~20% typos. It's honestly the simplest thing that works.

So there's no free lunch: pick `word+aug` if typos are rare, `subword+aug` if the text is very noisy, `hybrid+aug` as a compromise.

### 4b. Attention pooling (+ explanations)

**Motivation.** The average treats "the" and "quarterback" the same. The model can learn small vectors for useless words, but in long docs the useful signal still gets diluted. Idea: one learned vector `u` (h = 10 numbers):

```
a_t = softmax_t(u · e_t)        doc = Σ_t a_t e_t
```

This is the attention from HAN (Yang et al. 2016) but on top of fastText's bag of features instead of an RNN. `u` is initialized to 0 so training starts as exactly fastText.

**Problem I hit:** with the same lr as everything else, `u` exploded (norm ~1e7, accuracy 49%). `u` is shared by all tokens of all 64 docs in the batch and with the summed loss its gradient is huge. Fix: separate lr for `u` (0.01× the main lr). Sweep in `results/attn_lr_sweep.txt` (0.1× still diverged, 0.001× works but slightly worse).

**Results** (bigrams, h=10, best of lr ∈ {0.1, 0.25}):

| | AG | Yelp P | DBpedia |
|---|---|---|---|
| mean (fastText) | 92.34 | 95.62 | 98.58 |
| attention (mine) | **92.63** | **95.68** | **98.59** |
| train time mean → attn | 8s → 17s | 65s → 153s | 42s → 97s |

So: +0.3 on AG (3x the seed std), basically nothing on Yelp/DBpedia, and ~2x slower (my attention uses `Embedding` + scatter ops instead of the fused `EmbeddingBag`, a proper implementation would be faster). Honestly the accuracy gain is small. The more interesting part is the interpretability:

**What does it look at?** (`explain.py`, words with highest average attention per class on AG test)
- World: hostages, iraqis, arafat, embassy, afghan, fallujah, haiti, kashmir, coup, militants
- Sports: quarterback, nascar, auburn, pitcher, eagles, nhl, striker, wenger
- Business: mutual, retailers, enron, unemployment, yukos, mortgage, fannie, debt
- Sci/Tech: xbox, spaceshipone, wi-fi, nasa, dual-core, open-source, voip, saturn
- **most ignored**: reuters, s, ., the, u, ), &lt, #39, a, ",", but, according, of, on, in

It learned by itself to ignore stopwords, punctuation, HTML junk (`#39`, `&lt`) and "reuters" (which appears in every class). Highlighted examples: `plots/explanations.html`.

**Are the explanations faithful?** Attention weights don't always mean anything (Jain & Wallace 2019, "Attention is not explanation"), so I did a quick deletion test: remove the single most-attended word from every test doc vs removing a random word.

| | AG acc |
|---|---|
| full doc | 92.63 |
| − random word | 92.21 (−0.42) |
| − top attended word | 91.89 (−0.74) |

Removing the top word hurts ~1.8x more than a random word, so the weights do point at important words. But the effect is small in absolute terms because the other words + bigrams compensate. Not a super strong test, but it's a sanity check.

**Demo**: `python predict.py "oil prices jump as opec cuts output"` → prints Business 100% with the words colored by attention.

---

## 5. Things that went wrong / notes to self
- **HS predicted the wrong leaf at first** (0.4% accuracy = worse than random!). The sign convention in `log_probs` was flipped compared to the BCE targets in the loss. Took me a while.
- **Attention vector diverged** (see 4b) — shared dense parameter + summed batch loss = huge gradients.
- **OOM on Yahoo**: keeping 1.4M tokenized docs as python lists took ~14GB. Rewrote the loader to stream the csv twice (count vocab → featurize) and cache everything as numpy arrays. Now it uses <1GB while featurizing.
- Running two experiments at once on 4 cores made both of them ~6x slower (thread oversubscription), so the timing numbers are only comparable within a table, not across tables.
- I didn't implement Hogwild (multi-threaded lock-free SGD) — used minibatches instead (see section 1).

## 6. If I had more time
- Sogou / Amazon datasets and the actual YFCC100M tag prediction.
- Product quantization to compress the model (the fastText.zip paper).
- Train the subword vectors with a lower weight vs word vectors instead of the hybrid hack.
- Multi-head attention (a few `u` vectors) — still super cheap.

## References
- Joulin et al. 2016, Bag of Tricks for Efficient Text Classification
- Bojanowski et al. 2017, Enriching Word Vectors with Subword Information
- Zhang, Zhao, LeCun 2015, Character-level Convolutional Networks for Text Classification (datasets)
- Yang et al. 2016, Hierarchical Attention Networks for Document Classification
- Jain & Wallace 2019, Attention is not Explanation
