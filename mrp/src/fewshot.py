"""The experiment: how well does each approach do with K labeled examples?

Four arms by default - the ones in the talk:

    tfidf_lr        word counts + logistic regression. No neural net at all.
    scratch+head    the model with no pretraining. Shows what pretraining is worth.
    clm+head        pretrained, with a brand-new 4-way classifier. The usual way.
    clm+cloze       pretrained, classifying by filling in a blank. The idea tested.

Pass --all to add the two BERT-style arms (mlm+head, mlm+cloze).

Every arm runs at K = 4, 16, 64 and 256 labeled examples per topic, five times
each with different random draws, and is scored on all 7,600 test headlines.
Five runs matters: few-shot results move by several points depending on which
examples you happen to draw, so a single run proves nothing.

    python src/fewshot.py          # ~15 minutes on two processor cores

Writes every raw number to results/fewshot.json.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from data import (CLS, FEWSHOT_POOL, MASK, MAXLEN, RESULTS, encode,
                  get_tokenizer, load_ag, seed_all)
from model import ClassifierHead, ClozeHead, TinyTransformer

KS = [4, 16, 64, 256]
SEEDS = [0, 1, 2, 3, 4]

# Identical for every arm, so we compare methods and not training budgets.
STEPS, LR, BATCH = 150, 3e-4, 32

torch.set_num_threads(2)

train_texts, train_labels = load_ag("train")
test_texts, test_labels = load_ag("test")
tokenizer = get_tokenizer(train_texts)
vocab_size = tokenizer.get_vocab_size()

# Few-shot examples come from the LAST 60,000 rows. Pretraining used the first
# 40,000, so nothing the model saw unlabeled comes back with a label attached.
pool_texts = train_texts[-FEWSHOT_POOL:]
pool_labels = train_labels[-FEWSHOT_POOL:]
pool_inputs = encode(tokenizer, pool_texts)
test_inputs = encode(tokenizer, test_texts)
test_targets = torch.from_numpy(test_labels)

# --- the pattern and the four words that can fill its blank -----------------
# Each has to be a single token, or one blank could not hold the answer.
TOPIC_WORDS = ["world", "sports", "business", "technology"]
VERBALIZERS = [tokenizer.encode(w, add_special_tokens=False).ids for w in TOPIC_WORDS]
assert all(len(v) == 1 for v in VERBALIZERS), f"not single tokens: {VERBALIZERS}"
VERBALIZERS = torch.tensor([v[0] for v in VERBALIZERS])
PREFIX = tokenizer.encode("topic :", add_special_tokens=False).ids


def apply_pattern(texts, causal):
    """Pour headlines into the pattern. Returns (token ids, where the blank is).

    BERT-style: "[CLS] topic : [MASK] . <headline>" - the blank sits in the
    middle and the model reads around it.
    GPT-style:  "[CLS] <headline> topic :" - the model only looks left, so
    the blank has to be at the end, as the next word.
    """
    ids_out = np.zeros((len(texts), MAXLEN), dtype=np.int64)
    blank_at = np.zeros(len(texts), dtype=np.int64)
    for i, encoded in enumerate(tokenizer.encode_batch(texts)):
        if causal:
            body = encoded.ids[:MAXLEN - 2 - len(PREFIX)]
            ids = [CLS] + body + PREFIX
            blank_at[i] = len(ids) - 1
        else:
            ids = [CLS] + PREFIX + [MASK] + encoded.ids[:MAXLEN - 2 - len(PREFIX)]
            blank_at[i] = 1 + len(PREFIX)
        ids_out[i, :len(ids)] = ids
    return torch.from_numpy(ids_out), torch.from_numpy(blank_at)


_patterned_test = {}


def patterned_test(causal):
    """The test set poured into the pattern. Built once, reused."""
    if causal not in _patterned_test:
        _patterned_test[causal] = apply_pattern(test_texts, causal)
    return _patterned_test[causal]


def draw_examples(k, seed):
    """Pick k examples of each topic. A different draw for every seed."""
    rng = np.random.RandomState(1000 + seed)
    return np.concatenate([rng.choice(np.where(pool_labels == c)[0], k, replace=False)
                           for c in range(4)])


def load_backbone(pretraining):
    """pretraining is 'clm', 'mlm', or 'scratch' for no pretraining at all."""
    model = TinyTransformer(vocab_size, causal=(pretraining == "clm"))
    if pretraining in ("clm", "mlm"):
        model.load_state_dict(torch.load(os.path.join(RESULTS, f"{pretraining}.pt")))
    return model


def train(model, forward, n_examples, labels, seed):
    """The same 150 steps for every neural arm."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    model.train()
    batches = torch.Generator().manual_seed(seed)
    for _ in range(STEPS):
        pick = torch.randint(0, n_examples, (min(BATCH, n_examples),), generator=batches)
        loss = F.cross_entropy(forward(pick), labels[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


@torch.no_grad()
def accuracy(model, forward):
    """Share of the 7,600 test headlines labeled correctly."""
    model.eval()
    correct = 0
    for i in range(0, len(test_targets), 1000):
        chunk = slice(i, i + 1000)
        correct += (forward(chunk).argmax(-1) == test_targets[chunk]).sum().item()
    return correct / len(test_targets)


# --- the arms ---------------------------------------------------------------

def run_classifier(pretraining, k, seed):
    """Bolt a new 4-way layer onto the model and fine-tune everything."""
    seed_all(seed)
    model = ClassifierHead(load_backbone(pretraining))
    chosen = draw_examples(k, seed)
    inputs = pool_inputs[chosen]
    labels = torch.from_numpy(pool_labels[chosen])
    train(model, lambda pick: model(inputs[pick]), len(inputs), labels, seed)
    return accuracy(model, lambda chunk: model(test_inputs[chunk]))


def run_cloze(pretraining, k, seed, zero_shot=False):
    """Classify by filling in the blank. No new parameters anywhere."""
    seed_all(seed)
    causal = pretraining == "clm"
    model = ClozeHead(load_backbone(pretraining), VERBALIZERS)
    test_ids, test_blank = patterned_test(causal)

    def score_test(chunk):
        return model(test_ids[chunk], test_blank[chunk])

    if zero_shot:                      # no training at all - pretraining only
        return accuracy(model, score_test)

    chosen = draw_examples(k, seed)
    ids, blank = apply_pattern([pool_texts[i] for i in chosen], causal)
    labels = torch.from_numpy(pool_labels[chosen])
    train(model, lambda pick: model(ids[pick], blank[pick]), len(ids), labels, seed)
    return accuracy(model, score_test)


def run_tfidf(k, seed):
    """Weighted word counts into a logistic regression. The classic baseline."""
    chosen = draw_examples(k, seed)
    vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
    features = vectorizer.fit_transform([pool_texts[i] for i in chosen])
    classifier = LogisticRegression(max_iter=2000, C=10).fit(features, pool_labels[chosen])
    return float((classifier.predict(vectorizer.transform(test_texts)) == test_labels).mean())


ARMS = {
    "tfidf_lr":     lambda k, s: run_tfidf(k, s),
    "scratch+head": lambda k, s: run_classifier("scratch", k, s),
    "clm+head":     lambda k, s: run_classifier("clm", k, s),
    "clm+cloze":    lambda k, s: run_cloze("clm", k, s),
    "mlm+head":     lambda k, s: run_classifier("mlm", k, s),
    "mlm+cloze":    lambda k, s: run_cloze("mlm", k, s),
}
TALK_ARMS = ["tfidf_lr", "scratch+head", "clm+head", "clm+cloze"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true",
                        help="also run the BERT-style arms (mlm+head, mlm+cloze)")
    args = parser.parse_args()
    arms = list(ARMS) if args.all else TALK_ARMS

    results, started = {}, time.time()
    out = os.path.join(RESULTS, "fewshot.json")

    # Zero-shot first: pretraining and the pattern, with no labels whatsoever.
    for pretraining in ("clm", "mlm"):
        if f"{pretraining}+cloze" in arms:
            score = float(run_cloze(pretraining, 0, SEEDS[0], zero_shot=True))
            results[f"{pretraining}+cloze|0"] = [score]
            print(f"K=   0  {pretraining}+cloze     {score:.3f}", flush=True)

    for k in KS:
        for name in arms:
            scores = [float(ARMS[name](k, seed)) for seed in SEEDS]
            results[f"{name}|{k}"] = scores
            print(f"K={k:4d}  {name:13s} {np.mean(scores):.3f} "
                  f"+/- {np.std(scores):.3f}   ({time.time() - started:.0f}s)", flush=True)
            json.dump(results, open(out, "w"), indent=1)

    print(f"done in {(time.time() - started) / 60:.1f} min")
