"""The dataset and the tokenizer.

AG News is 120,000 news headlines, each labeled by a person as one of four
topics. We use it in three disjoint pieces:

    first 40,000 training rows -> pretraining, WITH THE LABELS THROWN AWAY
    last  60,000 training rows -> the pool few-shot examples are drawn from
    the official 7,600-row test set -> scoring, always in full

Keeping the two training pieces separate matters. If the model were pretrained
on the same rows it is later tested with, we could not tell whether it had
learned something about language or simply memorised the answers.
"""
import csv
import os
import random

import numpy as np
import torch
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")

# A model reads "tokens" - common chunks of text, not letters and not quite
# words. MAXLEN is how many of them it looks at per headline.
MAXLEN = 48
VOCAB_SIZE = 6000

# Four tokens with fixed jobs, which is why they get the first four slots.
PAD = 0    # filler, so every headline is the same length
UNK = 1    # a chunk of text the tokenizer has never seen
CLS = 2    # marks the start of a headline
MASK = 3   # "a word was hidden here" - used by masked pretraining

CLASSES = ["World", "Sports", "Business", "Sci/Tech"]

# How many documents each piece of the data gets.
PRETRAIN_DOCS = 40000
FEWSHOT_POOL = 60000


def seed_all(n):
    """Fix every random number generator, so a run can be repeated exactly."""
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)


def load_ag(split):
    """Read AG News. Returns (list of headlines, array of labels 0-3)."""
    texts, labels = [], []
    path = os.path.join(DATA, f"ag_{split}.csv")
    with open(path, newline="", encoding="utf-8") as f:
        for label, title, description in csv.reader(f):
            texts.append((title + ". " + description).replace("\\", " "))
            labels.append(int(label) - 1)          # file uses 1-4, we use 0-3
    return texts, np.array(labels)


def get_tokenizer(texts=None):
    """Load the tokenizer, training it on the corpus the first time.

    A tokenizer splits text into the chunks the model reads. Frequent words
    like "the" become one chunk; rarer ones get split up. The full set of
    chunks it knows is the vocabulary - 6,000 of them here.
    """
    path = os.path.join(DATA, "tok.json")
    if os.path.exists(path):
        return Tokenizer.from_file(path)
    if texts is None:
        raise ValueError("no saved tokenizer yet - pass texts to train one")

    tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.train_from_iterator(texts, trainers.WordPieceTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[MASK]"]))
    tokenizer.save(path)
    return tokenizer


def encode(tokenizer, texts):
    """Headlines -> a grid of token ids, [CLS] first, padded to MAXLEN."""
    out = np.zeros((len(texts), MAXLEN), dtype=np.int64)
    for i, encoded in enumerate(tokenizer.encode_batch(texts)):
        ids = [CLS] + encoded.ids[:MAXLEN - 1]
        out[i, :len(ids)] = ids
    return torch.from_numpy(out)
