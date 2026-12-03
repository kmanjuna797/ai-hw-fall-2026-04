"""Pretraining: teach the model language, using no labels at all.

Take 40,000 news articles, hide words, make the model guess them, and compare
against the words that were really there. The text is its own answer key, so
no human has to annotate anything. The topic labels in the file are ignored
here - they are only used later, in fewshot.py.

    python src/pretrain.py --objective clm   # next-word, GPT-style  (the talk)
    python src/pretrain.py --objective mlm   # hidden-word, BERT-style

About 10 minutes on two processor cores. Writes results/clm.pt.
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from data import (CLS, MASK, PAD, PRETRAIN_DOCS, RESULTS, encode, get_tokenizer,
                  load_ag, seed_all)
from model import TinyTransformer

MASK_RATE = 0.15    # share of tokens hidden by masked pretraining

parser = argparse.ArgumentParser()
parser.add_argument("--objective", choices=["clm", "mlm"], required=True,
                    help="clm = predict the next word; mlm = predict hidden words")
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--batch-size", type=int, default=128)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

torch.set_num_threads(2)
seed_all(args.seed)

texts, _ = load_ag("train")                 # labels deliberately discarded
tokenizer = get_tokenizer(texts)
vocab_size = tokenizer.get_vocab_size()
inputs = encode(tokenizer, texts[:PRETRAIN_DOCS])

model = TinyTransformer(vocab_size, causal=(args.objective == "clm"))
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
total_steps = args.epochs * (len(inputs) // args.batch_size)
schedule = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, args.lr, total_steps=total_steps, pct_start=0.1)


def next_word_loss(ids):
    """GPT-style. Every position predicts the one after it."""
    scores = model.word_scores(ids[:, :-1])
    targets = ids[:, 1:]
    real = targets != PAD
    return F.cross_entropy(scores[real], targets[real])


def hidden_word_loss(ids):
    """BERT-style. Hide 15% of tokens, predict only those.

    Of the hidden ones: 80% become [MASK], 10% become a random token and 10%
    are left alone. That mixture is from the BERT paper - it stops the model
    assuming a word is only ever wrong where it can see a [MASK] marker.
    """
    real = (ids != PAD) & (ids != CLS)
    chosen = (torch.rand(ids.shape) < MASK_RATE) & real

    corrupted = ids.clone()
    roll = torch.rand(ids.shape)
    corrupted[chosen & (roll < 0.8)] = MASK
    randomise = chosen & (roll >= 0.8) & (roll < 0.9)
    corrupted[randomise] = torch.randint(4, vocab_size, (int(randomise.sum()),))

    scores = model.word_scores(corrupted)
    return F.cross_entropy(scores[chosen], ids[chosen])


loss_fn = next_word_loss if args.objective == "clm" else hidden_word_loss
log, started, step = [], time.time(), 0

for epoch in range(args.epochs):
    order = torch.randperm(len(inputs))
    for i in range(0, len(inputs) - args.batch_size + 1, args.batch_size):
        loss = loss_fn(inputs[order[i:i + args.batch_size]])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        step += 1
        if step % 25 == 0:
            elapsed = time.time() - started
            log.append({"step": step, "loss": loss.item(), "t": elapsed})
            print(f"{args.objective} epoch {epoch} step {step}/{total_steps} "
                  f"loss {loss.item():.3f} {elapsed:.0f}s", flush=True)

os.makedirs(RESULTS, exist_ok=True)
torch.save(model.state_dict(), os.path.join(RESULTS, f"{args.objective}.pt"))
json.dump(log, open(os.path.join(RESULTS, f"pretrain_{args.objective}.json"), "w"))
print(f"done in {(time.time() - started) / 60:.1f} min")
