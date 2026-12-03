# Few-shot ability without scale

**Does few-shot text classification need scale, or does the pretraining objective and the
way the task is posed do most of the work?**

Master's Research Project — *Artificial Intelligence: Advanced Topics in AI & ML*, Sofia University.

GPT-3 (Brown et al., 2020) presented few-shot learning as something that emerges at 175B
parameters. Schick & Schütze (2021) answered that a 223M model with a cloze-style task
interface (PET) beats it on SuperGLUE with 32 examples. Both results are expensive to rerun
and both use a fixed public checkpoint, so pretraining and fine-tuning cannot be varied
together.

This project holds scale fixed at **1.17M parameters** and varies the two things that
argument is actually about:

1. **the pretraining objective** — masked LM (BERT-style) vs. causal LM (GPT-style)
2. **the task interface** — a fresh linear head vs. a PET-style cloze head that reuses the
   pretrained output layer and adds no parameters

Everything runs on two CPU cores in about 40 minutes. No GPU, no API keys, no downloaded
checkpoints.

---

## Results

> The presentation in `deck/` covers the causal-LM (GPT-style) arms and the two
> baselines, for time. The masked-LM arms are reported in full below and in
> `results/fewshot.json`; nothing is omitted from the repository.

AG News, 4 classes, full 7,600-example test set, 5 seeds per cell (mean ± sd).

| Arm | K=4 | K=16 | K=64 | K=256 |
|---|---|---|---|---|
| TF-IDF + LogReg | 44.9 ±2.8 | 61.1 ±2.2 | 75.4 ±0.9 | **83.3** ±0.3 |
| Scratch + head | 33.6 ±1.5 | 44.1 ±2.0 | 59.1 ±0.7 | 71.7 ±1.9 |
| Masked LM + head | 61.7 ±4.0 | 72.0 ±1.4 | 77.3 ±0.3 | 80.4 ±1.6 |
| Causal LM + head | 68.7 ±4.6 | 75.1 ±1.1 | 78.9 ±0.7 | 81.0 ±1.5 |
| Masked LM + cloze | 67.1 ±1.3 | 74.4 ±1.5 | 77.5 ±0.6 | 80.1 ±0.7 |
| **Causal LM + prompt** | **71.5** ±1.4 | **77.7** ±0.9 | **79.4** ±0.6 | 80.3 ±0.7 |

Zero-shot cloze, no labels at all: **41.1%** (chance is 25%).

**Three findings.**

1. **Pretraining dominates the low-label regime.** +35 pp at K=4 over an identical
   architecture trained from scratch, from unlabeled text alone. The gain decays to +9 pp
   by K=256.
2. **The task interface is worth labels.** The cloze head beats a linear head by 2.8 pp at
   K=4 while adding zero parameters — roughly what doubling the label budget buys. The
   advantage disappears by K=256, once the head can learn what the prompt encoded.
3. **Causal beat masked at every K**, by 4.3 pp at K=4. This is *not* what the PET
   literature would predict. Under an identical step budget, next-token prediction
   supervises every position while MLM supervises 15% of them, so the causal model simply
   receives more learning signal per step. The 15% masking rate is a confound this project
   does not vary.

**An honest fourth.** By K=256, TF-IDF + logistic regression (83.3%) beats every neural arm.
At this scale pretraining buys label-efficiency, not a higher ceiling.

![few-shot results](results/fig_fewshot.png)
![ablation](results/fig_ablation.png)

The simplified figure used in the talk is `results/fig_talk.png`.

---

## Method

| | |
|---|---|
| Architecture | 2-layer, 128-dim, 4-head pre-LN Transformer, weight-tied embeddings, 1,170,944 parameters |
| Tokenizer | WordPiece, 6,000 types, trained on the corpus |
| Sequence length | 48 tokens |
| Pretraining | first 40,000 AG News documents, **labels discarded**, 3 epochs, AdamW + one-cycle |
| MLM | 15% of tokens selected, 80/10/10 mask/random/unchanged, loss on selected positions |
| CLM | causal mask, next-token prediction over every position |
| Few-shot pool | the **last 60,000** training rows — disjoint from pretraining, so no label leaks |
| Fine-tuning | 150 optimizer steps, AdamW, lr 3e-4, batch ≤32, identical for every arm |
| Pattern | `topic : [MASK] . <text>` (causal: `<text> topic :`) |
| Verbalizers | world / sports / business / technology — each a single token in the vocabulary |

The cloze head adds **no parameters**: the hidden state at the target slot is multiplied by
the tied embedding matrix and restricted to the four verbalizer token ids. The linear head
adds 516 randomly initialised parameters.

Scale, data, architecture, optimizer and step budget are identical across arms, so any gap
is attributable to the objective or to the interface.

---

## Reproducing

```bash
pip install torch tokenizers scikit-learn matplotlib reportlab

python src/pretrain.py --objective clm --epochs 3   # GPT-style, ~10 min on 2 cores
python src/fewshot.py                               # the four arms in the talk, ~10 min
python src/plots.py
python deck/build_deck.py                           # regenerates the PDF from results/
```

To reproduce the full six-arm study, including the BERT-style pretraining:

```bash
python src/pretrain.py --objective mlm --epochs 3   # ~6 min
python src/fewshot.py --all                         # 120 runs, ~15 min
```

`src/fewshot.py` writes every raw number to `results/fewshot.json`; the deck and figures
are generated from that file, so the PDF cannot drift from the measurements.

AG News is downloaded from the
[CharCnn_Keras mirror](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv)
of the corpus released with Zhang et al. (2015); a copy is committed under `data/`.

## Layout

```
src/data.py         the dataset, the tokenizer, and how the three splits are kept apart
src/model.py        the Transformer, and the two heads the project compares
src/pretrain.py     pretraining on unlabeled text (--objective clm or mlm)
src/fewshot.py      the experiment: every arm, every K, every seed
src/plots.py        figures
deck/build_deck.py  the presentation PDF, built from results/*.json
results/            raw accuracies, pretraining logs, figures
```

`src/model.py` is the one to read first: the two heads sit side by side at the bottom of
the file, and the difference between them is the whole project.

## Limitations

- One dataset, one task family. AG News labels map onto single verbalizer tokens; the
  multi-token case is exactly what PET had to be extended for and is not tested here.
- 1.17M parameters pretrained on 40k documents is not a "small LM" in Schick & Schütze's
  sense (ALBERT-xxlarge, 223M, billions of tokens). The direction replicates; the
  magnitudes do not transfer.
- One pattern, one verbalizer set, no PET ensembling, no iPET self-training, no
  unlabeled-data distillation — the mechanism in isolation, not the full method.
- Absolute accuracy is far below published AG News numbers (~95% for a fine-tuned BERT).
  The comparison is between arms under an identical budget, not against the state of the art.
- Fixed hyperparameters across arms: fair, but not necessarily each arm's optimum.

## References

- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Devlin et al. (2019), [BERT](https://arxiv.org/abs/1810.04805)
- Radford et al. (2019), [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- Howard & Ruder (2018), [ULMFiT](https://arxiv.org/abs/1801.06146)
- Brown et al. (2020), [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- Schick & Schütze (2021a), [Exploiting Cloze Questions for Few-Shot Text Classification (PET)](https://arxiv.org/abs/2001.07676) — [code](https://github.com/timoschick/pet)
- Schick & Schütze (2021b), [It's Not Just Size That Matters](https://arxiv.org/abs/2009.07118)
- Zhang et al. (2021), [Revisiting Few-sample BERT Fine-tuning](https://arxiv.org/abs/2006.05987) — [code](https://github.com/asappresearch/revisit-bert-finetuning)
- Lan et al. (2020), [ALBERT](https://arxiv.org/abs/1909.11942)
- Zhang et al. (2015), [Character-level Convolutional Networks (AG News)](https://arxiv.org/abs/1509.01626)
