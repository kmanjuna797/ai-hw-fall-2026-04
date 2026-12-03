"""The model, and the two ways of getting a topic out of it.

The model is a small Transformer. It does one thing: predict missing words.
Set causal=True and it predicts the next word from the words on its left
(GPT's way). Set causal=False and it predicts a hidden word from the words on
both sides (BERT's way). Nothing else about it changes.

Getting a *topic* out of a model that only predicts words takes a head, and
the two heads at the bottom of this file are what the project compares:

    ClassifierHead  bolt on a new 4-way layer. It starts from random and has
                    never seen the word "business". 516 new parameters.
    ClozeHead       rewrite the question as "topic : ____ . <headline>" and
                    ask which of four words fills the blank. The pretrained
                    output layer already does this. 0 new parameters.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import MAXLEN, PAD

# Model size. Small on purpose: the whole argument is about what you can do
# without scale, and this has to be cheap enough to pretrain from scratch.
WIDTH = 128
LAYERS = 2
HEADS = 4
FEEDFORWARD = 512
DROPOUT = 0.1


class Block(nn.Module):
    """One Transformer layer: attention, then a small feed-forward network."""

    def __init__(self, d, h, ff, p):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.h, self.p = h, p
        self.drop = nn.Dropout(p)

    def forward(self, x, pad_mask, causal):
        B, T, D = x.shape

        # Attention lets every position look at the others. One matrix
        # produces all three roles (query, key, value) at once.
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)

        # The mask says which positions may be looked at. -inf means "never".
        mask = torch.zeros(B, 1, T, T, device=x.device)
        mask = mask.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        if causal:
            # Causal models may not look to the right - that restriction is
            # the entire difference between GPT-style and BERT-style.
            future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            mask = mask.masked_fill(future, float("-inf"))

        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0)

        # Both sub-layers add to the input rather than replacing it, so the
        # original signal always has a path through the network.
        x = x + self.drop(self.proj(attended.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.mlp(self.ln2(x)))


class TinyTransformer(nn.Module):
    """The pretrained body. causal=True is GPT-style, False is BERT-style."""

    def __init__(self, vocab, d=WIDTH, layers=LAYERS, heads=HEADS,
                 ff=FEEDFORWARD, p=DROPOUT, causal=False):
        super().__init__()
        self.causal = causal
        # Two embedding tables: what the token is, and where it sits.
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(MAXLEN, d)
        self.blocks = nn.ModuleList(Block(d, heads, ff, p) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(p)
        self.d = d
        self.apply(self._init)

    @staticmethod
    def _init(m):
        """Start every weight small.

        This matters more than it looks. With PyTorch's default embedding
        init the output scores start out enormous, so the first phase of
        training is spent undoing that - the measured starting error came out
        *worse* than random guessing. std=0.02 is the value from the BERT
        paper, and with it training starts exactly at chance, as it should.
        """
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def hidden(self, ids):
        """Token ids -> one vector per position. Also returns the padding mask."""
        pad_mask = ids == PAD
        x = self.drop(self.emb(ids) + self.pos(torch.arange(ids.size(1), device=ids.device)))
        for block in self.blocks:
            x = block(x, pad_mask, self.causal)
        return self.ln(x), pad_mask

    def word_scores(self, ids):
        """One score per vocabulary word, at every position.

        The output layer is the embedding table reused in reverse ("weight
        tying"). That is why the cloze head needs no new parameters: the
        thing that scores words is already here, trained.
        """
        h, _ = self.hidden(ids)
        return h @ self.emb.weight.T


class ClassifierHead(nn.Module):
    """The conventional approach: average the positions, add a new 4-way layer.

    The new layer is 516 parameters that start from random. With four examples
    per topic there is very little to learn from, which is the whole problem.
    """

    def __init__(self, backbone, n_classes=4):
        super().__init__()
        self.bb = backbone
        self.head = nn.Linear(backbone.d, n_classes)

    def forward(self, ids):
        h, pad_mask = self.bb.hidden(ids)
        keep = (~pad_mask).unsqueeze(-1).float()
        pooled = (h * keep).sum(1) / keep.sum(1)   # average, ignoring padding
        return self.head(pooled)


class ClozeHead(nn.Module):
    """The PET approach: classify by filling in a blank. No new parameters.

    The headline has already been poured into a pattern with a blank in it
    (see fewshot.py). We take the model's word scores at that blank and throw
    away everything except the four topic words. Whichever scores highest is
    the prediction.
    """

    def __init__(self, backbone, verbalizer_ids):
        super().__init__()
        self.bb = backbone
        self.register_buffer("verbalizers", verbalizer_ids, persistent=False)

    def forward(self, ids, blank_pos):
        h, _ = self.bb.hidden(ids)
        at_blank = h[torch.arange(len(ids)), blank_pos]
        return (at_blank @ self.bb.emb.weight.T)[:, self.verbalizers]
