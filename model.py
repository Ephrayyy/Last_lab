"""Mini-CLIP: a small image encoder, a small text encoder, and the symmetric
contrastive loss that ties them together. Nothing is pretrained."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import COLOURS, SHAPES

# ---------------------------------------------------------------------------
# Tokenizer: the language is a fixed template, so a word-level vocabulary is exact.
# ---------------------------------------------------------------------------

PAD = "<pad>"
VOCAB = [PAD, "a", *COLOURS, *SHAPES, "left", "right", "of", "above", "below"]
WORD2ID = {w: i for i, w in enumerate(VOCAB)}
MAX_LEN = 8  # "a red circle left of a blue square" is the longest caption


def tokenize(captions: list[str]) -> torch.Tensor:
    ids = torch.zeros(len(captions), MAX_LEN, dtype=torch.long)  # 0 = <pad>
    for i, cap in enumerate(captions):
        words = cap.split()
        assert len(words) <= MAX_LEN, cap
        ids[i, : len(words)] = torch.tensor([WORD2ID[w] for w in words])
    return ids


# ---------------------------------------------------------------------------
# Image encoder
# ---------------------------------------------------------------------------

class ImageEncoder(nn.Module):
    """4 conv blocks, 64x64 -> 4x4 feature map, then a linear projection.

    The 4x4 map is *flattened*, not average-pooled: global average pooling would
    throw away where things are in the image, and "left of" / "above" are exactly
    about where things are."""

    def __init__(self, embed_dim: int = 64, width: int = 32):
        super().__init__()
        chans = [3, width, width * 2, width * 4, width * 4]
        blocks = []
        for c_in, c_out in zip(chans[:-1], chans[1:]):
            blocks += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*blocks)                       # -> (B, 4w, 4, 4)
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(chans[-1] * 16, 256), nn.ReLU(), nn.Linear(256, embed_dim))

    def forward(self, x):
        return self.proj(self.features(x))


# ---------------------------------------------------------------------------
# Text encoders
# ---------------------------------------------------------------------------

class BagOfWordsEncoder(nn.Module):
    """Mean of word embeddings, then an MLP.

    It sees WHICH words are in the caption but not their ORDER: "a red circle left of
    a blue square" and "a blue circle left of a red square" contain the same words and
    therefore get exactly the same embedding. Same for "a red circle RIGHT of a blue
    square", whose bag of words equals that of the TRUE caption "a blue square right of
    a red circle". A useful baseline: on the relation-swap and colour-swap tests its two
    candidate captions often have identical embeddings, so it is at chance by construction."""

    def __init__(self, embed_dim: int = 64, d: int = 64):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.mlp = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, embed_dim))

    def forward(self, ids):
        mask = (ids != 0).unsqueeze(-1).float()
        pooled = (self.emb(ids) * mask).sum(1) / mask.sum(1)
        return self.mlp(pooled)


class TransformerTextEncoder(nn.Module):
    """Word embeddings + learned position embeddings, a 2-layer Transformer encoder,
    then the output at the first position ([CLS]-like token we prepend).

    Thanks to the position embeddings and self-attention it CAN, in principle, tell
    "red circle ... blue square" from "blue circle ... red square". Whether training
    actually makes it use that information is what the tests will tell us."""

    def __init__(self, embed_dim: int = 64, d: int = 64, n_layers: int = 2, n_heads: int = 4, pos_std: float = 1.0):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d, padding_idx=0)  # initialised N(0, 1)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        # Position embeddings at the SAME scale as the word embeddings. With the usual
        # small init (std 0.02) the positions are almost invisible at the start, the
        # encoder begins as a bag of words, and training sits on a bag-of-words plateau
        # that only some seeds escape (we measured 3/5 seeds with std 0.02).
        self.pos = nn.Parameter(torch.randn(1, MAX_LEN + 1, d) * pos_std)
        layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=2 * d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, embed_dim)

    def forward(self, ids):
        x = self.emb(ids)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1) + self.pos
        pad = torch.cat([torch.zeros(len(ids), 1, dtype=torch.bool, device=ids.device), ids == 0], dim=1)
        x = self.encoder(x, src_key_padding_mask=pad)
        return self.proj(self.norm(x[:, 0]))


TEXT_ENCODERS = {"bow": BagOfWordsEncoder, "transformer": TransformerTextEncoder}


# ---------------------------------------------------------------------------
# Mini-CLIP
# ---------------------------------------------------------------------------

class MiniCLIP(nn.Module):
    def __init__(self, text_encoder: str = "transformer", embed_dim: int = 64, pos_std: float = 1.0):
        super().__init__()
        self.image_encoder = ImageEncoder(embed_dim)
        kwargs = {"pos_std": pos_std} if text_encoder == "transformer" else {}
        self.text_encoder = TEXT_ENCODERS[text_encoder](embed_dim, **kwargs)
        # Learnable temperature, stored as log(1/T) like in CLIP, initialised at T = 0.07.
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def encode_image(self, images):
        return F.normalize(self.image_encoder(images), dim=-1)

    def encode_text(self, ids):
        return F.normalize(self.text_encoder(ids), dim=-1)

    def forward(self, images, ids):
        img, txt = self.encode_image(images), self.encode_text(ids)
        scale = self.logit_scale.clamp(max=math.log(100)).exp()
        return scale * img @ txt.t()  # (B images, N captions) cosine similarities / T


def clip_loss_hard_negatives(logits: torch.Tensor, scene_ids: torch.Tensor, hn_scene_ids: torch.Tensor) -> torch.Tensor:
    """Contrastive loss with one extra hard-negative caption per image (NegCLIP-style).

    logits: (B images, 2B captions) = the B true captions followed by the B hard negatives.
    - image -> text: each image chooses among all 2B captions, so it must push away its own
      altered caption (and everyone else's).
    - text -> image: only the B true captions are queries (a hard negative has no image).
    The hard negative of image j describes another scene (the mirrored one); if image i in
    the batch shows exactly that scene, that caption is TRUE for i and counts as positive."""
    B = len(scene_ids)
    pos = torch.cat([scene_ids[:, None] == scene_ids[None, :],
                     scene_ids[:, None] == hn_scene_ids[None, :]], dim=1).float()
    loss_i2t = F.cross_entropy(logits, pos / pos.sum(1, keepdim=True))
    pos_t2i = pos[:, :B].t()
    loss_t2i = F.cross_entropy(logits[:, :B].t(), pos_t2i / pos_t2i.sum(1, keepdim=True))
    return (loss_i2t + loss_t2i) / 2


def clip_loss(logits: torch.Tensor, scene_ids: torch.Tensor) -> torch.Tensor:
    """Symmetric contrastive (InfoNCE) loss.

    Standard CLIP assumes the only positive for image i is caption i. Here a batch of
    256 drawn from 180 possible scenes contains many images of the same scene, whose
    captions are all true for each other. Treating them as negatives would push the
    model away from correct answers, so every pair showing the same scene counts as a
    positive (target probability spread evenly over them)."""
    pos = (scene_ids[:, None] == scene_ids[None, :]).float()
    targets = pos / pos.sum(1, keepdim=True)
    loss_i2t = F.cross_entropy(logits, targets)
    loss_t2i = F.cross_entropy(logits.t(), targets)  # pos is symmetric, so same targets
    return (loss_i2t + loss_t2i) / 2


def to_tensor(images_uint8) -> torch.Tensor:
    """(N, 64, 64, 3) uint8 numpy -> (N, 3, 64, 64) float in [-1, 1]."""
    x = torch.from_numpy(images_uint8).permute(0, 3, 1, 2).float()
    return x / 127.5 - 1.0
