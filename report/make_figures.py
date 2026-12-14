"""Figures of the write-up (run after run_all.py):  python report/make_figures.py

fig_retrieval.png  two text queries that the bag of words gets wrong, top-3 images for the Transformer and the bag of
                   words (seed 0, gallery 0 of evaluate.py). Green frame = correct image.
fig_two_held.png   unseen colour swap on images with TWO held-out objects: the hardest
                   examples for plateau30_hn (seed 0), with the scores of both models.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data import load_split  # noqa: E402
from evaluate import embed_images, embed_texts, make_galleries  # noqa: E402
from tests import build_tests, score  # noqa: E402
from train import DATA_DIR, load_model  # noqa: E402

OUT = Path(__file__).parent


def wrap(caption: str) -> str:
    for rel in (" left of", " right of", " above", " below"):
        caption = caption.replace(rel + " a", rel + "\na")
    return caption


def frame(ax, ok: bool):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("limegreen" if ok else "red"); sp.set_linewidth(3 if ok else 1)


def fig_retrieval(n_ok=0, n_fail=2, k=3):
    images, scenes = load_split(DATA_DIR, "test_seen")
    g = make_galleries(scenes)[0]
    models = {"Transformer": load_model("transformer_seed0"), "Bag of words": load_model("bow_seed0")}
    sims = {}
    for name, m in models.items():
        sims[name] = embed_texts(m, [scenes[i].caption for i in g]) @ embed_images(m, images[g]).t()
    bow_hit = sims["Bag of words"].argmax(1) == torch.arange(len(g))
    queries = torch.where(bow_hit)[0][:n_ok].tolist() + torch.where(~bow_hit)[0][:n_fail].tolist()

    fig, axes = plt.subplots(len(queries), 1 + 2 * k, figsize=(11, 1.75 * len(queries)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1.9] + [1] * (2 * k)))
    for r, q in enumerate(queries):
        axes[r, 0].text(0.5, 0.5, wrap(scenes[g[q]].caption), ha="center", va="center", fontsize=9)
        axes[r, 0].axis("off")
        for mi, name in enumerate(models):
            top = sims[name][q].topk(k).indices.tolist()
            for c, j in enumerate(top):
                ax = axes[r, 1 + mi * k + c]
                ax.imshow(images[g[j]])
                frame(ax, j == q)
                head = f"$\\bf{{{name.replace(' ', '~')}}}$\n" if r == 0 and c == 1 else ""
                ax.set_title(f"{head}#{c + 1}  {sims[name][q, j]:.2f}", fontsize=7, pad=2)
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.6)
    fig.savefig(OUT / "fig_retrieval.png", dpi=170)
    plt.close(fig)


def fig_two_held(n=3):
    t = build_tests()["unseen_colour_swap"]
    two = np.where(np.array(t["n_held_out"]) == 2)[0]
    hn, tr = load_model("plateau30_hn_seed0"), load_model("transformer_seed0")
    _, st_hn, sa_hn = score(hn, t)
    _, st_tr, sa_tr = score(tr, t)
    worst = two[np.argsort((st_hn - sa_hn)[two])[:n]]

    fig, axes = plt.subplots(1, n, figsize=(9, 2.7))
    for ax, i in zip(axes, worst):
        ax.imshow(t["images"][i]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"true: {t['scenes'][i].caption}\naltered: {t['altered'][i]}", fontsize=7.5)
        ax.set_xlabel(f"plateau30_hn: true {st_hn[i]:.2f} / altered {sa_hn[i]:.2f}\n"
                      f"transformer: true {st_tr[i]:.2f} / altered {sa_tr[i]:.2f}", fontsize=7.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_two_held.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_retrieval()
    fig_two_held()
    print("wrote", OUT / "fig_retrieval.png", "and", OUT / "fig_two_held.png")
