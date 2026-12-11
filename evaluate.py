"""Step 3: retrieval on new images of familiar scenes.

    python evaluate.py                          # transformer + bow
    python evaluate.py --encoders transformer bow plateau30 plateau30_hn

Writes results/retrieval.json and results/retrieval_examples_<encoder>.png.

Protocol
- Gallery of 100 images drawn from test_seen, all showing DIFFERENT scenes (different
  scene.key), each paired with its own caption. So every text query has exactly one
  correct image and every image query exactly one correct caption.
- Text -> image: rank the 100 images by cosine similarity to the caption.
  Image -> text: rank the 100 captions by cosine similarity to the image.
- Recall@k = share of queries whose correct match is in the top k.
- One gallery is noisy, so we draw N_GALLERIES galleries (fixed seed, same galleries for
  every model) and average. The spread we report is across the 3 training seeds.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from data import load_split
from model import to_tensor, tokenize
from train import DATA_DIR, load_model

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
GALLERY_SIZE = 100
N_GALLERIES = 10
GALLERY_SEED = 1234
SEEDS = [0, 1, 2]
TEXT_ENCODERS = ["transformer", "bow"]


# ---------------------------------------------------------------------------
# Helpers shared with the later tests
# ---------------------------------------------------------------------------

@torch.no_grad()
def embed_images(model, images, batch_size=500):
    return torch.cat([model.encode_image(to_tensor(images[i:i + batch_size]))
                      for i in range(0, len(images), batch_size)])


@torch.no_grad()
def embed_texts(model, captions, batch_size=1000):
    return torch.cat([model.encode_text(tokenize(captions[i:i + batch_size]))
                      for i in range(0, len(captions), batch_size)])


def mean_std(values):
    """Mean and sample standard deviation (ddof=1) over seeds."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


# ---------------------------------------------------------------------------
# Galleries
# ---------------------------------------------------------------------------

def make_galleries(scenes, n_galleries=N_GALLERIES, size=GALLERY_SIZE, seed=GALLERY_SEED):
    """Each gallery: indices of `size` images of pairwise different scenes."""
    rng = np.random.default_rng(seed)
    galleries = []
    for _ in range(n_galleries):
        chosen, seen = [], set()
        for i in rng.permutation(len(scenes)):
            if scenes[i].key not in seen:
                seen.add(scenes[i].key)
                chosen.append(int(i))
                if len(chosen) == size:
                    break
        assert len(chosen) == size, "not enough distinct scenes"
        galleries.append(np.array(chosen))
    return galleries


def recall_at_k(sim: torch.Tensor, ks=(1, 5)):
    """sim[q, g]: similarity of query q to gallery item g; the correct item for q is g = q."""
    ranks = (sim > sim.diag()[:, None]).sum(1)  # number of items strictly better than the right one
    return {k: float((ranks < k).float().mean()) for k in ks}


def retrieval(model, images, scenes, galleries):
    img_emb = embed_images(model, images)
    txt_emb = embed_texts(model, [s.caption for s in scenes])
    out = {"t2i_R@1": [], "t2i_R@5": [], "i2t_R@1": [], "i2t_R@5": []}
    for g in galleries:
        sim = img_emb[g] @ txt_emb[g].t()   # (image, caption)
        i2t, t2i = recall_at_k(sim), recall_at_k(sim.t())
        out["t2i_R@1"].append(t2i[1]); out["t2i_R@5"].append(t2i[5])
        out["i2t_R@1"].append(i2t[1]); out["i2t_R@5"].append(i2t[5])
    return {k: float(np.mean(v)) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Examples for the write-up
# ---------------------------------------------------------------------------

def plot_examples(model, images, scenes, gallery, path, title, n_success=2, n_fail=2):
    """Text -> image examples: each row is a caption and its top-5 images (green = correct)."""
    import matplotlib.pyplot as plt

    img_emb = embed_images(model, images[gallery])
    txt_emb = embed_texts(model, [scenes[i].caption for i in gallery])
    sim = txt_emb @ img_emb.t()
    top = sim.topk(5, dim=1).indices
    hits = top[:, 0] == torch.arange(len(gallery))
    rows = [("success", int(q)) for q in torch.where(hits)[0][:n_success]] + \
           [("failure", int(q)) for q in torch.where(~hits)[0][:n_fail]]
    if not rows:
        return 0

    fig, axes = plt.subplots(len(rows), 6, figsize=(13, 2.4 * len(rows)), squeeze=False)
    for r, (kind, q) in enumerate(rows):
        axes[r, 0].text(0.5, 0.5, f"[{kind}]\n" + scenes[gallery[q]].caption.replace(" of a", " of\na")
                        .replace(" above a", " above\na").replace(" below a", " below\na"),
                        ha="center", va="center", fontsize=9, wrap=True)
        axes[r, 0].axis("off")
        for c, g in enumerate(top[q].tolist()):
            ax = axes[r, c + 1]
            ax.imshow(images[gallery[g]])
            ax.set_xticks([]); ax.set_yticks([])
            colour = "limegreen" if g == q else "red"
            for spine in ax.spines.values():
                spine.set_edgecolor(colour); spine.set_linewidth(4 if g == q else 1)
            ax.set_title(f"#{c + 1}  {sim[q, g]:.2f}", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return int((~hits).sum())


# ---------------------------------------------------------------------------

def main(encoders=TEXT_ENCODERS):
    RESULTS_DIR.mkdir(exist_ok=True)
    images, scenes = load_split(DATA_DIR, "test_seen")
    galleries = make_galleries(scenes)

    per_run, summary = {}, {}
    for text in encoders:
        runs = []
        for seed in SEEDS:
            name = f"{text}_seed{seed}"
            model = load_model(name)
            res = retrieval(model, images, scenes, galleries)
            per_run[name] = res
            runs.append(res)
            if seed == 0:
                n_fail = plot_examples(model, images, scenes, galleries[0],
                                       RESULTS_DIR / f"retrieval_examples_{text}.png",
                                       f"Text -> image, {text} encoder (seed 0), gallery of {GALLERY_SIZE}")
                print(f"{name}: {n_fail} text->image top-1 failures in gallery 0")
        summary[text] = {k: mean_std([r[k] for r in runs]) for k in runs[0]}

    with open(RESULTS_DIR / "retrieval.json", "w") as f:
        json.dump({"protocol": dict(gallery_size=GALLERY_SIZE, n_galleries=N_GALLERIES, gallery_seed=GALLERY_SEED,
                                    seeds=SEEDS, split="test_seen", spread="sample std over seeds"),
                   "per_run": per_run, "summary": summary}, f, indent=2)

    print(f"\nRetrieval on test_seen, gallery of {GALLERY_SIZE} distinct scenes, "
          f"mean over {N_GALLERIES} galleries, mean ± std over seeds {SEEDS}")
    print(f"{'encoder':14s} {'T->I R@1':>14s} {'T->I R@5':>14s} {'I->T R@1':>14s} {'I->T R@5':>14s}")
    for text, s in summary.items():
        cells = [f"{100 * s[k][0]:5.1f} ± {100 * s[k][1]:4.1f}" for k in ("t2i_R@1", "t2i_R@5", "i2t_R@1", "i2t_R@5")]
        print(f"{text:14s} " + " ".join(f"{c:>14s}" for c in cells))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--encoders", nargs="+", default=TEXT_ENCODERS)
    main(p.parse_args().encoders)
