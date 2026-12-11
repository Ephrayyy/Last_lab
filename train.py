"""Train a mini-CLIP.

    python train.py --text transformer --seed 0
    python train.py --text bow --seed 1 --epochs 20
    python train.py --pos-std 0.02 --epochs 10 --hard-negatives relation --name plateau_hn --seed 0

Writes runs/<name>/model.pt, config.json and log.json.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from data import build_dataset, load_split, mirrored_key, relation_swap_objects, relation_swap_word, save_dataset
from model import MiniCLIP, clip_loss, clip_loss_hard_negatives, to_tensor, tokenize

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
RUNS_DIR = HERE / "runs"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def ensure_data(data_seed: int = 0):
    if not (DATA_DIR / "train.npz").exists() or not (DATA_DIR / "val.npz").exists():
        print("generating dataset ...")
        save_dataset(build_dataset(seed=data_seed), DATA_DIR)


def scene_ids(scenes, table: dict) -> torch.Tensor:
    return torch.tensor([table.setdefault(s.key, len(table)) for s in scenes])


@torch.no_grad()
def evaluate_val(model, images, scenes, device, batch_size=500):
    """Monitoring only: loss and image->text top-1 accuracy inside batches of 500
    (a caption counts as correct if it describes the same scene)."""
    model.eval()
    table, losses, accs = {}, [], []
    for i in range(0, len(scenes), batch_size):
        x = to_tensor(images[i:i + batch_size]).to(device)
        sc = scenes[i:i + batch_size]
        ids = scene_ids(sc, table).to(device)
        logits = model(x, tokenize([s.caption for s in sc]).to(device))
        losses.append(clip_loss(logits, ids).item())
        accs.append((ids[logits.argmax(1)] == ids).float().mean().item())
    model.train()
    return float(np.mean(losses)), float(np.mean(accs))


def train(text: str = "transformer", seed: int = 0, epochs: int = 30, batch_size: int = 256,
          lr: float = 1e-3, device: str = "cpu", name: str | None = None, quiet: bool = False,
          pos_std: float = 1.0, hard_negatives: str = "none"):
    """hard_negatives="relation": each image also gets a relation-swapped caption of its
    own scene (50/50 "word" or "objects" variant, as in test 1) that it must push away."""
    ensure_data()
    set_seed(seed)
    name = name or f"{text}_seed{seed}"
    out = RUNS_DIR / name
    out.mkdir(parents=True, exist_ok=True)

    train_images, train_scenes = load_split(DATA_DIR, "train")
    val_images, val_scenes = load_split(DATA_DIR, "val")

    model = MiniCLIP(text_encoder=text, pos_std=pos_std).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = int(np.ceil(len(train_scenes) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch, pct_start=0.1)

    rng = np.random.default_rng(seed)  # shuffling + caption word order, seeded
    log = []
    t0 = time.time()
    if not quiet:
        print(f"[{name}] {n_params:,} parameters, {epochs} epochs on {device}")

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(train_scenes))
        total = 0.0
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            # Re-draw which object the caption mentions first, so the model sees both
            # "A left of B" and "B right of A" for the same image across epochs.
            batch_scenes = [replace(train_scenes[i], a_first=bool(rng.random() < 0.5)) for i in idx]
            x = to_tensor(train_images[idx]).to(device)
            tok = tokenize([s.caption for s in batch_scenes]).to(device)
            table = {}
            ids = scene_ids(batch_scenes, table).to(device)

            if hard_negatives == "relation":
                hn_caps = [relation_swap_word(s) if rng.random() < 0.5 else relation_swap_objects(s)
                           for s in batch_scenes]
                hn_ids = torch.tensor([table.setdefault(mirrored_key(s), len(table)) for s in batch_scenes]).to(device)
                tok = torch.cat([tok, tokenize(hn_caps).to(device)])
                loss = clip_loss_hard_negatives(model(x, tok), ids, hn_ids)
            else:
                loss = clip_loss(model(x, tok), ids)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)

        val_loss, val_acc = evaluate_val(model, val_images, val_scenes, device)
        temp = 1 / model.logit_scale.exp().item()
        entry = dict(epoch=epoch, train_loss=total / len(order), val_loss=val_loss, val_i2t_acc=val_acc,
                     temperature=temp, elapsed_s=time.time() - t0)
        log.append(entry)
        with open(out / "log.json", "w") as f:  # rewritten every epoch so progress is visible
            json.dump(log, f, indent=2)
        if not quiet:
            print(f"  epoch {epoch:2d}  train {entry['train_loss']:.3f}  val {val_loss:.3f}  "
                  f"val i2t acc {val_acc:.3f}  T={temp:.3f}  {entry['elapsed_s']:.0f}s")

    torch.save(model.state_dict(), out / "model.pt")
    with open(out / "config.json", "w") as f:
        json.dump(dict(text=text, seed=seed, epochs=epochs, batch_size=batch_size, lr=lr, n_params=n_params,
                       pos_std=pos_std, hard_negatives=hard_negatives), f, indent=2)
    with open(out / "log.json", "w") as f:
        json.dump(log, f, indent=2)
    return model, log


def load_model(name: str, device: str = "cpu") -> MiniCLIP:
    with open(RUNS_DIR / name / "config.json") as f:
        cfg = json.load(f)
    model = MiniCLIP(text_encoder=cfg["text"], pos_std=cfg.get("pos_std", 1.0)).to(device)
    model.load_state_dict(torch.load(RUNS_DIR / name / "model.pt", map_location=device))
    return model.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--text", default="transformer", choices=["transformer", "bow"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--pos-std", type=float, default=1.0, help="init std of the transformer position embeddings")
    p.add_argument("--hard-negatives", default="none", choices=["none", "relation"])
    p.add_argument("--name", default=None, help="run name prefix; the run is saved as <name>_seed<seed>")
    a = p.parse_args()
    name = f"{a.name}_seed{a.seed}" if a.name else None
    train(a.text, a.seed, a.epochs, a.batch_size, a.lr, a.device, name=name,
          pos_std=a.pos_std, hard_negatives=a.hard_negatives)
