"""Synthetic scene generator for the mini-CLIP lab.

Each scene is a 64x64 RGB image with two shapes placed either side by side
("horizontal") or one above the other ("vertical"), plus a caption from a fixed
template:  "a {colour} {shape} {relation} a {colour} {shape}".

Because everything is generated, every image comes with its full ground truth
(metadata), which is what makes clean controlled tests possible later on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

IMG_SIZE = 64
SHAPES = ["circle", "square", "triangle"]
COLOURS = {
    "red": (220, 40, 40),
    "green": (40, 180, 60),
    "blue": (50, 90, 230),
    "yellow": (235, 210, 40),
}
BACKGROUND = (25, 25, 25)

# Relation words. For a horizontal scene with A on the left and B on the right,
# both "A left of B" and "B right of A" are true; same for vertical scenes.
RELATIONS = {"horizontal": ("left of", "right of"), "vertical": ("above", "below")}

# Objects (colour, shape) that never appear in training, in any position.
# The model still sees the words "yellow" and "triangle", just never together.
HELD_OUT = {("yellow", "triangle"), ("green", "square")}

ALL_OBJECTS = [(c, s) for c in COLOURS for s in SHAPES]


@dataclass
class Scene:
    layout: str          # "horizontal" or "vertical"
    colour_a: str        # object A is the left one (horizontal) or the top one (vertical)
    shape_a: str
    colour_b: str        # object B is the right one or the bottom one
    shape_b: str
    a_first: bool        # caption mentions A first ("A left of B") or B first ("B right of A")

    @property
    def caption(self) -> str:
        rel_ab, rel_ba = RELATIONS[self.layout]
        a = f"{self.colour_a} {self.shape_a}"
        b = f"{self.colour_b} {self.shape_b}"
        return f"a {a} {rel_ab} a {b}" if self.a_first else f"a {b} {rel_ba} a {a}"

    @property
    def key(self) -> tuple:
        """What the image shows, independent of the caption's word order.
        Two scenes with the same key are described by the same set of true captions."""
        return (self.layout, self.colour_a, self.shape_a, self.colour_b, self.shape_b)

    def has_held_out(self) -> bool:
        return (self.colour_a, self.shape_a) in HELD_OUT or (self.colour_b, self.shape_b) in HELD_OUT


# ---------------------------------------------------------------------------
# Relation swap (used by the tests AND by hard-negative training)
# ---------------------------------------------------------------------------

def parts(scene: Scene):
    """(first object phrase, relation, second object phrase) of the scene's caption."""
    rel_ab, rel_ba = RELATIONS[scene.layout]
    a, b = f"{scene.colour_a} {scene.shape_a}", f"{scene.colour_b} {scene.shape_b}"
    return (a, rel_ab, b) if scene.a_first else (b, rel_ba, a)


def opposite(rel: str) -> str:
    for r1, r2 in RELATIONS.values():
        if rel == r1:
            return r2
        if rel == r2:
            return r1
    raise ValueError(rel)


def relation_swap_word(scene: Scene) -> str:
    first, rel, second = parts(scene)
    return f"a {first} {opposite(rel)} a {second}"


def relation_swap_objects(scene: Scene) -> str:
    first, rel, second = parts(scene)
    return f"a {second} {rel} a {first}"


def mirrored_key(scene: Scene) -> tuple:
    """Key of the scene with the two objects exchanged: both relation-swap captions
    describe exactly this scene."""
    return (scene.layout, scene.colour_b, scene.shape_b, scene.colour_a, scene.shape_a)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _jitter_colour(rgb, rng, amount=15):
    """Small per-image colour noise so the model cannot rely on exact pixel values."""
    return tuple(int(np.clip(v + rng.integers(-amount, amount + 1), 0, 255)) for v in rgb)


def _draw_shape(draw: ImageDraw.ImageDraw, shape: str, cx: float, cy: float, size: float, fill):
    h = size / 2
    if shape == "circle":
        draw.ellipse([cx - h, cy - h, cx + h, cy + h], fill=fill)
    elif shape == "square":
        draw.rectangle([cx - h, cy - h, cx + h, cy + h], fill=fill)
    elif shape == "triangle":
        draw.polygon([(cx, cy - h), (cx - h, cy + h), (cx + h, cy + h)], fill=fill)
    else:
        raise ValueError(shape)


def render(scene: Scene, rng: np.random.Generator) -> np.ndarray:
    """Draw a scene. Each object lives in its own half of the canvas, so they never
    overlap, and the offset along the other axis is kept small so that a horizontal
    scene can never also be read as "above/below" (and vice versa)."""
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), BACKGROUND)
    draw = ImageDraw.Draw(img)
    half = IMG_SIZE // 2

    sizes = rng.integers(12, 21, size=2)          # side / diameter in pixels
    shared = rng.uniform(16, IMG_SIZE - 16)        # common coordinate on the other axis
    objects = [(scene.colour_a, scene.shape_a), (scene.colour_b, scene.shape_b)]

    for i, ((colour, shape), size) in enumerate(zip(objects, sizes)):
        margin = size / 2 + 2
        lo, hi = i * half + margin, (i + 1) * half - margin
        main = rng.uniform(lo, hi)                       # position along the layout axis
        other = shared + rng.uniform(-4, 4)              # small jitter on the other axis
        cx, cy = (main, other) if scene.layout == "horizontal" else (other, main)
        _draw_shape(draw, shape, cx, cy, size, _jitter_colour(COLOURS[colour], rng))

    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def sample_scene(rng: np.random.Generator, objects: list[tuple[str, str]]) -> Scene:
    """Two *different* objects (not the same colour AND shape), so every scene has an
    unambiguous caption."""
    i, j = rng.choice(len(objects), size=2, replace=False)
    (ca, sa), (cb, sb) = objects[i], objects[j]
    layout = "horizontal" if rng.random() < 0.5 else "vertical"
    return Scene(layout, ca, sa, cb, sb, a_first=bool(rng.random() < 0.5))


def sample_unseen_scene(rng: np.random.Generator) -> Scene:
    """A scene that contains at least one held-out object."""
    held = sorted(HELD_OUT)
    first = held[rng.integers(len(held))]
    others = [o for o in ALL_OBJECTS if o != first]
    second = others[rng.integers(len(others))]
    pair = [first, second] if rng.random() < 0.5 else [second, first]
    layout = "horizontal" if rng.random() < 0.5 else "vertical"
    (ca, sa), (cb, sb) = pair
    return Scene(layout, ca, sa, cb, sb, a_first=bool(rng.random() < 0.5))


def make_split(n: int, rng: np.random.Generator, unseen: bool = False):
    seen_objects = [o for o in ALL_OBJECTS if o not in HELD_OUT]
    scenes = [sample_unseen_scene(rng) if unseen else sample_scene(rng, seen_objects) for _ in range(n)]
    images = np.stack([render(s, rng) for s in scenes])
    return images, scenes


def build_dataset(seed: int = 0, n_train: int = 10_000, n_test_seen: int = 2_000, n_test_unseen: int = 1_000,
                  n_val: int = 1_000):
    """Four splits, each drawn from its own random stream so changing one size does
    not change the others.
      train        familiar objects only (no held-out object anywhere)
      val          familiar objects, only used to monitor training (never for reported numbers)
      test_seen    new images, familiar objects  -> retrieval + relation/colour tests
      test_unseen  every image contains at least one held-out object
    """
    rng_train, rng_seen, rng_unseen, rng_val = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4))
    data = {
        "train": make_split(n_train, rng_train),
        "val": make_split(n_val, rng_val),
        "test_seen": make_split(n_test_seen, rng_seen),
        "test_unseen": make_split(n_test_unseen, rng_unseen, unseen=True),
    }
    assert not any(s.has_held_out() for s in data["train"][1]), "held-out object leaked into train"
    assert not any(s.has_held_out() for s in data["val"][1])
    assert not any(s.has_held_out() for s in data["test_seen"][1])
    assert all(s.has_held_out() for s in data["test_unseen"][1])
    return data


def save_dataset(data, out_dir: str | Path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (images, scenes) in data.items():
        np.savez_compressed(out_dir / f"{name}.npz", images=images)
        with open(out_dir / f"{name}.json", "w") as f:
            json.dump([asdict(s) for s in scenes], f)


def load_split(out_dir: str | Path, name: str):
    out_dir = Path(out_dir)
    images = np.load(out_dir / f"{name}.npz")["images"]
    with open(out_dir / f"{name}.json") as f:
        scenes = [Scene(**d) for d in json.load(f)]
    return images, scenes


# ---------------------------------------------------------------------------
# Quick look
# ---------------------------------------------------------------------------

def preview(images, scenes, path, n=16, title=""):
    import matplotlib.pyplot as plt

    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.2))
    for ax, img, s in zip(axes.flat, images[:n], scenes[:n]):
        ax.imshow(img)
        ax.set_title(s.caption.replace(" of a", " of\na").replace(" above a", " above\na").replace(" below a", " below\na"), fontsize=8)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    from collections import Counter

    here = Path(__file__).parent
    data = build_dataset(seed=0)
    save_dataset(data, here / "data")

    for name, (images, scenes) in data.items():
        keys = Counter(s.key for s in scenes)
        print(f"{name:12s} images={images.shape}  distinct scenes={len(keys)}  distinct captions={len({s.caption for s in scenes})}")
        preview(images, scenes, here / "data" / f"preview_{name}.png", title=name)

    train_scenes = data["train"][1]
    print("layouts:", Counter(s.layout for s in train_scenes))
    print("relations:", Counter(s.caption.split()[3] if s.caption.split()[3] in ("above", "below") else " ".join(s.caption.split()[3:5]) for s in train_scenes))
    print("objects (train):", sorted(Counter(o for s in train_scenes for o in [(s.colour_a, s.shape_a), (s.colour_b, s.shape_b)]).items()))
