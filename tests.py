"""Step 4: three controlled two-caption tests.

    python tests.py                          # transformer + bow, seeds 0-2
    python tests.py --encoders transformer_hn  # later, for the hard-negative runs

For each example the model sees one image and two captions, the true one and an altered
one, and must give the true one the higher cosine similarity. Chance = 50%. A tie (the
two captions get exactly the same embedding, which happens with bag of words) counts as
half right, i.e. a coin flip.

Tests (500 examples each, same examples for every model, fixed seed):
  1. relation_swap   test_seen. Each example uses, at random 50/50, one of:
                       word:    "A left of B" -> "A right of B"   (above <-> below)
                       objects: "A left of B" -> "B left of A"
  2. colour_swap     test_seen. The two objects exchange colours:
                       "a red circle left of a blue square" -> "a blue circle left of a red square"
                     Eligible: different colours and different shapes (otherwise the swap is a
                     no-op or just a position swap), and the swap must not create a held-out
                     object (the model could reject it only because the word pair is unknown).
  3. unseen_colour_swap  test_unseen (every image contains a held-out object), same colour
                     swap and same colour/shape eligibility as test 2.
  4. unseen_colour_change  test_unseen. The held-out object gets another colour, so the
                     altered caption describes a FAMILIAR object instead of the novel one:
                       "a yellow triangle left of a red circle" -> "a green triangle left of a red circle"
                     (harder test added after tests 1-3 were run, chosen before seeing its result)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np

from data import (COLOURS, HELD_OUT, Scene, load_split,
                  relation_swap_objects, relation_swap_word)
from evaluate import RESULTS_DIR, TIE_TOL, embed_images, embed_texts, mean_std
from train import DATA_DIR, RUNS_DIR, load_model

N_EXAMPLES = 500
TEST_SEED = 4321
SEEDS = [0, 1, 2]


# ---------------------------------------------------------------------------
# Caption alterations
# ---------------------------------------------------------------------------

def colour_swap(scene: Scene) -> str:
    return replace(scene, colour_a=scene.colour_b, colour_b=scene.colour_a).caption


def held_out_colour_change(scene: Scene, rng: np.random.Generator) -> str:
    """Give the held-out object (one at random if there are two) another colour. The new
    colour must not make it identical to the other object (such scenes never exist)."""
    slots = [slot for slot, obj in (("a", (scene.colour_a, scene.shape_a)), ("b", (scene.colour_b, scene.shape_b)))
             if obj in HELD_OUT]
    slot = slots[rng.integers(len(slots))]
    shape = scene.shape_a if slot == "a" else scene.shape_b
    old = scene.colour_a if slot == "a" else scene.colour_b
    other = (scene.colour_b, scene.shape_b) if slot == "a" else (scene.colour_a, scene.shape_a)
    choices = [c for c in COLOURS if c != old and (c, shape) != other]
    new = choices[rng.integers(len(choices))]
    return replace(scene, **{f"colour_{slot}": new}).caption


def true_captions(scene: Scene) -> set[str]:
    return {replace(scene, a_first=True).caption, replace(scene, a_first=False).caption}


def n_held_out(scene: Scene) -> int:
    """How many of the scene's two objects are held out (1 or 2 in test_unseen). With 2
    (a green square and a yellow triangle), the colour swap turns BOTH into familiar
    objects (green triangle, yellow square), so a preference for familiar words pulls
    toward the altered caption."""
    return sum(obj in HELD_OUT for obj in ((scene.colour_a, scene.shape_a), (scene.colour_b, scene.shape_b)))


def colour_swap_eligible(scene: Scene, allow_held_out_in_alteration: bool) -> bool:
    if scene.colour_a == scene.colour_b or scene.shape_a == scene.shape_b:
        return False
    if not allow_held_out_in_alteration:
        swapped = replace(scene, colour_a=scene.colour_b, colour_b=scene.colour_a)
        if swapped.has_held_out():
            return False
    return True


# ---------------------------------------------------------------------------
# Building the test sets (done once, shared by every model)
# ---------------------------------------------------------------------------

def build_tests(n=N_EXAMPLES, seed=TEST_SEED):
    rng = np.random.default_rng(seed)
    seen_images, seen_scenes = load_split(DATA_DIR, "test_seen")
    unseen_images, unseen_scenes = load_split(DATA_DIR, "test_unseen")

    def pick(candidates):
        candidates = np.asarray(candidates)
        if len(candidates) < n:
            print(f"  warning: only {len(candidates)} eligible examples, using all of them")
            return candidates
        return np.sort(rng.choice(candidates, size=n, replace=False))

    tests = {}

    # 1. relation swap, 50/50 mix of the two variants
    idx = pick(np.arange(len(seen_scenes)))
    variants = np.where(rng.random(len(idx)) < 0.5, "word", "objects")
    altered = [relation_swap_word(seen_scenes[i]) if v == "word" else relation_swap_objects(seen_scenes[i])
               for i, v in zip(idx, variants)]
    tests["relation_swap"] = dict(images=seen_images[idx], scenes=[seen_scenes[i] for i in idx],
                                  altered=altered, variant=list(variants))

    # 2. colour swap on familiar objects
    idx = pick([i for i, s in enumerate(seen_scenes) if colour_swap_eligible(s, allow_held_out_in_alteration=False)])
    tests["colour_swap"] = dict(images=seen_images[idx], scenes=[seen_scenes[i] for i in idx],
                                altered=[colour_swap(seen_scenes[i]) for i in idx])

    # 3. colour swap on images containing a held-out object
    idx = pick([i for i, s in enumerate(unseen_scenes) if colour_swap_eligible(s, allow_held_out_in_alteration=True)])
    tests["unseen_colour_swap"] = dict(images=unseen_images[idx], scenes=[unseen_scenes[i] for i in idx],
                                       altered=[colour_swap(unseen_scenes[i]) for i in idx],
                                       n_held_out=[n_held_out(unseen_scenes[i]) for i in idx])

    # 4. change the colour of the held-out object (drawn after tests 1-3 so they are unchanged)
    idx = pick(np.arange(len(unseen_scenes)))
    tests["unseen_colour_change"] = dict(images=unseen_images[idx], scenes=[unseen_scenes[i] for i in idx],
                                         altered=[held_out_colour_change(unseen_scenes[i], rng) for i in idx])

    # Sanity: every altered caption is different from the true one AND false for the image.
    for name, t in tests.items():
        for s, alt in zip(t["scenes"], t["altered"]):
            assert alt != s.caption and alt not in true_captions(s), (name, s.caption, alt)
    return tests


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score(model, test):
    """Per-example credit: 1 if true caption wins, 0 if altered wins, 0.5 on a tie
    (|difference| < TIE_TOL, i.e. the model cannot tell the two captions apart)."""
    img = embed_images(model, test["images"])
    s_true = (img * embed_texts(model, [s.caption for s in test["scenes"]])).sum(1)
    s_alt = (img * embed_texts(model, test["altered"])).sum(1)
    diff = s_true - s_alt
    tie = diff.abs() < TIE_TOL
    credit = ((diff > 0) & ~tie).float() + 0.5 * tie.float()
    return credit.numpy(), s_true.numpy(), s_alt.numpy()


def run_tests(model, tests):
    out = {}
    for name, t in tests.items():
        credit, _, _ = score(model, t)
        out[name] = float(credit.mean())
        if name == "relation_swap":  # extra breakdown, not a separate test
            v = np.array(t["variant"])
            out["relation_swap[word]"] = float(credit[v == "word"].mean())
            out["relation_swap[objects]"] = float(credit[v == "objects"].mean())
        if name == "unseen_colour_swap":  # extra breakdown, not a separate test
            n = np.array(t["n_held_out"])
            out["unseen_colour_swap[1 held-out]"] = float(credit[n == 1].mean())
            out["unseen_colour_swap[2 held-out]"] = float(credit[n == 2].mean())
    return out


# ---------------------------------------------------------------------------
# Failure examples for the write-up
# ---------------------------------------------------------------------------

def plot_failures(model, tests, path, title, per_test=3):
    import matplotlib.pyplot as plt

    rows = []
    for name, t in tests.items():
        credit, s_true, s_alt = score(model, t)
        order = np.argsort(s_true - s_alt)  # worst first
        for i in order[:per_test]:
            if credit[i] < 1:
                rows.append((name, t["images"][i], t["scenes"][i].caption, t["altered"][i], s_true[i], s_alt[i]))
    if not rows:
        return 0
    fig, axes = plt.subplots(len(rows), 2, figsize=(9, 2.2 * len(rows)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1, 3]))
    for r, (name, img, cap, alt, st, sa) in enumerate(rows):
        axes[r, 0].imshow(img); axes[r, 0].axis("off")
        axes[r, 1].axis("off")
        axes[r, 1].text(0, 0.5, f"{name}\ntrue:     {cap}   ({st:.3f})\naltered: {alt}   ({sa:.3f})",
                        va="center", family="monospace", fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return len(rows)


# ---------------------------------------------------------------------------

def main(encoders, out_name):
    RESULTS_DIR.mkdir(exist_ok=True)
    tests = build_tests()
    sizes = {k: len(v["scenes"]) for k, v in tests.items()}
    sizes["unseen_colour_swap[2 held-out]"] = int(sum(n == 2 for n in tests["unseen_colour_swap"]["n_held_out"]))
    print("examples per test:", sizes)

    per_run, summary = {}, {}
    for enc in encoders:
        runs = []
        for seed in SEEDS:
            name = f"{enc}_seed{seed}"
            if not (RUNS_DIR / name / "model.pt").exists():
                print(f"  missing {name}, skipped")
                continue
            model = load_model(name)
            res = run_tests(model, tests)
            per_run[name] = res
            runs.append(res)
            if seed == 0:
                plot_failures(model, tests, RESULTS_DIR / f"test_failures_{enc}.png",
                              f"Worst test examples, {enc} (seed 0)")
        if runs:
            summary[enc] = {k: mean_std([r[k] for r in runs]) for k in runs[0]}

    with open(RESULTS_DIR / f"{out_name}.json", "w") as f:
        json.dump({"protocol": dict(n_examples=sizes, test_seed=TEST_SEED, seeds=SEEDS, chance=0.5,
                                    tie="counts 0.5", spread="sample std over seeds"),
                   "per_run": per_run, "summary": summary}, f, indent=2)

    cols = ["relation_swap", "relation_swap[word]", "relation_swap[objects]", "colour_swap", "unseen_colour_swap",
            "unseen_colour_change"]
    print(f"\nTwo-caption tests, accuracy %, mean ± std over seeds {SEEDS} (chance 50)")
    print(f"{'encoder':16s}" + "".join(f"{c:>24s}" for c in cols))
    for enc, s in summary.items():
        print(f"{enc:16s}" + "".join(f"{100 * s[c][0]:>16.1f} ± {100 * s[c][1]:4.1f} " for c in cols))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoders", nargs="+", default=["transformer", "bow"])
    p.add_argument("--out", default="tests")
    a = p.parse_args()
    main(a.encoders, a.out)
