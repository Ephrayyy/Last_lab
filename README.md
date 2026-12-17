# Mini-CLIP from scratch

Future of AI (PGE5) graded lab. A small CLIP trained from scratch on synthetic two-shape
scenes, with controlled tests of what it learned. Nothing is pretrained.

## Run everything

```bash
pip install -r requirements.txt
python run_all.py
```

This generates the data, trains any of the 18 models (6 configurations × seeds 0, 1, 2) that is
missing from `runs/`, runs every evaluation and writes the tables of the write-up to
`results/summary.md`. The 18 trained models are included, so by default they are reused and
the reported numbers come out the same, in about 1 minute.

Retraining everything (`--force`) takes about 1h25 on a laptop CPU, 2 to 6 minutes per model.
All random generators are seeded, but floating-point rounding depends on the machine and the
number of CPU threads, so retrained models can give slightly different numbers. The `plateau30`
models are the most sensitive: a seed may or may not escape the plateau.

```bash
python run_all.py --eval-only   # reuse the trained models in runs/, only evaluate (~1 min)
python run_all.py --force       # retrain everything even if runs/ exists
```

## Files

| File | Role |
|---|---|
| `data.py` | Scene generator: 64×64 images, 2 shapes × 4 colours, side by side or stacked; captions from a fixed template; held-out objects; relation-swap helpers |
| `model.py` | Image CNN, text encoders (Transformer, bag of words), symmetric contrastive loss, hard-negative loss |
| `train.py` | Training loop (one model): `python train.py --text transformer --seed 0` |
| `evaluate.py` | Step 3: Recall@1/5, text→image and image→text, gallery of 100 |
| `tests.py` | Step 4: the two-caption tests |
| `run_all.py` | Runs everything above and writes `results/summary.md` |
| `report/` | Write-up (`writeup.docx`) and `make_figures.py`, which draws its two figures from the trained models |

## Data

- **Splits** (fixed seed 0): `train` 10,000 images, `val` 1,000 (training monitoring only), `test_seen` 2,000, `test_unseen` 1,000.
- **Held-out objects**: *yellow triangle* and *green square*. They never appear in `train`, `val` or `test_seen`, in any position. Every `test_unseen` image contains at least one of them.
- **Captions**: `a {colour} {shape} {left of | right of | above | below} a {colour} {shape}`. Which object the caption names first is random, so the same image can be described as "A left of B" or as "B right of A".

## Models

| Name | Text encoder | Epochs | Position init std | Hard negatives |
|---|---|---|---|---|
| `transformer` | 2-layer Transformer, [CLS] output | 30 | 1.0 | – |
| `bow` | mean of word embeddings + MLP | 30 | – | – |
| `plateau`, `plateau30` | same Transformer | 10, 30 | 0.02 | – |
| `plateau_hn`, `plateau30_hn` | same Transformer | 10, 30 | 0.02 | relation swap |

All models share the same image encoder: a 4-block CNN whose 4×4 feature map is flattened,
not average-pooled, so the position of each shape is kept. Other shared settings: 64-d
embeddings, learned temperature initialised at 0.07, AdamW, batch 256, lr 1e-3 with a
one-cycle schedule.

## Evaluation protocol

- **Retrieval**: 100 `test_seen` images of 100 different scenes, so each query has exactly one correct match. The score is averaged over 10 such galleries (fixed seed). Ties (similarities within 1e-5, e.g. two bag-of-words captions with the same words) are broken at random in expectation: a correct item tied with *t* others at the top counts 1/(*t*+1) for Recall@1.
- **Two-caption tests**: 500 examples per test, the same examples for every model. The model must give the true caption a higher cosine similarity than the altered one. Chance is 50%. A tie, when the two captions get the same embedding, counts as 0.5.
  1. *Relation swap* (`test_seen`): 50/50 mix of "A left of B" → "A right of B" and "A left of B" → "B left of A".
  2. *Colour swap* (`test_seen`): the two objects exchange colours. Only scenes with different colours and different shapes, where the swap creates no held-out object.
  3. *Unseen colour swap* (`test_unseen`): the same alteration, on images that contain a held-out object.
  4. *Unseen colour change* (`test_unseen`): the held-out object gets another colour, so the altered caption describes a familiar object.
- **Spread**: sample standard deviation over the 3 training seeds. `summary.md` also lists every seed separately.

## Outputs

- `results/summary.md`: all tables (mean ± std, and per seed).
- `results/retrieval.json`, `results/tests.json`: raw numbers and protocol.
- `results/retrieval_examples_<model>.png`: text→image top-5 for a few queries, successes and failures.
- `results/test_failures_<model>.png`: the worst test examples of each model.
- `runs/<model>_seed<k>/`: weights, config and per-epoch training log.
- `runs/exploration/`: runs made while choosing the setup (see its README). They are not part of the reported numbers.
