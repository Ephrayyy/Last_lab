# Exploration runs (not used for reported numbers)

These runs were made while choosing the training setup. The write-up cites them only to
document the bag-of-words plateau. `run_all.py` does not use or reproduce them: some came
from earlier versions of the code, before the `pos_std` option existed. Their `config.json`
then lacks `pos_std`, and the position init was 0.02.

All runs: transformer text encoder, position-embedding init std 0.02 unless stated otherwise.
The success criterion is validation image→text accuracy above 90% ("escape").

| Folder | Setup | Device | Outcome |
|---|---|---|---|
| `sweep_bs64` | seed 2, batch 64, 30 epochs | CPU | escaped around epoch 22-25, final 100% |
| `sweep_lr3e-3` | seed 2, batch 256, lr 3e-3, 30 epochs | CPU | slow climb, final 94.5% |
| `sweep_ep60` | seed 2, batch 256, 60 epochs | CPU | escaped around epoch 25-30, final 100% |
| `gpu_bs64_ep40_s0..s4` | seeds 0-4, batch 64, 40 epochs | GPU | **3/5 escaped** (seeds 1, 3, 4); seed 0 49%, seed 2 74% |
| `pos1_s0..s4` | seeds 0-4, **position init std 1.0**, batch 256, 30 epochs | CPU | **5/5 escaped**, at epochs 7-9, all 100% |

Conclusion: changing batch size, learning rate or the number of epochs only moved the plateau
around. A position init on the same scale as the word embeddings removed it. That is the
setting used for the main `transformer` model. The `plateau*` models in `runs/` keep std 0.02
on purpose, to study the failure (step 5).
