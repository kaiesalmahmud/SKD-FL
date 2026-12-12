# Adaptive Semi-Supervised Federated Learning with Selective Knowledge Distillation

Official code for the paper **"Adaptive Semi-supervised Federated Learning with Selective Knowledge Distillation"**, published at the *2025 IEEE International Conference on Big Data (BigData)*.
DOI: [10.1109/BIGDATA66926.2025.11400749](https://doi.org/10.1109/BIGDATA66926.2025.11400749)

Syeda Faiza Ahmed, Kaies Al Mahmud, Md. Saiful Islam, Lafifa Jamal

---

## Contents

- [Overview](#overview)
- [Method](#method)
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [Running experiments](#running-experiments)
- [Results](#results)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## Overview

Federated Learning (FL) lets many devices train models together without sharing raw data. Three problems still get in the way:

1. **Labels are scarce.** Most FL methods assume each client has a fully labeled dataset.
2. **Poisoning.** A malicious client that trains on poisoned data can damage every other client.
3. **Heterogeneity.** Clients often need their own model architectures, which weight-averaging methods such as FedAvg can't support.

This repository implements a framework that deals with all three:

- **Knowledge distillation instead of weight sharing.** Building on [FedMD](https://arxiv.org/abs/1910.03581), clients exchange *class scores (logits) on a shared public dataset*, not model parameters. Each client can therefore use a different architecture.
- **Selective Knowledge Distillation (SKD).** In each round, only clients whose accuracy passes an **adaptive accuracy threshold** contribute to the global consensus. This filters out poisoned clients.
- **Semi-supervised local training.** Each client fine-tunes on its labeled data, pseudo-labels its unlabeled data, and trains on the combined set.

In experiments on FEMNIST and CIFAR, under i.i.d. and non-i.i.d. splits, the framework stays robust **with 40% of the clients poisoned**.

![Framework overview](figures/framework.png)

## Method

### Baseline: Supervised Federated Distillation (SFD / FedMD)

1. **Transfer learning.** Each client's model (heterogeneous CNNs, see `configs/*.json`) is pre-trained on a large public dataset (MNIST or CIFAR-10) and then fine-tuned on the client's small private dataset.
2. **Communicate.** In each round, every client computes class scores $S_i = f_i(X_{pub})$ on a fresh public *alignment* subset (5,000 samples).
3. **Aggregate.** The server averages the scores into a global consensus $S_{global} = \frac{1}{N}\sum_{i=1}^{N} S_i$.
4. **Digest.** Each client trains its logits to match $S_{global}$ (distillation loss $\lVert S_i - S_{global} \rVert^2$, implemented as an MAE logit-matching step).
5. **Revisit.** Each client trains for a few epochs on its own private data.

If some clients train on poisoned data, their logits corrupt $S_{global}$ and reduce the accuracy of every client, including the honest ones.

### Selective Knowledge Distillation (SKD)

In each round, every client's accuracy $A_i$ is measured on the private test set. Only the clients that pass a threshold $\tau_t$ form the selected set $M$:

$$M = \{\, i \mid A_i \ge \tau_t \,\}, \qquad S^{SKD}_{global} = \frac{1}{|M|}\sum_{i \in M} S_i$$

Because a client that was excluded early can improve later, the threshold adapts every round. The repository implements five selection strategies:

| Paper name | Rule | Module |
|---|---|---|
| Before SKD (SFD baseline) | every client contributes | `skdfl/algorithms/fedmd.py` |
| **SKD Fixed** | static threshold, $A_i > 0.3$ | `skdfl/algorithms/skd_fixed.py` |
| **SKD Avg** | simple average: $\tau_t = \frac{1}{N}\sum_i A_i$ | `skdfl/algorithms/skd_avg.py` |
| **SKD W Avg** | weighted average: each client's logits are weighted by its normalized accuracy | `skdfl/algorithms/skd_weighted_avg.py` |
| **SKD Top25** | top-quartile: only the top 25% of clients by accuracy | `skdfl/algorithms/skd_top25.py` |
| **SKD 25 to 50%** | progressive inclusion: starts at the top 25% and grows by 2% per round up to 50% | `skdfl/algorithms/skd_progressive.py` |

Every module exposes a class called `FedMD` with the same interface, so an experiment switches strategy by changing one import. You can also select one by name:

```python
from skdfl.algorithms import get_algorithm
FedMD = get_algorithm("skd_avg")
```

### Semi-supervised Federated Distillation with SKD (SSFD + SKD)

Each client's private data is split 50/50 into a labeled part and an unlabeled part. Before collaboration starts:

1. The pre-trained model is fine-tuned on the labeled part.
2. It predicts **pseudo-labels** for the unlabeled part.
3. The labeled and pseudo-labeled data are combined into the client's new private dataset.

SKD collaborative training then proceeds as above.

![Semi-supervised flow](figures/semi_supervised_flow.png)

### Threat model

In the poisoning experiments, **4 of the 10 clients (40%)** run a **label-flipping attack** on their private data. The six private classes are swapped in pairs (10↔14, 11↔12, 13↔15), as in the `poisoning()` function of each poisoned, SKD, or SSFD script. The clients with indices 0–3 are the poisoned ones.

## Repository structure

```
SKD-FL/
├── skdfl/                         # Core library
│   ├── data_utils.py              # MNIST / EMNIST / CIFAR loaders, private-data splits, alignment sampling
│   ├── neural_networks.py         # Heterogeneous 2- and 3-layer CNN clients, pre-training helpers
│   ├── utility.py                 # Plotting helpers
│   ├── paths.py                   # Resolves config paths relative to the repo root
│   └── algorithms/
│       ├── fedmd.py               # Baseline SFD / FedMD (no selection)
│       ├── skd_fixed.py           # SKD Fixed (threshold 0.3)
│       ├── skd_avg.py             # SKD Avg
│       ├── skd_weighted_avg.py    # SKD W Avg
│       ├── skd_top25.py           # SKD Top25
│       └── skd_progressive.py     # SKD 25 to 50%
├── experiments/                   # One script per (setting × data environment)
│   ├── sfd/                       # Baseline, no poisoning
│   ├── sfd_poisoned/              # Baseline with 4 poisoned clients (RQ1)
│   ├── skd/                       # Supervised SKD with 4 poisoned clients (RQ2)
│   └── ssfd/                      # Semi-supervised + SKD with 4 poisoned clients (RQ3)
│       └── {femnist,cifar}_{balanced,imbalanced}.py
├── configs/                       # Hyper-parameters and client architectures per environment
├── data/emnist-letters.mat        # EMNIST letters (FEMNIST private data)
├── results/                       # Saved learning curves (*.pkl) for every run in the paper
├── notebooks/                     # Plotting / analysis notebooks
├── figures/                       # Figures used in this README / the paper
├── environment.yml                # Exact conda environment used for the paper
├── requirements.txt               # Minimal pip dependencies
└── pyproject.toml                 # Makes `skdfl` pip-installable
```

### Data environments

| Environment | Public dataset | Private dataset | Private samples per class per client |
|---|---|---|---|
| FEMNIST balanced (i.i.d.) | MNIST | EMNIST letters, classes a–f | 3 |
| FEMNIST imbalanced (non-i.i.d.) | MNIST | EMNIST letters from a single writer per client | about 20 (varies) |
| CIFAR balanced (i.i.d.) | CIFAR-10 | CIFAR-100 subclasses `[0, 2, 20, 63, 71, 82]` | 3 |
| CIFAR imbalanced (non-i.i.d.) | CIFAR-10 | CIFAR-100 superclasses `[0–5]` | 20 per superclass |

All environments use 10 clients (five 2-layer and five 3-layer CNNs with different widths and dropout rates), 20 collaboration rounds, and 5,000 public alignment samples per round.

## Setup

Experiments were run with **Python 3.8** and **TensorFlow 2.12.0** on an NVIDIA RTX 3090 (24 GB).

**Option A, minimal (recommended):**

```bash
conda create -n skdfl python=3.8 -y
conda activate skdfl
pip install -r requirements.txt
pip install -e .          # optional: makes `import skdfl` work from anywhere
```

**Option B, the exact environment from the paper.** Note that this environment also contains many packages unrelated to this project.

```bash
conda env create -f environment.yml
```

**Data.** MNIST, CIFAR-10 and CIFAR-100 are downloaded automatically by `tf.keras.datasets`. The EMNIST letters file used for FEMNIST is included at `data/emnist-letters.mat`.

## Running experiments

The scripts can be run from any directory. They locate the repository root themselves, and relative paths in the configs (`EMNIST_dir`, `result_save_dir`) are resolved against the repository root.

```bash
# RQ1: baseline without and with poisoning
python experiments/sfd/femnist_balanced.py
python experiments/sfd_poisoned/femnist_balanced.py

# RQ2: supervised SKD (40% poisoned)
python experiments/skd/cifar_imbalanced.py

# RQ3: semi-supervised SKD (40% poisoned)
python experiments/ssfd/cifar_balanced.py
```

Each folder has the same four scripts: `femnist_balanced.py`, `femnist_imbalanced.py`, `cifar_balanced.py` and `cifar_imbalanced.py`.

**Custom configuration.** Use `-conf` to pass a config file of your own:

```bash
python experiments/skd/femnist_balanced.py -conf configs/EMNIST_balance_conf.json
```

**Choosing the SKD strategy.** `experiments/skd/*` use **SKD Fixed** and `experiments/ssfd/*` use **SKD 25 to 50%** by default. To run another strategy, change the `from skdfl.algorithms.<module> import FedMD` line near the top of the script to one of the modules in the [method table](#selective-knowledge-distillation-skd).

**Number of poisoned clients.** This is set by `poison_devices = [0,1,2,3]` in each script. The `results/poison-variation/*-p1..p3` runs used 1–3 poisoned clients.

**Outputs.** Each run writes four pickles to `result_save_dir` (for example `./result_CIFAR_balanced/`, which is git-ignored):

| File | Contents |
|---|---|
| `pre_train_result.pkl` | Pre-training history on the public dataset |
| `init_result.pkl` | Fine-tuning history on private data |
| `pooled_train_result.pkl` | Upper-bound accuracy when trained on all clients' pooled private data |
| `col_performance.pkl` | `{client_id: [test accuracy per round]}`, the learning curves used in the paper |

To plot a new run with the notebooks, move its folder into `results/<run-name>/`.

## Results

### Saved runs

`results/` contains the `col_performance.pkl` curves behind every figure in the paper:

| Folder | Experiment |
|---|---|
| `sfd-no-poisoning/` | SFD baseline, no poisoned clients |
| `sfd-poison/` | SFD baseline, 4 poisoned clients ("Before SKD") |
| `poison-variation/*-p1..p3` | SFD baseline with 1, 2 or 3 poisoned clients |
| `skd/`, `skd-avg/`, `skd-w-avg/`, `skd-top25/`, `skd-25to50/` | Supervised SKD variants, 4 poisoned clients |
| `ssfd-fedmd/` | Semi-supervised, no SKD ("SSFD / Before SKD") |
| `ssfd/`, `ssfd-avg/`, `ssfd-w-avg/`, `ssfd-top25/`, `ssfd-25to50/` | Semi-supervised SKD variants, 4 poisoned clients |
| `*-13`, `*-30`, `*_old`, `old-env/` | Extra or earlier runs that the paper's figures don't use |

The notebooks in `notebooks/` regenerate the figures. `results_compact.ipynb` is the most concise of them. Jupyter runs each notebook from its own folder, so the notebooks read `../results/...`.

### RQ1: Poisoning hurts collaborative learning

As more clients are poisoned, accuracy falls for **all** clients. In FEMNIST balanced, the accuracy of non-poisoned clients drops from about 80% to about 65% with 4 poisoned clients. In CIFAR imbalanced it drops from about 52% to about 42%.

| FEMNIST balanced | FEMNIST imbalanced |
|---|---|
| ![](figures/poison-var/femnist-balanced.png) | ![](figures/poison-var/femnist-imbalanced.png) |
| **CIFAR balanced** | **CIFAR imbalanced** |
| ![](figures/poison-var/cifar-balanced.png) | ![](figures/poison-var/cifar-imbalanced.png) |

### RQ2: SKD mitigates poisoning (supervised, 40% poisoned)

SKD generally improves on the baseline for non-poisoned clients. Because poisoned clients now learn only from good models, their accuracy rises as well. **SKD Avg** is the most consistent across environments, and **SKD Fixed** is strong on CIFAR.

| FEMNIST balanced | FEMNIST imbalanced |
|---|---|
| ![](figures/skd/femnist-balanced.png) | ![](figures/skd/femnist-imbalanced.png) |
| **CIFAR balanced** | **CIFAR imbalanced** |
| ![](figures/skd/cifar-balanced.png) | ![](figures/skd/cifar-imbalanced.png) |

### RQ3: SKD in the semi-supervised setting (40% poisoned)

With pseudo-labeled data, SKD still protects honest clients. The paper identifies **SKD Avg** and **SKD W Avg** as the most effective variants in this setting.

| FEMNIST balanced | FEMNIST imbalanced |
|---|---|
| ![](figures/ssfd/femnist-balanced.png) | ![](figures/ssfd/femnist-imbalanced.png) |
| **CIFAR balanced** | **CIFAR imbalanced** |
| ![](figures/ssfd/cifar-balanced.png) | ![](figures/ssfd/cifar-imbalanced.png) |

### Final-round accuracy from the saved runs

The table gives the test accuracy (%) after the last collaboration round, as **non-poisoned / poisoned** client averages. It was computed from `results/*/result_<env>/col_performance.pkl`, where clients 0–3 are the poisoned ones. These are single runs. The learning curves above show the full trajectory.

| Method | FEMNIST bal. | FEMNIST imbal. | CIFAR bal. | CIFAR imbal. |
|---|---|---|---|---|
| SFD, no poisoning (all clients) | 79.7 | 78.0 | 62.8 | 56.0 |
| **Supervised, 40% poisoned** | | | | |
| Before SKD | 66.2 / 23.8 | 56.2 / 15.0 | 56.4 / 30.9 | 45.2 / 24.5 |
| SKD Fixed | 75.3 / 50.5 | **79.7** / 44.6 | **69.6 / 51.5** | 53.1 / **38.9** |
| SKD Avg | **80.0 / 62.9** | 77.4 / 39.0 | 64.6 / 47.9 | **57.2** / 34.1 |
| SKD W Avg | 72.9 / 42.4 | 72.8 / 31.3 | 62.5 / 42.2 | 50.1 / 24.6 |
| SKD Top25 | **80.0** / 51.2 | 77.4 / **45.6** | 54.9 / 27.0 | 55.3 / 34.9 |
| SKD 25 to 50% | 79.5 / 62.1 | 77.3 / 44.3 | 65.8 / 48.2 | 56.3 / 33.9 |
| **Semi-supervised, 40% poisoned** | | | | |
| SSFD (Before SKD) | 44.8 / 17.1 | 37.2 / 11.1 | 25.2 / 8.4 | 37.3 / 18.8 |
| SSFD + SKD Fixed | 53.3 / 33.4 | 51.1 / 23.5 | 30.1 / 23.6 | 49.1 / 29.9 |
| SSFD + SKD Avg | **56.0 / 39.8** | 46.1 / 24.1 | 32.5 / 14.6 | **49.7** / 30.1 |
| SSFD + SKD W Avg | 50.4 / 28.4 | 51.1 / 23.3 | 27.7 / 7.8 | 44.8 / 27.4 |
| SSFD + SKD Top25 | 53.2 / 38.6 | 51.2 / **35.8** | **43.6 / 34.5** | 48.9 / 30.3 |
| SSFD + SKD 25 to 50% | 52.4 / 39.2 | **57.7** / 24.8 | 29.0 / 25.2 | 49.2 / **33.9** |

In every environment, at least one SKD variant beats the no-SKD baseline by a wide margin, for honest clients and poisoned clients alike. The semi-supervised runs use their own private-data settings (see `experiments/ssfd/`), so compare rows within a block, not across blocks.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{ahmed2025adaptive,
  author    = {Ahmed, Syeda Faiza and Al Mahmud, Kaies and Islam, Md. Saiful and Jamal, Lafifa},
  title     = {Adaptive Semi-supervised Federated Learning with Selective Knowledge Distillation},
  booktitle = {2025 IEEE International Conference on Big Data (BigData)},
  pages     = {3345--3354},
  year      = {2025},
  doi       = {10.1109/BIGDATA66926.2025.11400749}
}
```

## Acknowledgements

The baseline framework, data environments and client architectures follow **FedMD** (Li & Wang, *FedMD: Heterogenous Federated Learning via Model Distillation*, [arXiv:1910.03581](https://arxiv.org/abs/1910.03581)).
