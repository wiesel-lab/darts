# Target Detection using Denoising Score Matching

Shir Schneorson, [Ami Wiesel](https://www.cs.huji.ac.il/~amiw/)

The Hebrew University of Jerusalem

**[Interactive project page](https://shir-schneorson.github.io/DARTS/)**

Official implementation of *Target Detection using Denoising Score Matching*
(2026), which introduces DARTS.

<p align="center">
  <img src="docs/static/teaser.png" width="800" alt="Detection probability against the implant amplitude for three score models and several smoothing levels">
  <br><em>Detection probability against the target amplitude (Figure 3). Larger smoothing levels suit stronger targets; DARTS selects the level from the unlabeled scene (orange).</em>
</p>

## Abstract

Detecting a known target against a complex background requires both an
expressive statistical model and a detection rule suited to the target regime.
Denoising score matching offers a natural framework for combining the
flexibility of learned background models with the principles of classical
detection theory, allowing the same model to support different target
signatures and statistical tests.

We explore this connection through the one-sided Rao test, establishing a
theoretical link between score estimation accuracy and local detection
performance. Despite its local optimality, the Rao test may lose power as target
amplitude increases, even when the background distribution is known exactly. We
demonstrate how spatial conditioning mitigates this limitation and reveal a role
of smoothing beyond regularization: adapting the test to a target amplitude.

These insights motivate DARTS, a spatially conditioned background score model
with a data-driven smoothing selection rule. Through theoretical analysis and
experiments, we demonstrate how spatial conditioning and amplitude-dependent
smoothing extend the effectiveness of locally optimal detection while preserving
its computational simplicity.

## The method in a few lines

DARTS learns the score of the background from the scene itself by denoising
score matching, conditioned on the neighborhood of each pixel through a
blind-spot encoder. The detector is the one-sided Rao statistic along the target
signature, at a smoothing level chosen without labels:

```python
from src import data, statistics, whitening
from src.model import DARTS, pixels

scene  = data.load(entry, data_dir)                    # an entry of configs/scenes.json
inputs = whitening.prepare(scene, 0.1)                 # whiten, screen the top 10% of the AMF
model  = DARTS.load("checkpoints/experiment1/sandiego.pt")
z, mask = model.image(inputs.fx, inputs.usable, inputs.grid)
c = statistics.contexts(model, z, mask, sigma)         # sigma: the level of the selection rule
score = statistics.rao(model, pixels(z), c, inputs.t, sigma)
```

The selection rule is in `src/noise_level.py`.

## Installation

```bash
git clone https://github.com/wiesel-lab/darts.git
cd darts
pip install -r requirements.txt
bash data/download_data.sh
```

Pavia University has to be placed by hand, see [data/README.md](data/README.md).

Tested with Python 3.12 on macOS. The paper's numbers were produced with Python
3.11 on an Apple M4 Pro, the statistics on its CPU, and training and the DARTS
timings of Table II on its GPU.

## Reproducing the results

Each experiment scores the trained models in `checkpoints/` and writes to
`outputs/`:

```bash
python experiments/experiment1.py   # 8 min on a CPU
python experiments/experiment2.py   # 3 min
python experiments/experiment3.py   # 13 min
python experiments/experiment4.py   # 6 min
```

| Result in paper | Experiment | Command |
|---|---|---|
| Figure 1 (detection maps on San Diego) | 1 | `python experiments/figure1.py` |
| Table II (four scenes, all detectors) | 1 | `python experiments/table2.py` |
| Figure 2 (spatial conditioning, synthetic scene) | 2 | `python experiments/figure2.py` |
| Figure 3 (smoothing level and target amplitude) | 3 | `python experiments/figure3.py` |
| Figure 4 (the selection rule) | 4 | `python experiments/figure4.py` |
| Table III (choices of the smoothing level) | 4 | `python experiments/table3.py` |

The figure and table scripts read `results/`, the committed reference outputs,
so they also run without the first step. Pass `--results outputs/experimentN` to
draw them from your own run, or run everything with
`bash experiments/run_all.sh`. Figures and tables are written to `outputs/`.
Figure 1 recomputes the DARTS map, so it needs the data. Every script documents
its inputs and outputs in `--help`. All randomness is seeded.

**Stored rows.** Some numbers are stored, not computed:
- the detectors run with their authors' code (LRao, OS-VAE, TSTTD, CS-TTD,
  HTD-Mamba, E-CEM, hCEM): their Table II rows are in
  `results/experiment1/baselines.csv`, and the E-CEM and CS-TTD maps of Figure 1
  in `results/experiment1/sandiego-maps.npz`;
- the curves of Figure 3 for the DARTS network trained with LRao's objective
  (`results/experiment3/<background>-lrao-objective.csv`). Three of the runs'
  checkpoints were lost, so they cannot be recomputed.

**Retraining.** `--train` on Experiments 1-3 trains the models anew from
`configs/` on `--device` (MPS or CUDA by default when available). On the M4
Pro's GPU, a model of Experiment 1 or 3 takes about two hours, and the ten small
networks of Experiment 2 about 75 minutes in all. Experiment 4 scores the
shipped models and refuses the output of a `--train` run. Training is seeded; on
a CPU with the same number of threads it repeats bit for bit, but GPU kernels
are not guaranteed to be deterministic, so a retrain on another device can stop
at another step and give other weights.

**Notes on reproducing exactly.**
- The times of Table II depend on the machine.
- The Table II models are the last checkpoint, at a multiple of 500 steps, at or
  before the lowest held-out loss. Pavia University's is the step-12000
  checkpoint of a run stopped by hand at step 12400, so `--train`, which stops by
  patience, trains it longer.
- The paper's Figure 1 was drawn from the step-4900 checkpoint of the San Diego
  model, this package's from step 4500. The false alarms and misses are the same;
  only the gray shading differs.
- Figure 4 is set in Arial; without it, matplotlib uses DejaVu Sans.

## Tests

```bash
pytest tests
```

The statistics are tested against closed forms, and the shipped checkpoints
against `checkpoints/SHA256SUMS`.

## Data

San Diego, ABU-beach-4, Pavia University and MUUFL Gulfport. The scenes are not
redistributed; see [data/README.md](data/README.md) for the sources.

## Repository structure

```
src/
  model.py         the conditional score model (blind-spot encoder, potential head)
  training.py      denoising score matching
  statistics.py    Rao statistic, log-likelihood ratio and GLRT of a model
  noise_level.py   the smoothing-level selection rule
  whitening.py     whitening and screening
  data.py          scenes and target implants
  baselines/       AMF, ACE, CEM, local AMF and ACE, Gaussian mixture
experiments/       one script per experiment, figure and table
configs/           the DARTS recipe, the scenes and the settings of each experiment
checkpoints/       trained models
results/           reference outputs of the experiments
tests/             unit tests
data/              download script
docs/              project page (served via GitHub Pages)
```

## Citation

If you find this work useful, please cite:

```bibtex
@misc{schneorson2026target,
  title  = {Target Detection using Denoising Score Matching},
  author = {Schneorson, Shir and Wiesel, Ami},
  year   = {2026}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

*The code was written by Shir Schneorson. This repository follows the original
code release at [shir-schneorson/DARTS](https://github.com/shir-schneorson/DARTS).*
