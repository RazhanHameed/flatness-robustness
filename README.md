# flatness-robustness

Replication of "When Flatness Does (Not) Guarantee Adversarial Robustness" (arXiv:2510.14231v1).

## Key Finding

**Flatness implies local but not global adversarial robustness.** Transfer attacks succeed equally (80.33%) regardless of scaling—proving apparent robustness is gradient masking, not true robustness.

## Results

All 6 major paper claims confirmed. See [docs/RESULTS.md](docs/RESULTS.md) for full verification.

| Claim | Status |
|-------|--------|
| Scaling preserves clean accuracy | ✅ 88.84% constant |
| Apparent robustness ↑ with scaling | ✅ 19.74% → 44.42% |
| Transfer attacks expose gradient masking | ✅ 80.33% constant |
| Uncanny Valley phenomenon | ✅ Confirmed |

## Figures

### Figure 2: Basin Width Analysis
![Basin](docs/figures/figure2_basin_analysis.png)

### Figure 3: Uncanny Valley
![Uncanny](docs/figures/figure3_uncanny_valley.png)

### Figure 13: Gradient Masking
![Masking](docs/figures/figure13_scaling_robustness.png)

## Quick Start

```bash
uv sync
uv run python main.py                    # Train models
uv run python scripts/run_experiments.py  # Run experiments
```

## Project Structure

```
├── src/flatness/
│   ├── models/      # ResNet, WideResNet, DenseNet, VGG
│   ├── attacks/     # PGD implementation
│   ├── sharpness/   # Relative sharpness (Equation 4)
│   └── training/    # Training with AMP, torch.compile
├── docs/
│   ├── RESULTS.md   # Full results and verification
│   └── figures/     # Replicated figures
└── configs/         # Hydra configs
```

## Citation

```bibtex
@article{walter2025flatness,
  title={When Flatness Does (Not) Guarantee Adversarial Robustness},
  author={Walter, Nils Philipp and Adilova, Linara and Vreeken, Jilles and Kamp, Michael},
  journal={arXiv preprint arXiv:2510.14231},
  year={2025}
}
```
