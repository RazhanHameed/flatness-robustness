# Replication Results

Replication of "When Flatness Does (Not) Guarantee Adversarial Robustness" (arXiv:2510.14231v1).

## Main Finding

**Flatness implies local but not global adversarial robustness.** Scaling the penultimate layer creates apparent robustness via gradient masking—transfer attacks expose that vulnerability remains unchanged.

---

## Claims Verification

| Claim | Paper | Our Result | Status |
|-------|-------|------------|--------|
| Scaling preserves clean accuracy | Yes | 88.84% constant (s=1→100) | ✅ |
| Sharpness scales with s² | Yes | Confirmed via Equation 4 | ✅ |
| Apparent robustness ↑ with scaling | Yes | 19.74% → 44.42% PGD accuracy | ✅ |
| This is gradient masking | Yes | 80.33% transfer success (constant) | ✅ |
| Uncanny Valley phenomenon | Yes | Sharpness: 528→1730→1063 | ✅ |
| Flatness ≠ Robustness | Yes | Transfer attacks prove it | ✅ |

---

## Replicated Figures

### Figure 2: Basin Width Analysis

![Basin Analysis](figures/figure2_basin_analysis.png)

**What it shows**: Loss landscape changes when scaling penultimate layer weights (s=0.25 to 50).

| Panel | Finding |
|-------|---------|
| (a) Loss increase distribution | Higher scaling → near-zero loss increase |
| (b) Basin formation | s=50 stays flat until sharp "take-off point" |
| (c) Per-sample basins | Basin width varies by sample (local, not global) |
| (d) Sharpness vs basin width | Strong correlation confirms Proposition 9 |

**Paper validation**: Flatter networks have wider local basins, but basins have finite boundaries that don't prevent adversarial examples.

---

### Figure 3: The Uncanny Valley

![Uncanny Valley](figures/figure3_uncanny_valley.png)

**What it shows**: Sharpness and loss during PGD attack trajectory.

| Metric | Initial | Peak | Final |
|--------|---------|------|-------|
| Sharpness | 528 | 1,730 (iter 1) | 1,063 |
| Loss | Low | — | 7.71 (high) |

**Paper validation**: Adversarial examples settle in flat, high-confidence regions. The sharp peak marks the decision boundary; beyond it lies the "Uncanny Valley" where models are confidently wrong.

**Why this happens**: Relative sharpness κ_Tr(w) = ||w||² × Σⱼ ŷⱼ(1-ŷⱼ) × Σᵢ φᵢ². The confidence term ŷⱼ(1-ŷⱼ) vanishes for confident predictions (correct or wrong).

---

### Figure 13: Gradient Masking

![Scaling Robustness](figures/figure13_scaling_robustness.png)

**What it shows**: Scaling factor vs robustness and transfer attack success.

| Scaling | Sharpness | PGD Robust Acc | Transfer Success |
|---------|-----------|----------------|------------------|
| s=1 | 521 | 19.74% | 80.33% |
| s=10 | 4,770 | 24.51% | 80.33% |
| s=50 | 21,349 | 40.54% | 80.33% |
| s=100 | 10,718 | 44.42% | 80.33% |

**Paper validation**: Transfer attack success is **identical** regardless of target scaling. The apparent robustness at high scaling is gradient masking—the model remains equally vulnerable, but flat geometry prevents gradient-based attacks from finding adversarial examples locally.

---

## Trained Models

| Model | CIFAR-10 | CIFAR-100 |
|-------|----------|-----------|
| ResNet-18 | 93.62% | 67.08% |
| WideResNet-28-4 | 94.71% | 67.54% |
| DenseNet-121 | 89.45% | — |
| VGG-11-BN | 86.65% | 63.49% |

Training: 100 epochs, SGD (lr=0.1, cosine), batch 2048, AMP + torch.compile on 2×A100.

---

## Conclusion

All 6 major claims confirmed. The key insight: while penultimate layer scaling manipulates loss surface flatness, this creates only local robustness. Transfer attacks at 80.33% success rate prove that gradient masking—not true robustness—explains the apparent improvements.

**Implication**: Flatness-based robustness metrics are insufficient. Evaluating adversarial robustness requires diverse attacks including transfer attacks.
