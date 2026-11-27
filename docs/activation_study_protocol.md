# Faculty-requested LarK activation study

Protocol specified on 27 November 2026, before running the extension. The earlier
frozen UniRepLKNet–OOD-CV-v2 experiment remains valid as a separate study; its
ResNet comparison does not establish a benefit from architecture changes.

## Scope

Modify only the **two stage-4 LarK blocks** of UniRepLKNet-P. Freeze the first
three stages and all downsampling layers in evaluation mode. Cache their common
deterministic outputs on Kaggle, then train stage 4, final normalization, and the
normalized linear classifier. This explicitly scoped partial fine-tuning fits
Kaggle compute and avoids retraining ImageNet from scratch.

| Condition | SE hidden activation | SE gate | FFN activation |
|---|---|---|---|
| original control | ReLU | sigmoid | GELU |
| se_silu | SiLU | sigmoid | GELU |
| gate_hardsigmoid | ReLU | hard-sigmoid | GELU |
| se_silu_gate_hardsigmoid | SiLU | hard-sigmoid | GELU |
| ffn_silu | ReLU | sigmoid | SiLU |

Every condition has identical trainable parameter count, pretrained parameter
tensors, initial classifier, training budget, preprocessing, and paired batch
orders. Kernels, channels, GRN, residuals, stem GELU, and downsampling do not
change. SE variants form a 2×2 factorial comparison; FFN replacement is separate.
No extra architecture change is added that would obscure attribution.

The official SE gate uses `F.sigmoid`, not an `nn.Sigmoid` module. A blanket
module replacement would miss it. The implementation replaces that SE forward
explicitly, retains the learned convolutions, and checks original equivalence.

## Fixed recipe

- Official train / phase-1 validation / phase-2 test labels; same exact-RGB audit
  as the original experiment. Test-preserving duplicate handling, repeated CSV
  rows counted once, unreferenced files unused, near-duplicate limitation stated.
- Resize shorter side 256, center crop 224, ImageNet normalization. No stochastic
  image augmentation. Common prefix cache stored in float16; shared by every run.
- Initialize a normalized head using C=1 class-balanced logistic regression on
  original **training** features only; copy that same head to all conditions.
- Three paired seeds: 42, 123, 2026. Eight epochs each. AdamW, stage/norm LR 1e-4,
  head LR 1e-3, weight decay .01, cosine decay, batch 128, gradient clipping 1.
- Select epoch by phase-1 macro-F1. Lock architecture recommendation by mean
  validation macro-F1 over seeds before scoring any new test predictions.
- Report **all 15 runs**, original and unfavorable variants included. Report
  accuracy, balanced accuracy, macro-F1, weighted-F1, seed SD, paired differences,
  per-class and released nuisance-group results, and the SE interaction contrast.
- The earlier test scores are known. This extension is exploratory, not a new
  untouched confirmatory test or source-only domain generalization benchmark.

## Effect explanation

ReLU discards negative hidden responses with zero negative-region derivative.
SiLU, x·sigmoid(x), has a smooth transition and can retain small negative values.
That is a hypothesis for improved adaptation, not a guarantee. GELU is already
smooth; its age does not establish inferiority to SiLU.

The sigmoid gate is bounded in (0,1), with derivative g(1−g). PyTorch hard-sigmoid
is clip(x/6+1/2,0,1), slope 1/6 inside (−3,3), zero outside. It preserves the
gate's bounded role but can have more exact saturation. SiLU is unbounded and
would change the meaning of a gate if substituted directly for sigmoid.

Measure validation gate mean/spread, saturation fractions (<.05 and >.95), and
local derivative proxies, plus training gradient norms and learning curves.
Plot functions and derivatives. Use these observations to discuss plausible
mechanisms; they do not prove causal mediation or general superiority.

Stage-4 latency is measured separately with warmup and CUDA synchronization.
It excludes the common prefix and transfers, so cannot support an end-to-end
speedup claim. Conditional paired-image bootstrap intervals are descriptive:
they do not cover scene dependence, training uncertainty, or multiple comparisons.

## Sources and novelty boundary

- [Pinned official model code](https://github.com/AILab-CVC/UniRepLKNet/blob/b5677d8fb0e7b8af61eac39c1bf02727f5afc1d5/unireplknet.py).
- Model source: [IEEE TPAMI 2025](https://doi.org/10.1109/TPAMI.2025.3600702).
- Dataset source: [IEEE TPAMI 2024](https://doi.org/10.1109/TPAMI.2024.3462293).
- [Swish/SiLU research](https://arxiv.org/abs/1710.05941),
  [MobileNetV3 hard nonlinearities](https://arxiv.org/abs/1905.02244),
  [GELU research](https://arxiv.org/abs/1606.08415).

The two qualifying IEEE Transactions source papers stay unchanged. Auxiliary
activation references are established older work. This project does not invent
an activation function. Targeted searches for UniRepLKNet + OOD-CV + activation,
and UniRepLKNet + hard-sigmoid, found no direct report of this exact stage-4
study. Related work already changes large-kernel blocks and SE nonlinearities in
other models/tasks; a blanket first-ever activation replacement claim is invalid.
The contribution is this scoped architecture adaptation, controlled comparisons,
and its measured behavior on OOD-CV-v2. Outcomes must be reported as observed.

## Completed execution

All 15 runs and held-out evaluations completed on Kaggle. Runtime architecture,
cache-equivalence, and final numerical checks passed. The original remained
validation-best; hard-sigmoid recorded a small exploratory test gain. See
[`activation_results.md`](activation_results.md) and the
[saved Kaggle version](https://www.kaggle.com/code/aarooongeorge/unireplknet-lark-activation-ablation-on-ood-cv-v2?scriptVersionId=374723711).
Source is in `notebooks/unireplknet_activation_ablation.py` and `.ipynb`.
The report preserves all favorable and unfavorable outcomes.
