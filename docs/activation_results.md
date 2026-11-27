# LarK activation ablation: measured results

Completed on Kaggle on 27 November 2026. Five predeclared conditions × three paired
seeds × eight epochs = **15 runs / 120 epochs**. All architecture, finite-gradient,
cache-equivalence, score-range, and run-count checks passed. Each condition has
**4,770,058 trainable parameters**. Only the final stage's two LarK blocks, final
normalization, and classifier were trained. Earlier stages remained fixed.

## Original versus modified architecture

Mean ± sample SD across seeds 42, 123, and 2026; all values below are percentages.
The original is an equally fine-tuned control, not the earlier frozen probe.

| Condition | Test accuracy | Test macro-F1 | Paired macro-F1 gain (pp) |
|---|---:|---:|---:|
| Original: SE ReLU + sigmoid, FFN GELU | 77.3660 ± 0.3331 | 77.8513 ± 0.2777 | 0 |
| SE ReLU→SiLU | 77.7162 ± 0.0945 | 77.9876 ± 0.2769 | +0.1363 |
| **SE sigmoid→hard-sigmoid** | **77.8874 ± 0.0842** | **78.0782 ± 0.2435** | **+0.2269** |
| Both SE changes | 77.6870 ± 0.1637 | 77.8573 ± 0.1142 | +0.0060 |
| FFN GELU→SiLU | 73.5532 ± 2.3471 | 74.8046 ± 1.6492 | −3.0467 |

Hard-sigmoid recorded the largest mean test score among the predeclared variants.
Its paired macro-F1 gains were positive at all three seeds: approximately
+0.2568, +0.1866, and +0.2373 percentage points. The paired gain's sample SD was
0.0363 pp. Mean accuracy gain was +0.5214 pp.

**Selection caveat:** the original had the highest mean validation macro-F1
(82.8862%). Hard-sigmoid's mean validation macro-F1 was 82.6082%. The notebook
therefore locked **original** as its validation-selected recommendation before
test evaluation. The hard-sigmoid gain is an exploratory observation from a
predeclared comparison; it must not be presented as a validation-selected win,
independent confirmation, or evidence that hard-sigmoid is generally superior.
All unfavorable conditions are retained.

The conditional paired-image bootstrap accuracy interval for hard-sigmoid was
approximately +0.3793 to +0.6789 pp. It assumes independent images and conditions
on the three fitted seed pairs. Scene/crop dependence, training-population
uncertainty, small seed count, and multiple comparisons prevent treating this
as a general statistical-significance claim.

## What the measured diagnostics support

Validation diagnostics averaged over two LarK blocks and three seeds:

| Diagnostic | Original sigmoid | Hard-sigmoid |
|---|---:|---:|
| Mean channel gate | 0.5116 | 0.5045 |
| Within-block gate SD, averaged | 0.2240 | 0.1917 |
| Gates below 0.05 | 1.86% | 2.50% |
| Gates above 0.95 | 0.58% | 0.94% |
| Mean absolute local gate derivative | 0.1970 | 0.1628 |

The small test gain occurred with **lower local gate derivatives and slightly
more extreme gates**, not with a blanket reduction in saturation or larger
gradients. A defensible explanation is that bounded piecewise-linear gating
changes channel weighting: most moderate logits are mapped differently, while
tail logits can be exactly suppressed or passed. The lower average gate spread
is compatible with a change in channel-weighting behavior. These observations
do not establish which internal change caused the accuracy difference.

SE-SiLU increased the mean absolute hidden-activation derivative from 0.1951 to
0.2707, with a small +0.1363 pp macro-F1 gain. But the combined SE change had a
similar hidden derivative (0.2733) and essentially zero mean gain. Thus larger
local derivatives alone do not explain generalization. The negative SE
interaction contrast also shows that combining two individually favorable
test changes did not produce additive benefits.

FFN GELU→SiLU lost about 3.05 macro-F1 points under this matched short adaptation
recipe. GELU is already smooth; replacing it can disrupt pretrained feature/GRN
statistics. That is a plausible interpretation, not a proven cause or a claim
that SiLU would always lose with longer or full-model training.

## Compute and artifacts

Kaggle Tesla T4; one GPU used. Each eight-epoch run took approximately 52 seconds
after shared cache/head preparation, with about 3.32 GiB peak allocated memory
including the common GPU cache. Stage-4-only latency was about 0.198–0.199 ms per
image at batch 128 for every condition. No meaningful end-to-end speedup was
demonstrated. The report's elapsed session time includes preparation and a
pre-training dtype-check correction; it is not pure training time.

The notebook generates all 15 run metrics, 120 epoch logs, paired comparisons,
test probabilities, per-class/group scores, gate diagnostics, selection lock,
five figures, pinned source/environment metadata, and seed-42 checkpoints for
the selected original and four exploratory candidate architectures. Raw images,
the common prefix cache, and original pretrained weights are excluded.

See [Kaggle notebook](https://www.kaggle.com/code/aarooongeorge/unireplknet-lark-activation-ablation-on-ood-cv-v2?scriptVersionId=374723711),
[protocol](activation_study_protocol.md),
[architecture diagrams](activation_architecture.md), and
[faculty explanation](faculty_activation_brief.md). Full source paper eligibility
is unchanged: IEEE TPAMI 2025 model and IEEE TPAMI 2024 dataset.

## Faculty-facing claim

"We introduced parameter-neutral activation modifications in UniRepLKNet-P's
final-stage LarK blocks and compared five configurations under matched partial
fine-tuning on OOD-CV-v2. Across three paired seeds, hard-sigmoid SE gating
recorded an exploratory +0.23 pp test macro-F1 and +0.52 pp accuracy difference
relative to the equally trained original. The original remained validation-best.
Single-change and combined ablations, negative FFN results, and measured gate
diagnostics define the scope and limits of this observation."

This is a scoped architecture adaptation study, not an invented activation,
universal improvement, SOTA result, or guaranteed globally first combination.
