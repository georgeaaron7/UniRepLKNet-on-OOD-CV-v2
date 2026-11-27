# UniRepLKNet-P LarK activation study on OOD-CV-v2

Completed on Kaggle on **27 November 2026** in response to the faculty request
for an explicit model architecture modification and original-versus-modified
comparison. The existing model and dataset still come from separate qualifying
IEEE Transactions papers:

- **Model:** Zhang, Ding & Yue, *Scaling Up Your Kernels: Large Kernel Design in
  ConvNets Toward Universal Representations*, IEEE TPAMI, **2025**.
  [DOI](https://doi.org/10.1109/TPAMI.2025.3600702).
- **Dataset:** Zhao et al., *OOD-CV-v2: An Extended Benchmark for Robustness to
  Out-of-Distribution Shifts of Individual Nuisances in Natural Images*, IEEE
  TPAMI, **2024**. [DOI](https://doi.org/10.1109/TPAMI.2024.3462293).

[Open the completed Kaggle activation study, Version 1](https://www.kaggle.com/code/aarooongeorge/unireplknet-lark-activation-ablation-on-ood-cv-v2?scriptVersionId=374723711).
The notebook is private in the signed-in account. The GPU session was stopped
once its successful version and output files were verified.

## What changed

Modify and fine-tune only **the final stage's two LarK blocks**, final norm,
and classifier; keep earlier stages and downsampling fixed. Compare the original
with SE ReLU→SiLU, SE sigmoid→hard-sigmoid, both SE changes, and FFN GELU→SiLU.
No new activation is invented. Every condition has the same 4,770,058 trainable
parameters, pretrained tensors, head initialization, data, optimizer budget,
and paired minibatch order. Three seeds × eight epochs × five conditions =
**15 runs / 120 epochs** on one Kaggle T4.

The sigmoid is a functional call in official code, so the SE forward is explicitly
modified. GRN, residuals, kernels, channels, and stem activations are unchanged.
[Architecture diagrams](docs/activation_architecture.md) and
[faculty explanation](docs/faculty_activation_brief.md) show the exact changes.

## Measured results

Mean ± sample SD across the three paired seeds; percentages:

| Condition | Test accuracy | Test macro-F1 |
|---|---:|---:|
| Equally fine-tuned original | 77.37 ± 0.33 | 77.85 ± 0.28 |
| SE ReLU→SiLU | 77.72 ± 0.09 | 77.99 ± 0.28 |
| SE sigmoid→hard-sigmoid | **77.89 ± 0.08** | **78.08 ± 0.24** |
| Both SE changes | 77.69 ± 0.16 | 77.86 ± 0.11 |
| FFN GELU→SiLU | 73.55 ± 2.35 | 74.80 ± 1.65 |

Hard-sigmoid recorded an **exploratory +0.23 pp macro-F1 / +0.52 pp accuracy**
difference from the equally trained original. Its paired macro-F1 gains were
positive in all three seeds. However, **the original won on validation** and
remains the locked validation-selected recommendation. The test observation is
not a validation-selected win, a general improvement, or a SOTA claim. The FFN
replacement's negative result is retained. Full [results and interpretation](docs/activation_results.md)
explain this distinction and the measured gate diagnostics.

Train / validation / test counts after the same exact-RGB audit: 8,588 / 4,059 /
17,135. Epoch and architecture selection use phase-1 validation only. Phase-2
is scored afterward. Earlier test results were known, so this is exploratory;
shifted validation labels mean it is not source-only domain generalization.

## Evidence and outputs

- [Observed 15-run metrics](results/activation_study/observed_test_metrics.csv),
  [aggregate summary](results/activation_study/summary.csv), and
  [provenance](results/activation_study/provenance.json) are in this repository.
  These displayed Kaggle records were transcribed and their aggregates verified;
  they are not a download of the full output archive.
- The saved Kaggle Output tab contains **63 files**, including
  **activation_study.zip (107.72 MB)**: generated report, five figures, every
  epoch/seed metric, test probabilities, per-class/group scores, gate diagnostics,
  selection lock, source/environment pins, and five seed-42 stage-4 checkpoints.
  Full binary artifacts remain on Kaggle. Raw images, prefix caches, and original
  pretrained weights are excluded from the bundle.
- Runtime checks passed for original equivalence, identical initial tensors,
  equal parameter counts, finite backward gradients, bounded gates, cached prefix
  equivalence, and all final score/run-count assertions.

## Reproduce on Kaggle

1. Import [the activation notebook](notebooks/unireplknet_activation_ablation.ipynb).
2. Enable Internet, select a GPU, wait for editor/settings to apply, then Run All.
3. Save a version with output files. Download `activation_study.zip` from Output.

[Readable source](notebooks/unireplknet_activation_ablation.py).
Rebuild with `python3 tools/build_notebook.py unireplknet_activation_ablation.py`.
The local notebook has reproducible source; executed outputs are in the saved
Kaggle version. All model computation ran on Kaggle.

See [fixed protocol](docs/activation_study_protocol.md),
[faculty brief](docs/faculty_activation_brief.md),
[source verification and novelty limits](docs/ieee_source_verification.md),
[BibTeX](docs/ieee_sources.bib), and [run status](docs/run_status.md).
The contribution is a scoped architecture adaptation and controlled ablation;
targeted searches do not prove global novelty.

## Four-page manuscript and editable diagrams

- [Read the PDF](output/pdf/activation_letter.pdf).
- [LaTeX source and build guide](paper/README.md), including original TikZ
  diagrams of the stage layout, expanded LarK block, SE activation sites,
  analytic gate responses, and paired-seed results.
- [Complete source ZIP](output/pdf/activation_letter_source.zip), with sources,
  build scripts, numeric inputs, and the checked PDF.

With Python 3 and Tectonic installed, run `make paper` from this repository's
root. Numeric tables and plots regenerate from the recorded Kaggle metrics;
paper edits need no GPU. The manuscript has four pages including references,
standard IEEEtran body text, and the three requested authors. It is provided
for author review; see [submission notes](output/pdf/submission_notes.md) and
the [bounded originality check](output/pdf/originality_and_technical_check.md).

## Earlier experiments

The [original frozen-transfer study](https://www.kaggle.com/code/aarooongeorge/unireplknet-on-ood-cv-v2-tpami-transfer-study?scriptVersionId=367303127)
used frozen UniRepLKNet-P vs ResNet-18 and measured 77.69% vs 69.74% macro-F1.
Those numbers use a different training protocol and are not the activation
study's causal control. Its [results](docs/results_summary.md),
[proposal](docs/tpami_project_proposal.md), and notebook are retained separately.

SigLIP 2 + RealWaste is superseded preliminary work and does **not** meet the
IEEE Transactions source requirement. Its files and scores must not be attributed
to either current UniRepLKNet study.
