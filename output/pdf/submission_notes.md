# Author review and submission notes

## Prepared artifact

The accompanying manuscript is a four-page, two-column IEEEtran letter, including
its references, with the three requested authors and NIT Warangal ECE affiliation.
It includes original prose, data-derived vector figures, source citations,
matched-experiment details, an elementary gate-perturbation bound, and the
validation-selection caveat. Editable LaTeX and BibTeX sources are provided.

It is **submission-formatted for author review**, not certified as accepted,
plagiarism-free, or compliant with an unidentified journal's complete requirements.

## Checks actually completed

- Numeric tables and paired differences checked against the 15 persisted Kaggle
  run records and their local provenance checksum.
- Gate bound derived analytically and checked over 200,001 points in [-10,10].
  The bound is for shared gate inputs/weights, not a generalization guarantee.
- All four rendered pages visually inspected; mathematical notation, tables,
  markers, and references checked for legibility and overflow.
- Citation records checked against primary-source manuscripts and available
  publisher-deposited metadata. Published records are used for the two TPAMI
  papers, SE, MobileNetV3, ConvNeXt V2, and AdamW; Swish and GELU use their original
  arXiv sources.
- Local exact-phrase screen against eight accessible primary-source preprints.
  Its scope and results are in `originality_and_technical_check.md`. This is not
  an institutional similarity report and does not cover the full literature.

## Before the authors submit

1. All three authors should review and approve the text, results, affiliation,
   author order, and the description of AI assistance. No approval is implied
   by listing their names as requested.
2. Designate the corresponding author and supply actual contact details/ORCIDs
   required by the selected venue. None were fabricated in the manuscript.
3. Obtain and review an institutional iThenticate/Turnitin similarity report if
   required. Examine source attribution and matches manually; a score alone
   cannot establish originality.
4. Check the selected venue's current template, margins, page rules, scope,
   anonymization, preprint rules, data/code policy, and AI-use disclosure rules.
   This version has four pages total, not four technical pages plus a fifth
   reference page. Do not remove methodological limits merely to strengthen a claim.
5. Verify reviewer access to the artifacts. The source and transcribed metrics
   are on GitHub, but the executed Kaggle version was private when inspected.
   Decide how to share full predictions/checkpoints using the venue's authorized
   artifact or supplementary-material process; no sharing settings were changed.

## Publication-fit assessment

Acceptance cannot be guaranteed. This is an incremental, single-backbone,
single-dataset, three-seed, short partial-adaptation study. The hard-sigmoid
test macro-F1 difference is only about +0.23 percentage points, and it does not
win validation selection. These are material limits for a competitive journal,
even though the experiment is reproducible and the negative comparisons are useful.

IEEE Signal Processing Letters covers image processing but asks for significant
original contributions and may desk-reject straightforward combinations or
insufficient experimental evidence. The present work has a **substantial
novelty/evidence risk** for that venue. A stronger journal case would require
additional independently selected datasets/backbones, broader training budgets,
and fresh validation/confirmation rather than choosing the reported test winner.
The most defensible current angle is the location-sensitive ablation and
validation/test ranking mismatch, not a broadly superior architecture.

Primary guidance checked on 27 November 2026:

- [IEEE SPL author information](https://signalprocessingsociety.org/publications-resources/ieee-signal-processing-letters/information-authors-spl).
- [IEEE author and AI-generated-content policies](https://journals.ieeeauthorcenter.ieee.org/become-an-ieee-journal-author/publishing-ethics/guidelines-and-policies/submission-and-peer-review-policies/).

The manuscript, editable source, original TikZ/PGFPlots figures, evidence inputs,
and build commands are included in the project GitHub repository at the user's
request. The bounded overlap screen is reproducible with `make originality-paper`;
downloaded source texts are excluded from distribution. No journal submission,
copyright agreement, paid similarity service, or formal preprint-server submission
has been performed as part of this writing task.
