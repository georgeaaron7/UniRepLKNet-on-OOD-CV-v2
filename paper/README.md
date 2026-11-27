# Four-page IEEE-style letter

Title: **Activation Placement in Large-Kernel Transfer: A Controlled Study on OOD-CV-v2**.

Authors, in requested order: **Alstin Oomen Jacob, Aaron George, Pradeep Kumar Das**.
All are listed with the Department of Electronics and Communication Engineering,
National Institute of Technology Warangal, Warangal, India, as supplied by the user.

The manuscript is venue-neutral IEEEtran, 10-point body text, two columns, four
US-letter pages **including references**. It has no invented venue, publication
date, funding, membership status, author email, or acceptance identifier. The AI
assistance disclosure is included in accordance with the current IEEE author policy.

## Build

Install [Tectonic](https://tectonic-typesetting.github.io/) and Python 3. From
the repository root (macOS users can install Tectonic with `brew install tectonic`):

```sh
make paper
```

This regenerates numeric macros, table rows, and paired plot data directly from
the provenance-checked observed metrics, validates the elementary gate bound,
and invokes Tectonic. The final PDF is `output/pdf/activation_letter.pdf`.
Tectonic retrieves the standard IEEEtran/TeX dependencies as needed.
No GPU, Kaggle session, or rerun of the model is needed to edit and compile the paper.
The equivalent command without Make is `python3 tools/build_paper.py`.

For the optional PDF and numerical checks, install the pinned Python dependencies:

```sh
python3 -m pip install -r requirements-paper.txt
make check-paper
make package-paper
```

`check-paper` checks four pages, US-letter dimensions, embedded fonts, author names,
placeholders, and text bounds. It writes `output/pdf/pdf_validation.json`.
Render and inspect all four pages after changing layout; these automated checks
cannot detect every overlap. `package-paper` creates a source ZIP with repository-relative
paths, scripts, evidence inputs, and the checked PDF. It excludes stale overlap reports.
The source ZIP can be extracted and rebuilt with `make paper` from its root.

To compile an extracted standalone source package, keep `activation_letter.tex`,
`references.bib`, `figures/`, and `generated/` together, then run:

```sh
tectonic activation_letter.tex
```

Tectonic is the verified build; other TeX installations should be checked for
page-break differences. Standard XeLaTeX/BibTeX installations can use the same
LaTeX sources and generated input files.

## What to edit

| File | Purpose |
|---|---|
| `paper/activation_letter.tex` | Title, authors, prose, equations, captions, table layout |
| `paper/figures/architecture.tex` | Original TikZ backbone, expanded LarK/SE blocks, analytic gate curves |
| `paper/figures/paired_gains.tex` | PGFPlots paired-seed results figure |
| `paper/references.bib` | Editable bibliography |
| `tools/build_paper.py` | Recomputes numeric macros, table rows, and plot inputs; compiles PDF |
| `results/activation_study/` | Recorded Kaggle metrics and provenance used by the build |

Do not hand-edit `paper/generated/`: the next build regenerates it. Editing
caption or diagram styling does not require changing measured results. The six
depthwise branches in Figure 1 retain the reference's unfused training graph;
the schematic does not claim that inference fusion was evaluated.

## Evidence and originality check

All five configurations and three seeds are retained. Hard-sigmoid's small test
gain is explicitly exploratory because the original wins on validation. The
paper does not claim an invented activation, general superiority, SOTA, or global
first use. The gate-bound argument is elementary analysis, not a new generalization
theorem. New figures are vector graphics constructed from recorded tabular data
and architecture definitions; no image from another paper is reproduced.

The local overlap check compares body text against eight retrieved primary-source
preprints at 8-, 13-, and 20-word windows. It is not an iThenticate/Turnitin report
or a comprehensive plagiarism determination. The detailed output is
`output/pdf/originality_and_technical_check.md`.

To repeat that optional screen:

```sh
make originality-paper
```

This downloads the eight public arXiv HTML preprints listed in
`paper/source_corpus.json`, then runs the screen. Source texts stay in ignored
`tmp/pdfs/source_corpus/` and are not redistributed in Git or the ZIP.
It requires Internet on the first fetch. To reuse already retrieved text, run
`python3 tools/check_paper.py --overlap`. A zero count only concerns exact word
windows in this limited corpus; ideas, paraphrases, and the wider literature
still require review.

See `output/pdf/submission_notes.md` for coauthor review, missing venue-specific
details, technical limits, and the candid publication-fit assessment. The manuscript
and its editable source are included in this repository for author review;
actual journal submission is a separate action.
