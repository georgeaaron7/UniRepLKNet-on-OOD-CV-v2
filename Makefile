PYTHON ?= python3
.PHONY: paper check-paper originality-paper package-paper

paper:
	$(PYTHON) tools/build_paper.py

check-paper:
	$(PYTHON) tools/check_paper.py

# Optional bounded source-text comparison; downloads public preprints to ignored tmp/.
originality-paper:
	$(PYTHON) tools/fetch_paper_sources.py
	$(PYTHON) tools/check_paper.py --overlap

package-paper:
	$(PYTHON) tools/package_paper.py
