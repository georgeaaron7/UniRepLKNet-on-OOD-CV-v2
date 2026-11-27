"""Package a checked PDF with the complete, compilable manuscript source tree."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    pdf = OUT / "activation_letter.pdf"
    digest = sha(pdf)
    validation = json.loads((OUT / "pdf_validation.json").read_text())
    if validation["pdf_sha256"] != digest:
        raise SystemExit("Run make check-paper against the current PDF before packaging.")
    paths = [p for p in (ROOT / "paper").rglob("*") if p.is_file() and p.suffix in {".tex", ".bib", ".md", ".json", ".dat"}]
    paths += [ROOT / name for name in ["README.md", "Makefile", "requirements-paper.txt",
              "tools/build_paper.py", "tools/check_paper.py", "tools/fetch_paper_sources.py", "tools/package_paper.py",
              "results/activation_study/observed_test_metrics.csv", "results/activation_study/summary.csv",
              "results/activation_study/provenance.json"]]
    paths += [pdf, OUT / "pdf_validation.json", OUT / "submission_notes.md"]
    overlap = OUT / "originality_check.json"
    current_overlap = overlap.exists() and json.loads(overlap.read_text())["manuscript_sha256"] == digest
    if current_overlap:
        paths += [overlap, OUT / "originality_and_technical_check.md"]
    else:
        print("Omitting stale/missing optional overlap report; regenerate with make originality-paper if desired.")
    archive = OUT / "activation_letter_source.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(set(paths)):
            bundle.write(path, path.relative_to(ROOT))
    manifest = {
        "pdf": pdf.name, "pdf_sha256": digest, "source_archive": archive.name,
        "source_archive_sha256": sha(archive), "page_count": validation["pages"],
        "source_files": len(set(paths)), "current_bounded_overlap_report_included": current_overlap,
        "format": "IEEEtran journal, 10 pt, two columns, US letter, references included",
        "author_order": ["Alstin Oomen Jacob", "Aaron George", "Pradeep Kumar Das"],
        "affiliation": "Department of Electronics and Communication Engineering, National Institute of Technology Warangal, Warangal, India",
        "publication_status": "Repository manuscript for author review; no journal submission performed",
    }
    (OUT / "delivery_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Packaged {len(set(paths))} files, including editable TikZ diagrams and checked PDF: {archive.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
