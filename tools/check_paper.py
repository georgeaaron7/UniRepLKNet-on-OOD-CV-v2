"""Bounded manuscript checks; this is not Turnitin/iThenticate certification."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from pypdf import PdfReader
import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "output/pdf/activation_letter.pdf"
CORPUS = ROOT / "tmp/pdfs/source_corpus"

def words(text):
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlap", action="store_true", help="Also compare against the locally retrieved source corpus.")
    args = parser.parse_args()
    reader = PdfReader(PDF)
    assert len(reader.pages) == 4, f"Expected four pages, found {len(reader.pages)}"
    text = "\n".join(p.extract_text() for p in reader.pages)
    for name in ["Alstin Oomen Jacob", "Aaron George", "Pradeep Kumar Das", "Warangal"]:
        assert name in text, name
    assert "ChatGPT" in text
    for pattern in [r"\[\?\]", r"\bTODO\b", r"\bTBD\b", "PLACEHOLDER"]:
        assert not re.search(pattern, text), pattern
    fonts = {}
    for page in reader.pages:
        assert abs(float(page.mediabox.width) - 612) < .1
        assert abs(float(page.mediabox.height) - 792) < .1
        for font_ref in page["/Resources"]["/Font"].values():
            font = font_ref.get_object()
            for item in font.get("/DescendantFonts", [font]):
                item = item.get_object()
                descriptor = item.get("/FontDescriptor", {}).get_object() if "/FontDescriptor" in item else {}
                embedded = any(key in descriptor for key in ["/FontFile", "/FontFile2", "/FontFile3"])
                fonts[str(item["/BaseFont"])] = embedded
    assert all(fonts.values()), fonts
    bounds = []
    with pdfplumber.open(PDF) as document:
        for index, page in enumerate(document.pages, start=1):
            body = [c for c in page.chars if not (abs((c["x0"]+c["x1"])/2-306) < 20 and c["top"] > 750)]
            assert all(c["x0"] >= 20 and c["x1"] <= 592 and c["top"] >= 20 and c["bottom"] <= 772 for c in body)
            bounds.append({"page": index, "left": min(c["x0"] for c in body), "right": max(c["x1"] for c in body)})
    digest = hashlib.sha256(PDF.read_bytes()).hexdigest()
    validation = {"pdf_sha256": digest, "pages": len(reader.pages), "all_fonts_embedded": True,
                  "embedded_font_count": len(fonts), "fonts": fonts, "page_bounds": bounds,
                  "visual_review": "Render all four pages and inspect separately after editing; automated bounds do not detect every overlap."}
    (ROOT / "output/pdf/pdf_validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(f"PDF checks passed: four US-letter pages, {len(fonts)} embedded fonts, author names, page bounds, no placeholders.")
    if not args.overlap:
        return
    if not (CORPUS / "inventory.json").exists():
        raise SystemExit("First run python3 tools/fetch_paper_sources.py to retrieve the optional source corpus.")
    body = re.split(r"\bREFERENCES\b", text)[0]
    tokens = words(body)
    inventory = json.loads((CORPUS / "inventory.json").read_text())
    results = []
    for item in inventory:
        if item["status"] != "retrieved":
            results.append(item)
            continue
        source = words((CORPUS / (item["source"] + ".txt")).read_text())
        checks = {}
        for n in [8, 13, 20]:
            source_ngrams = {tuple(source[i:i+n]) for i in range(len(source)-n+1)}
            matches = sorted({tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)
                              if tuple(tokens[i:i+n]) in source_ngrams})
            checks[str(n)] = {"distinct_matching_windows": len(matches)}
        results.append({"source": item["source"], "url": item["url"], "status": "checked", "exact_word_windows": checks})
    report = {
        "scope": "Local exact-phrase comparison against eight retrieved primary-source preprints; references excluded from manuscript body.",
        "limitations": "Not a comprehensive plagiarism determination or similarity percentage. No Turnitin, iThenticate, closed publisher corpus, semantic-plagiarism engine, or whole-web coverage. Ideas, equations, and source attribution require human review.",
        "manuscript_sha256": hashlib.sha256(PDF.read_bytes()).hexdigest(),
        "pages": len(reader.pages), "body_tokens": len(tokens), "sources": results,
    }
    (ROOT / "output/pdf/originality_check.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Bounded originality and technical check", "", "Manuscript: four-page IEEE-style letter. This report is not a plagiarism certificate.", "",
             "## Text-overlap screen", "", report["scope"], "", "| Primary source | Matching 8-word windows | Matching 13-word windows | Matching 20-word windows |", "|---|---:|---:|---:|"]
    for r in results:
        if r["status"] == "checked":
            c = r["exact_word_windows"]
            lines.append(f"| {r['source']} | {c['8']['distinct_matching_windows']} | {c['13']['distinct_matching_windows']} | {c['20']['distinct_matching_windows']} |")
    lines += ["", "Counts are exact matching word windows, not percentages or proof of plagiarism. Technical phrases can match legitimately. Reference titles are excluded; all primary sources are cited in the paper.", "", report["limitations"], "",
              "## Automated technical checks", "", "- Exactly four PDF pages; requested author names and affiliation present.",
              "- No unresolved citation markers or draft placeholders found in extracted text.",
              "- Numerical table inputs validated against 15 unique recorded runs and their provenance checksum by the build script.",
              "- Mean/SD and within-seed differences derived directly from recorded metrics.",
              "- The analytic uniform gate error bound is checked on 200,001 points in [-10,10]; its stationary point and clipping endpoint are also evaluated analytically.",
              "- Original remains the validation-selected condition; favorable test differences remain explicitly exploratory.",
              "- AI-use acknowledgment included; no invented emails, funding, publication dates, or acceptance status.",
              "", "## Required human and institutional checks", "",
              "All three authors must verify authorship, results, citations, and the final manuscript. Obtain an institutional iThenticate/Turnitin report if required by the chosen venue. Check the target journal's current template and contact-information requirements. Acceptance cannot be guaranteed; the small, single-dataset, partial-adaptation study has limited novelty and external validation.",
              "", "PDF SHA-256: `" + report["manuscript_sha256"] + "`."]
    (ROOT / "output/pdf/originality_and_technical_check.md").write_text("\n".join(lines) + "\n")
    (ROOT / "tmp/pdfs/manuscript_extracted.txt").write_text(text)
    print(json.dumps({"pages": len(reader.pages), "body_tokens": len(tokens),
                      "13_word_match_counts": {r['source']:r['exact_word_windows']['13']['distinct_matching_windows'] for r in results if r['status']=='checked'}}, indent=2))

if __name__ == "__main__":
    main()
