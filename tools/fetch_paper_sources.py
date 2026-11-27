"""Retrieve public source text for an optional, bounded exact-phrase screen."""
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "tmp/pdfs/source_corpus"

class SourceText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hidden = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data):
        if not self.hidden and data.strip():
            self.parts.append(data.strip())

def fetch(item):
    request = urllib.request.Request(item["url"], headers={"User-Agent": "Research-source-check/1.0"})
    with urllib.request.urlopen(request, timeout=45) as response:
        parser = SourceText()
        parser.feed(response.read().decode("utf-8"))
    text = "\n".join(parser.parts)
    if len(text) < 5000:
        raise ValueError(f"Unexpectedly short source: {item['source']}")
    (CORPUS / (item["source"] + ".txt")).write_text(text)
    return {**item, "characters": len(text), "status": "retrieved"}

def main():
    CORPUS.mkdir(parents=True, exist_ok=True)
    sources = json.loads((ROOT / "paper/source_corpus.json").read_text())
    with ThreadPoolExecutor(max_workers=4) as pool:
        inventory = list(pool.map(fetch, sources))
    (CORPUS / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(f"Retrieved {len(inventory)} public preprints into ignored tmp/; not redistributed.")

if __name__ == "__main__":
    main()
