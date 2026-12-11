"""Find the sentences behind claims we still had to confirm, in the downloaded PDFs (01_literature/pdfs/).

Prints each match with its page number and some context, so the note in PAPERS_READ.md can cite the page.
Run: python scripts/check_claims.py [file-prefix ...]
"""

import re
import sys
from pathlib import Path

from pypdf import PdfReader

PDFS = Path(__file__).resolve().parents[1] / "01_literature" / "pdfs"
CHECKS = {
    "01_allen-zhu": [r"1000[- ]?exposure", r"\b2 bits\b", r"100[- ]?exposure", r"int8"],
    "02_morris": [r"3\.6", r"bits per parameter"],
    "06_bahri": [r"super-?class", r"0\.\d\d.{0,40}(exponent|alpha)"],
    "09_aghajanyan": [r"\b200\b.{0,80}90", r"MRPC.{0,120}90"],
    "10_hsieh": [r"80%", r"540B", r"ANLI.{0,200}(770M|PaLM)"],
    "11_schick": [r"223M", r"\b32\b.{0,40}(examples|labeled)", r"ALBERT"],
    "16_ghita": [r"0\.85", r"0\.77", r"MMLU.{0,80}(26|83\.6)", r"16\s?%"],
    "17_busbridge": [r"capacity gap"],
    "18_michaud": [r"narrow", r"prun"],
    "20_cao": [r"91\.7", r"88\.6", r"IMDB"],
    "14_muralidharan": [r"40\s?[x×]", r"16\s?%"],
    "21_xiao": [r"3\.3 months|three months|doubl"],
}


def snippets(path, patterns, width=170, max_hits=4):
    reader = PdfReader(str(path))
    out = []
    for pat in patterns:
        hits = 0
        for pno, page in enumerate(reader.pages, start=1):
            text = re.sub(r"\s+", " ", page.extract_text() or "")
            for m in re.finditer(pat, text, flags=re.I):
                a, b = max(0, m.start() - width), min(len(text), m.end() + width)
                out.append(f"  [{pat}] p.{pno}: ...{text[a:b]}...")
                hits += 1
                if hits >= max_hits:
                    break
            if hits >= max_hits:
                break
        if hits == 0:
            out.append(f"  [{pat}] no match")
    return out


def main(prefixes):
    for prefix, pats in CHECKS.items():
        if prefixes and not any(prefix.startswith(p) for p in prefixes):
            continue
        files = sorted(PDFS.glob(prefix + "*.pdf"))
        if not files:
            print(f"{prefix}: PDF missing")
            continue
        print(f"\n## {files[0].name}")
        print("\n".join(snippets(files[0], pats)))


if __name__ == "__main__":
    main(sys.argv[1:])
