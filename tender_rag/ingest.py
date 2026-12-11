# ingest.py
# Turns one PDF into sections and chunks. Used by build_index.py and by the app for uploads.
#
#   python ingest.py data/TenderDocument.pdf          # print the sections and a few chunks
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pymupdf

CHUNK_CHARS = 500
OVERLAP = 100
MIN_TEXT = 50          # a page with fewer characters than this is treated as scanned
SMALL_SECTION = 150    # sections shorter than this are merged into the next one
OCR_DPI = 300
UTF8 = {"encoding": "utf-8", "errors": "replace"}   # Tesseract prints UTF-8; Windows would guess cp1252

HEADING = re.compile(
    r"^(\d{1,2}(\.\d{1,2}){0,2}\.?"                              # "9." or "4.1" on its own line
    r"|(section|part|annexure|appendix|schedule|chapter)\b.{0,60}"  # "Section 3 - Bid Data Sheet"
    r"|[A-H]\.\s+[A-Z][A-Za-z ,&/-]{2,50})$",                    # "C. Preparation of Bid"
    re.IGNORECASE,
)


# Old Hindi fonts (Kruti Dev and similar) store Hindi as Latin letters mixed with symbols,
# like  dk;kZy; uxj ifj"kn.  Real English almost never has these symbols inside a word.
LEGACY = re.compile(r"[A-Za-z][;\"<>{}\[\]@~^|\\\u00d8\u00c1\u00d1\u00bc\u00bd\u00b4\u00bf\u00a6]+[A-Za-z]")


def looks_legacy_hindi(text):
    return len(LEGACY.findall(text)) >= 15


def has_tesseract():
    return shutil.which("tesseract") is not None


def ocr_langs():
    try:
        out = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, **UTF8).stdout
    except OSError:
        return "eng"
    langs = [l for l in ("eng", "hin") if l in out.split()]
    return "+".join(langs) or "eng"


def ocr_page(page, langs):
    """OCR one page with tesseract, turning it upright first (scans are often sideways)."""
    with tempfile.TemporaryDirectory() as tmp:
        small = Path(tmp) / "small.png"
        page.get_pixmap(dpi=150).save(small)
        osd = subprocess.run(["tesseract", str(small), "-", "--psm", "0"],
                             capture_output=True, text=True, **UTF8).stdout
        m = re.search(r"Rotate: (\d+)", osd)
        if m and int(m.group(1)):
            page.set_rotation((page.rotation + int(m.group(1))) % 360)
        big = Path(tmp) / "page.png"
        page.get_pixmap(dpi=OCR_DPI).save(big)
        return subprocess.run(["tesseract", str(big), "-", "-l", langs, "--psm", "3"],
                              capture_output=True, text=True, **UTF8).stdout


def is_hindi(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(1 for c in letters if "ऀ" <= c <= "ॿ") / len(letters) > 0.3


def read_pages(path, ocr=True, max_ocr_pages=60, log=print):
    """Return [{"page", "lines", "ocr", "tables"}] for every page of the PDF."""
    doc = pymupdf.open(path)
    langs = ocr_langs() if ocr and has_tesseract() else None
    if ocr and not langs:
        log("tesseract is not installed: scanned pages will be skipped")
    pages, n_ocr = [], 0
    for num, page in enumerate(doc, start=1):
        text = page.get_text()
        used_ocr = False
        scanned = len(text.strip()) < MIN_TEXT
        legacy = not scanned and looks_legacy_hindi(text)
        if (scanned or legacy) and langs and n_ocr < max_ocr_pages:
            log(f"OCR page {num} ({langs})" + (" - old Hindi font, text layer is unreadable" if legacy else ""))
            text = ocr_page(page, langs)
            used_ocr = True
            n_ocr += 1
        lines = [re.sub(r"\s+", " ", l).strip() for l in text.splitlines()]
        pages.append({
            "page": num,
            "lines": [l for l in lines if l],
            "ocr": used_ocr,
            "tables": [] if used_ocr else table_rows(page),
        })
    return pages


def table_rows(page):
    """Rows of each table on the page, with column headers attached to the values."""
    out = []
    try:
        found = page.find_tables()
    except Exception:
        return out
    for tab in found.tables:
        rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in tab.extract()]
        rows = [r for r in rows if any(r)]
        if len(rows) < 2:
            continue
        ncols = max(len(r) for r in rows)
        lines = []
        if ncols <= 3:
            # label | : | value forms: the first row is not a header
            for r in rows:
                line = " ".join(c for c in r if c)
                if line:
                    lines.append(line)
        else:
            header = rows[0]
            for r in rows[1:]:
                pairs = []
                for j, cell in enumerate(r):
                    if not cell:
                        continue
                    label = header[j] if j < len(header) else ""
                    pairs.append(f"{label}: {cell}" if label else cell)
                if pairs:
                    lines.append(" | ".join(pairs))
        out.append(lines)
    return out


def furniture(pages):
    """Running headers and footers: lines that repeat at the top or bottom of several pages."""
    if len(pages) < 5:
        return set()
    seen = Counter()
    for p in pages:
        edge = p["lines"][:3] + p["lines"][-3:]
        seen.update({key(l) for l in edge if sum(c.isalpha() for c in l) >= 4})
    return {l for l, n in seen.items() if n >= 3}


def key(line):
    return re.sub(r"\d+", "#", line.lower())


def split_sections(pages):
    """Group the document's lines into sections that start at clause headings.

    Returns (sections, where) with where[(page, line_number)] = section number.
    """
    skip = furniture(pages)
    sections, where = [], {}
    cur = {"title": "", "parts": []}      # parts: [(page, text)]

    def size(sec):
        return sum(len(t) for _, t in sec["parts"])

    for p in pages:
        lines = p["lines"]
        for i, line in enumerate(lines):
            if key(line) in skip:
                where[(p["page"], i)] = len(sections)
                continue
            if HEADING.match(line) and size(cur) >= SMALL_SECTION:
                sections.append(cur)
                title = line
                nxt = lines[i + 1] if i + 1 < len(lines) else ""
                if re.fullmatch(r"[\d.]+", line) and 0 < len(nxt) < 80:
                    title = f"{line} {nxt}"
                cur = {"title": title, "parts": []}
            cur["parts"].append((p["page"], line))
            where[(p["page"], i)] = len(sections)
    if cur["parts"]:
        sections.append(cur)
    return sections, where


def chunk_text(text, size=CHUNK_CHARS, overlap=OVERLAP):
    """Split text into pieces of about `size` characters. Returns [(start, piece)]."""
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start, end)
            if cut > start + size // 2:
                end = cut
        piece = text[start:end].strip()
        if piece:
            out.append((start, piece))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


def build(path, ocr=True, translate=None, log=print):
    """Chunks and sections for one PDF.

    translate: optional function(text) -> English text, used for Hindi pages.
    """
    source = Path(path).name
    stem = Path(path).stem
    pages = read_pages(path, ocr=ocr, log=log)

    if translate:
        for p in pages:
            text = " ".join(p["lines"])
            if is_hindi(text):
                log(f"translating page {p['page']}")
                try:
                    english = translate(text)
                except Exception as e:
                    log(f"translation failed on page {p['page']}: {str(e)[:80]}")
                    continue
                p["lines"] = p["lines"] + ["[ENGLISH TRANSLATION]"] + english.splitlines()

    groups, where = split_sections(pages)
    sections = []
    for sec in groups:
        text, starts, pages_at = "", [], []
        for page, line in sec["parts"]:
            starts.append(len(text))
            pages_at.append(page)
            text += line + " "
        page_at = [[st, pg] for j, (st, pg) in enumerate(zip(starts, pages_at))
                   if j == 0 or pg != pages_at[j - 1]]
        sections.append({"title": sec["title"], "pages": sorted(set(pages_at)),
                         "page_at": page_at, "text": text.strip()})

    # Search chunks are cut from each page's running text (this scored best in the eval);
    # each one remembers the clause it starts in, so the whole clause can be sent to Gemini.
    chunks = []
    for p in pages:
        text, line_at = "", []
        for i, line in enumerate(p["lines"]):
            line_at.append(len(text))
            text += line + " "
        text = text.strip()
        for i, (pos, piece) in enumerate(chunk_text(text)):
            line = max(j for j, st in enumerate(line_at) if st <= pos)
            chunks.append({
                "id": f"{stem}_p{p['page']}_c{i}",
                "source": source,
                "page": p["page"],
                "section": where.get((p["page"], line), 0),
                "text": piece,
            })
        section = where.get((p["page"], 0), 0)
        for t_num, rows in enumerate(p["tables"]):
            buf, parts = "", []
            for row in rows:
                if buf and len(buf) + len(row) > CHUNK_CHARS:
                    parts.append(buf)
                    buf = ""
                buf = f"{buf} || {row}" if buf else row
            if buf:
                parts.append(buf)
            for i, piece in enumerate(parts):
                chunks.append({
                    "id": f"{stem}_p{p['page']}_t{t_num}_{i}",
                    "source": source,
                    "page": p["page"],
                    "section": section,
                    "text": "[TABLE] " + piece,
                })

    info = {
        "pages": len(pages),
        "ocr_pages": [p["page"] for p in pages if p["ocr"]],
        "empty_pages": [p["page"] for p in pages if not p["lines"]],
    }
    return chunks, sections, info


if __name__ == "__main__":
    pdf = sys.argv[1] if len(sys.argv) > 1 else "data/TenderDocument.pdf"
    chunks, sections, info = build(pdf)
    print(f"{pdf}: {info['pages']} pages, {len(sections)} sections, {len(chunks)} chunks, "
          f"OCR pages {info['ocr_pages']}")
    for s in sections[:40]:
        print(f"  p{s['pages'][0]:>3}  {len(s['text']):>5} chars  {s['title'][:70]}")
