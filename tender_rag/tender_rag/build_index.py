# build_index.py
# Build the search index for every document in data/ (PDF, Word, TXT, Markdown).
# Only files that changed are rebuilt.
#
#   python build_index.py                # chunk + embed new or changed PDFs into indexes/
#   python build_index.py --force        # rebuild everything
#   python build_index.py --translate    # also add English translations of Hindi pages (Gemini)
#   python build_index.py --no-embed     # chunks only (for testing without the model)
import argparse

import query

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true")
ap.add_argument("--translate", action="store_true")
ap.add_argument("--no-ocr", action="store_true")
ap.add_argument("--no-embed", action="store_true")
args = ap.parse_args()

translate = None
if args.translate:
    import ask
    translate = ask.translate_hindi

for pdf in query.doc_files():
    folder = query.index_folder(pdf.name)
    if not args.force and query.is_current(pdf, folder, not args.no_embed):
        print(f"{pdf.name}: up to date")
        continue
    chunks, sections, emb, meta = query.build_doc(
        pdf, ocr=not args.no_ocr, translate=translate, embeddings=not args.no_embed)
    query.save_doc(folder, chunks, sections, emb, meta)
    print(f"{pdf.name}: {meta['pages']} pages, {len(sections)} sections, {len(chunks)} chunks, "
          f"OCR pages {meta['ocr_pages']}")
