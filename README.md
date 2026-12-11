# BidSense

Ask questions about construction tender documents and get answers with page citations. Built on real e-procurement tender PDFs (including scanned Hindi pages), using free tools only: local embeddings, a local reranker and the Gemini free tier.

The focus of this project is **evaluation**: I wrote a question set first, then measured how each change to retrieval and prompting moved the answers, instead of judging by a few demo questions.

[Live Demo](https://tenderrag-kfh9jgdadjg9jgyasb6dtz.streamlit.app/)

## Example

```
Q: How long must the bid remain valid after the bid submission closing date?
A: 180 days (Bid Data Sheet, TenderDocument.pdf p.16)
```

## How it works

1. **Ingest** (`ingest.py`): text per page with PyMuPDF. Pages with almost no text are OCR'd with Tesseract (English + Hindi), after turning sideways scans upright. Running headers and footers are removed and the document is split into clauses at headings like `9.`, `C. Preparation of Bid` or `Annexure K`.
2. **Index** (`build_index.py`): ~500-character search chunks cut from each page's text, plus table chunks where every value keeps its column header. Each chunk remembers its clause. Embeddings with `BAAI/bge-small-en-v1.5`, stored per PDF in `indexes/<name>/` (JSON + `.npy`). Only PDFs that changed are rebuilt.
3. **Retrieve** (`query.py`): hybrid search (BM25 + embeddings, reciprocal rank fusion) over all PDFs or the ones you pick, top 15, then a cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) orders them.
4. **Rewrite only when unsure** (`ask.py`): if the best reranker score is low, Gemini rewrites the question into tender wording and the extra results are merged. Confident questions skip this call.
5. **Refuse early:** if nothing scores above the refusal threshold, the answer is "I can't find this in the document." without calling Gemini.
6. **Context:** the best 10 chunks are sent; the top 3 are widened to their whole clause (when the clause is short) or to the chunks before and after, across page breaks. `[p.N]` marks inside an excerpt show where pages change.
7. **Answer:** Gemini answers only from the excerpts and cites file and page.
8. **Check:** every cited page must be one that was sent, and every number in the answer must appear in the excerpts; otherwise the app shows a warning.
9. **Cache:** repeated questions are answered from `cache/answers.json` without a Gemini call.

### Key facts card

`facts.py` pulls EMD, bid validity, completion period, Defect Liability Period, key dates and more from one tender with a single Gemini call, with a page for each value. The app shows it when one document is selected.

### Your own PDFs

In the app, upload up to 3 tender PDFs (20 MB, 150 pages each). They are indexed in your session only (OCR included) and can be searched alone or together with the built-in tenders. Tick "Translate Hindi scanned pages" to add an English translation of Hindi pages (one Gemini call per page), which makes them searchable with English questions.

To add a PDF permanently, put it in `tender_rag/data/` and run `python build_index.py`.

## Evaluation

`eval.json` has 35 questions in two splits:

- **dev (16):** the original questions on `TenderDocument.pdf`. All settings were tuned on these.
- **test (19):** held out, never used for tuning: 12 more on `TenderDocument.pdf` (2 unanswerable), 4 on the tender notice, 3 on the scanned Hindi technical sanction (`esima12.pdf`).

Answers are auto-scored against gold numbers/keywords (`eval_answers.py`); anything the scorer cannot decide is marked CHECK. The script also logs Gemini calls, seconds and warnings per question.

Results of the first version (dev set):

| Configuration | OK | CHECK | WRONG |
|---|---|---|---|
| Hybrid search, top-5 | 8 | 3 | 5 |
| top-10 | 10 | 5 | 1 |
| top-10 + neighbouring chunks | 12 | 3 | 1 |
| top-10 + neighbours + query rewriting | **13** | 3 | **0** |

That version made 2 Gemini calls for every question (rewrite + answer).

What each change fixed:
- **Table-aware chunking:** numbers in tables keep their column labels instead of floating free of them
- **More chunks and neighbours:** answers that sit across a chunk boundary
- **Query rewriting:** questions phrased differently from the tender's wording

Current version: _to be filled in after running the commands below._

| Split | OK | CHECK | WRONG | Gemini calls / question | Avg seconds |
|---|---|---|---|---|---|
| dev | | | | | |
| test | | | | | |

### Evaluation tools

```bash
python eval_retrieval.py --rerank            # retrieval only, no Gemini: page and evidence hit rates
python eval_context.py                       # is the answer inside the excerpts Gemini would get?
python eval_answers.py --split dev           # full answers, scored
python eval_answers.py --split test
```

`eval_retrieval.py --modes hybrid --rerank` also prints the top reranker scores of answerable vs unanswerable questions, which is how to set `RAG_REFUSE_BELOW` and `RAG_REWRITE_BELOW`. The defaults (0.02 and 0.30) are starting points, not yet calibrated.

## Limitations (read before trusting the numbers)

- **Small question set.** 35 questions is still small; the dev score is optimistic because settings were picked on it.
- **Hindi.** The embedding model and reranker are English-only, so English questions cannot find Hindi text. Build the index with `python build_index.py --translate --force` (one Gemini call per Hindi page) so each Hindi page also carries an English translation; without it, Hindi pages rank poorly and the early refusal check is skipped for them. Translations are machine-made: check amounts against the cited page. OCR on handwritten estimate pages is mostly noise.
- **Legacy Hindi fonts.** `Tendernotice_1.pdf` is typed in a Kruti Dev-style font, so its text layer extracts as Latin gibberish. The indexer detects such pages and reads them with OCR instead. It also states that rates are valid for 120 days from opening, while `TenderDocument.pdf` says 180 days.
- **Cross-references.** Tenders often say "as specified in the Bid Data Sheet", so the answer lives on a different page from the clause that asks the question.
- **Conflicting values.** The tender states two different EMD amounts on different pages (p.4 and p.16); the system should show both with citations, not pick one.
- **Auto-scoring** is keyword-based, so CHECK rows were read by hand.

## Run it

```bash
cd tender_rag
pip install -r requirements.txt     # also install Tesseract for OCR (packages.txt on Linux)
python build_index.py               # index every PDF in data/ (first run downloads the models)
python build_index.py --translate --force   # same, plus English translations of Hindi pages (needs GEMINI_API_KEY)
export GEMINI_API_KEY=...           # PowerShell: $env:GEMINI_API_KEY="..."
python facts.py                     # optional: key facts for each tender
python ask.py                       # ask questions in the terminal
streamlit run app.py                # the web app
```

Commit the `indexes/` folder after building so the deployed app starts fast; otherwise it builds the index on its first start.

Settings (environment variables, defaults in `ask.py`): `RAG_TOP_K=15`, `RAG_KEEP=10`, `RAG_EXPAND=3`, `RAG_SECTION_MAX=1800`, `RAG_REWRITE_BELOW=0.30`, `RAG_REFUSE_BELOW=0.02`, `RAG_MULTIQ=1`, `RAG_MODE=hybrid`, `RAG_RERANKER=cross-encoder/ms-marco-MiniLM-L-6-v2` (`none` turns it off).

## Stack

Python · PyMuPDF · Tesseract OCR · sentence-transformers (bge-small embeddings, MiniLM cross-encoder) · BM25 · Gemini API (free tier) · Streamlit

## What I'd do next

- Resolve "see Bid Data Sheet" cross-references explicitly
- A multilingual embedding model for Hindi tenders
