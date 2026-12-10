# facts.py
# Key facts ("bid sheet") for one tender, extracted once with a single Gemini call.
#
#   python facts.py                      # every document in data/
#   python facts.py TenderDocument.pdf   # one document
import json
import sys

import ask
import query

FIELDS = [
    ("Name of work", "name of work project title"),
    ("Issuing authority", "office inviting tender issuing authority"),
    ("NIT number and date", "NIT number date notice inviting tender"),
    ("Probable amount of contract", "probable amount of contract estimated cost"),
    ("Earnest Money Deposit (EMD)", "earnest money deposit EMD amount"),
    ("Bid document fee", "cost of bid document fee"),
    ("Bid validity", "period of validity of bids days"),
    ("Completion period", "stipulated period of completion time months"),
    ("Defect Liability Period", "defect liability period"),
    ("Performance security", "performance security percentage"),
    ("Last date for bid submission", "last date time bid submission closing"),
    ("Bid opening date", "date of opening of bids envelope"),
    ("Contractor registration needed", "registration class contractor eligibility"),
]


def extract(lib, doc, per_field=3):
    """Return {field: {"value", "page"}} for one document, using one Gemini call."""
    blocks, seen = [], set()
    for name, q in FIELDS:
        for h in lib.search(q, per_field, [doc], mode=ask.MODE):
            if h["idx"] in seen:
                continue
            seen.add(h["idx"])
            blocks.append({"source": h["source"], "pages": [h["page"]], "text": h["text"]})
    context = "\n\n".join(f"[p.{b['pages'][0]}]\n{b['text']}" for b in blocks)
    names = [n for n, _ in FIELDS]
    prompt = (
        "From the tender excerpts below, fill in these fields: " + "; ".join(names) + ". "
        "Return a JSON object whose keys are exactly these field names. Each value is an object "
        '{"value": "...", "page": N} with the value copied as written in the excerpt (keep units '
        'and currency) and the page from the [p.N] mark. If an excerpt does not clearly give a '
        'field, use {"value": null, "page": null}. Do not guess.\n\nEXCERPTS:\n' + context)
    data = json.loads(ask.generate(prompt, as_json=True))
    out = {}
    for n in names:
        item = data.get(n) or {}
        value = item.get("value") if isinstance(item, dict) else None
        if value:
            out[n] = {"value": str(value), "page": item.get("page")}
    for n, item in out.items():
        warn = ask.check_answer(f"{item['value']} [{doc} p.{item['page']}]", blocks)
        if warn:
            item["check"] = True
    return out


if __name__ == "__main__":
    lib = query.load_library()
    docs = sys.argv[1:] or lib.names()
    for doc in docs:
        facts = extract(lib, doc)
        folder = query.INDEX_DIR / doc.rsplit(".", 1)[0]
        (folder / "facts.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1), "utf-8")
        print(f"\n{doc}: {len(facts)} fields")
        for k, v in facts.items():
            print(f"  {k}: {v['value']} (p.{v['page']}){'  <- check' if v.get('check') else ''}")
