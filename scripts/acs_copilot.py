"""ACS copilot: tie ACS codes to the knowledge a student must know.

Design (measured, see docs/EVAL_RESULTS.md): the model writes the
explanation in its own words and NEVER authors quotes -- the pipeline
attaches verbatim governing sentences from the dataset's stored ACS links
(data/acs/acs_links.jsonl), so nothing printed as a quote can ever be
fabricated. Any stray quote the model emits is verified and de-quoted.

Usage:
  .venv-train/bin/python scripts/acs_copilot.py                 # REPL
  .venv-train/bin/python scripts/acs_copilot.py --ask "PR.C.D.K2"
  .venv-train/bin/python scripts/acs_copilot.py --ask how do I recover from a spin

At the prompt: paste an ACS code (PA.I.A.K1), a task prefix (PR.C.D lists
its elements), or plain English (matched to the closest ACS element).
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from openai import OpenAI  # noqa: E402

from faraim_scraper.citations import SectionIndex, canonical_citation  # noqa: E402
import rag_served as R  # noqa: E402

CODE_RE = re.compile(r"^[A-Z]{1,3}(\.[A-Z0-9]{1,4}){1,3}(\.[KR]\d{1,2})?$",
                     re.IGNORECASE)
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")

EXPLAIN_SYSTEM = (
    "You are an FAA airman-certification-standards study assistant for "
    "flight students and mechanics students. Explain, in your own words "
    "and using no quotation marks at all, what the applicant must know and "
    "be able to do to satisfy the ACS element, based only on the provided "
    "excerpts. Be concrete and checkride-practical (what the examiner will "
    "ask, the key numbers/conditions). If the excerpts do not cover the "
    "element, say so plainly. Do not invent citations; the system attaches "
    "official verbatim quotes itself.")


def load_acs():
    elements = {}
    for line in Path("data/acs/acs_elements.jsonl").read_text(
            encoding="utf-8").splitlines():
        r = json.loads(line)
        elements[r["code"]] = r
    link_map = {}
    for line in Path("data/acs/acs_links.jsonl").read_text(
            encoding="utf-8").splitlines():
        r = json.loads(line)
        link_map[r["code"]] = r
    return elements, link_map


def element_embeddings(elements, model):
    """Cached embeddings of every ACS element text, for free-text matching."""
    codes = sorted(elements)
    cache = Path("work/copilot_elememb.npz")
    texts = [f"{elements[c]['task_title']}: {elements[c]['text']}"
             for c in codes]
    key = str(hash(tuple(texts)))
    if cache.is_file():
        z = np.load(cache, allow_pickle=True)
        if str(z.get("ids_hash", "")) == key:
            return codes, z["emb"]
    print(f"embedding {len(texts)} ACS elements ({model.split('/')[-1]})...",
          flush=True)
    emb = R.embed([R.QUERY_PREFIX + t for t in texts], model)
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, emb=emb, ids_hash=key)
    return codes, emb


_JUNK_RE = re.compile(
    r"eCFR|bulk XML|derived|Title 14|Section \d+\.\d+|https?://|\[Excerpt|"
    r"^\s*(Part|Chapter|Appendix|FIGURE|Table)\b", re.IGNORECASE)


def pick_sentences(text, n=2):
    """Candidate verbatim sentences: complete, substantive, non-table,
    non-scraping-furniture (section headers etc.)."""
    out = []
    for s in _SENT_RE.split(text):
        s = re.sub(r"^\d{3,}", "", " ".join(s.split()))
        if (60 <= len(s) <= 350 and s.count('.') < 5
                and not _JUNK_RE.search(s)):
            out.append(s)
    if out:
        return out[:40]
    head = " ".join(text.split())          # collapsed, still verbatim-safe
    return [] if _JUNK_RE.search(head[:350]) else [head[:300]]


def build_answer(client, model, el, hits, embed_model, max_quotes=5):
    """One served call for the explanation (own words, no quote duty); the
    pipeline attaches verbatim governing sentences chosen by embedding
    similarity to the element text. Returns (explanation, quotes)."""
    head = f"{el['doc_title']} {el['doc_id']} - {el['code']}"
    context = (f"[{head}] Task {el['task']}: {el['task_title']} - Area "
               f"{el['area']}: {el['area_title']}. ACS element: {el['text']}")
    blocks = [f"[Excerpt {i}] {h['title']}\n{h['text']}"
              for i, h in enumerate(hits, 1)]
    user = context + "\n\nProvided excerpts:\n\n" + "\n\n".join(blocks)
    msgs = [{"role": "system", "content": EXPLAIN_SYSTEM},
            {"role": "user", "content": user}]
    expl = R.ask(client, model, msgs)

    # pipeline-attached verbatim quotes: score each section's sentences
    # against the element text; keep the best per section, in link order
    qemb = R.embed([R.QUERY_PREFIX + el["text"]], embed_model)
    sents, owner = [], []
    for hi, h in enumerate(hits):
        for s in pick_sentences(h["text"]):
            sents.append(s)
            owner.append(hi)
    if sents:
        semb = R.embed(sents, embed_model)
        sims = (qemb @ semb.T)[0]
        # top-scoring sentence per section, then preserve link order
        chosen, seen_sec = [], set()
        for idx in np.argsort(-sims):
            hi = owner[int(idx)]
            if hi in seen_sec:
                continue
            seen_sec.add(hi)
            chosen.append((hi, sents[int(idx)]))
            if len(chosen) >= max_quotes:
                break
        quotes = []
        for hi, s in sorted(chosen):
            h = hits[hi]
            # belt-and-braces: the attached quote must be verbatim in source
            if not R.quote_matches(s, h["text"]):
                continue
            rec = hits[hi].get("_rec")
            cit = canonical_citation(rec) if rec else h["title"]
            quotes.append((cit, s.strip()))
    else:
        quotes = []

    # strip any quotation marks the model invented (defense in depth: the
    # prompt forbids them, a disobeyed quote must not look like a citation)
    expl = expl.replace("\u201c", "").replace("\u201d", "").replace('"', "")
    return expl, quotes


def render(el, hits, expl, quotes):
    lines = [f"\n{el['code']} - {el['task_title']} (Area {el['area']}: "
             f"{el['area_title']}), {el['doc_title']} {el['doc_id']}",
             f"Element ({el['elem_type']}): {el['text']}", ""]
    for ln in expl.strip().splitlines():
        lines.append("  " + ln)
    if quotes:
        lines.append("\n  Governing text (verbatim):")
        for cit, s in quotes:
            lines.append(f"    {cit}\n      \u201c{s}\u201d")
    if hits:
        lines.append("\n  Study sources: " + "; ".join(
            dict.fromkeys(h["title"] for h in hits)))
    return "\n".join(lines)


def resolve_query(client, elements, link_map, codes, eemb, query,
                  embed_model):
    """Returns (element or None, note)."""
    q = query.strip()
    if CODE_RE.match(q.replace(" ", "").upper()):
        code = q.replace(" ", "").upper()
        if code in elements:
            return elements[code], None
        pref = code.rstrip(".")
        kids = [c for c in codes if c.startswith(pref + ".")]
        if kids:
            lines = [f"  {c}: {elements[c]['text'][:90]}" for c in kids[:25]]
            return None, (f"Task {pref} has {len(kids)} elements:\n"
                          + "\n".join(lines))
        return None, f"No ACS element matches code {code}."
    # free text: nearest element by embedding
    qemb = R.embed([R.QUERY_PREFIX + q], embed_model)
    sims = (qemb @ eemb.T)[0]
    top = np.argsort(-sims)[:3]
    best = codes[int(top[0])]
    if sims[top[0]] < 0.25:
        return None, (f"Nothing in the ACS maps to: {q!r}\n"
                      "Nearest guesses:\n"
                      + "\n".join(f"  {codes[i]} ({sims[i]:.2f}): "
                                  f"{elements[codes[i]]['text'][:80]}"
                                  for i in top))
    alts = "\n".join(f"  (did you mean {codes[i]} ({sims[i]:.2f}): "
                     f"{elements[codes[i]]['text'][:70]}?)"
                     for i in top[1:] if sims[i] > sims[top[0]] - 0.05)
    return elements[best], alts or None


_NOT_COVERED = re.compile(r"not covered|do(?:es)? not cover|"
                          r"do(?:es)? not contain", re.IGNORECASE)


def retrieval_fallback_hits(el, docs, wemb, doc_idx, embed_model, k=4):
    """When the stored links under-deliver (model says so), fall back to
    dense retrieval over the full corpus -- same engine as --gold acs
    retrieval mode, but only as the rescue channel, not the primary."""
    qemb = R.embed([R.QUERY_PREFIX + el["text"]], embed_model)
    sims = R.doc_sims(qemb, wemb, doc_idx, len(docs))
    seen, hits = set(), []
    for j in np.argsort(-sims[0]).tolist():
        d = docs[j]
        if d["section_id"] in seen or len(d["text"].strip()) < 50:
            continue
        seen.add(d["section_id"])
        hits.append({"_id": d["section_id"], "section_id": d["section_id"],
                     "title": d["title"], "text": d["text"][:3500]})
        if len(hits) >= k:
            break
    return hits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://localhost:8888/v1")
    p.add_argument("--model", default="Qwen3.8-Flash-Next")
    p.add_argument("--embed-model", default=R.DEFAULT_EMBED)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--ask", help="answer once and exit")
    p.add_argument("--max-links", type=int, default=4)
    args = p.parse_args()

    elements, link_map = load_acs()
    codes, eemb = element_embeddings(elements, args.embed_model)
    index = SectionIndex(args.data)
    client = OpenAI(base_url=args.url, api_key="none", timeout=300)
    print(f"ACS copilot: {len(elements)} elements, {len(link_map)} with "
          f"knowledge links.  Type an ACS code, a task prefix, or a "
          f"question.  (quit to exit)")

    def handle(query):
        corpus_cache = main.__dict__.setdefault("_corpus_cache", {})
        el, note = resolve_query(client, elements, link_map, codes, eemb,
                                 query, args.embed_model)
        if el is None:
            print(note)
            return
        hits = R.acs_link_candidates(index, link_map, el["code"],
                                     max_links=args.max_links)
        for h in hits:                       # attach record for citation
            h["_rec"] = index.get(h["section_id"])
        if not hits:
            print(f"{el['code']}: no stored knowledge links for this "
                  f"element.\nElement: {el['text']}")
            return
        expl, quotes = build_answer(client, args.model, el, hits,
                                    args.embed_model)
        if _NOT_COVERED.search(expl):
            # stored links under-delivered for this element: rescue via
            # dense retrieval over the full corpus, then re-explain
            if corpus_cache.get("wemb") is None:
                print("  (links insufficient -- building retrieval "
                      "fallback index...)", flush=True)
                corpus_cache["docs"] = R.load_corpus(index)
                corpus_cache["wemb"], corpus_cache["doc_idx"] = \
                    R.corpus_embeddings(corpus_cache["docs"],
                                        args.embed_model)
            fb = retrieval_fallback_hits(el, corpus_cache["docs"],
                                         corpus_cache["wemb"],
                                         corpus_cache["doc_idx"],
                                         args.embed_model)
            for h in fb:
                h["_rec"] = index.get(h["section_id"])
            expl2, quotes2 = build_answer(client, args.model, el, fb,
                                          args.embed_model)
            if not _NOT_COVERED.search(expl2):
                hits, expl, quotes = fb, expl2, quotes2
        print(render(el, hits, expl, quotes))

    if args.ask:
        handle(args.ask)
        return 0
    while True:
        try:
            q = input("\nacs> ").strip()
        except EOFError:
            break
        if not q or q in {"q", "quit", "exit"}:
            break
        try:
            handle(q)
        except Exception as e:                    # keep the REPL alive
            print(f"error: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
