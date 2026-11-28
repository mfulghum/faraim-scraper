# Evaluation results — faraim-27b LoRA merge (2026-11-27)

Model under test: `out/faraim-27b-merged` (Qwen3.8-27B base + LoRA r16/a32,
3 epochs @ lr 1e-4, completion-only on `sft_closed_book`, 6,840 steps).
Scorer: `scripts/eval_offline.py` (same prompts + citation validator as
`faraim_scraper.eval_gold`; thinking disabled via `enable_thinking:false`).

| Model | Set | Mode | Result | Rows |
|---|---|---|---|---|
| merged | gold (120) | closed | 21/120 = 17.5% | work/eval_merged_offline2.jsonl |
| base   | gold (120) | closed | 22/120 = 18.3% | work/eval_base_closed.jsonl |
| merged | gold (120) | oracle | 115/120 = 95.8% | work/eval_merged_oracle.jsonl |
| base   | gold (120) | oracle | **118/120 = 98.3%** | work/eval_base_oracle.jsonl |
| merged | acs_gold (300 sample, seed 7) | closed | 27/300 = 9.0% hit-any, mean coverage 4.0% | work/eval_merged_acs.jsonl |

Baselines: gold reference answers self-score 120/120 (scorer ceiling);
base model 3-question spot checks: closed 0/3, oracle 3/3.

## Reading (updated after base oracle control)

Base oracle 98.3% vs merged 95.8%: a 3-question gap on n=120 (~1.5 sigma)
— statistically indistinguishable, and the set is saturated for both.
Deeper checks on the same runs (quote extraction + citation resolution):

| measure (oracle, n=120) | merged | base |
|---|---|---|
| quote spans verbatim in gold excerpt or a cited section | 137/185 = 74.1% | 187/257 = 72.8% |
| answers whose quotes are ALL verbatim | 69 | 68 |
| cited-but-nonexistent sections | 6 | 6 |

No measurable axis separates LoRA from base in oracle mode. Mechanistic
explanation: the teacher (Flash-Next) is a distilled variant of the same
Qwen3.8 lineage, so SFT could not inject knowledge the base lacked; at best
it reinforces the contract.

### Distractor test (adversarial context, same 120 rows, seed 7)

| model | refusal rate |
|---|---|
| merged | 120/120 = 100% |
| base   | 120/120 = 100% |

Both refuse cleanly and both quote what the distractor excerpt *does*
cover (119/120 base answers cite the distractor's own section) — the
base model's instruction-following already implements the abstention
contract that the 3,972 SFT abstention pairs were meant to teach.

## Verdict

Four independent axes (closed citation, oracle citation, quote fidelity,
distractor abstention): base Qwen3.8-27B is statistically indistinguishable
from the LoRA merge. The fine-tune is retired from the serving path.

What this project actually produced (and what to ship):
1. **The dataset** (42,680 validator-enforced verbatim-cited pairs + ACS
   crosswalk + retrieval index + gold sets) — published at
   huggingface.co/datasets/mfulghum/far-aim.
2. **The citation validator** (citations.SectionIndex) — enforce at serving
   time: reject/regenerate any answer whose quotes are not verbatim in a
   resolvable cited section. This is the guard the eval exposed as missing
   (both models fabricate quotes when answering from memory, e.g. the
   "15 minutes before" §101.33 confabulation; the validator catches it).
3. **The eval suite** (eval_gold.py + scripts/eval_offline.py incl.
   --mode distractor) — reusable for any future checkpoint, including a
   better-teacher LoRA should one exist.

Serving recommendation: retriever + base Qwen3.8-27B (or the already-served
Flash-Next, same lineage) + the SYSTEM_PROMPT contract + serving-time quote
validation. The merge (out/faraim-27b-merged, 51 GB) is kept as an artifact;
delete at the user's discretion.

## End-to-end validated RAG (scripts/rag_served.py, 2026-11-27)

Retrieval (bge-base dense over the full 9,781-section index + LLM listwise
rerank + query-mention pinning) -> generation (served Flash-Next, thinking
off, training-format prompt) -> verbatim-quote/citation gate with one
retry; anything unverified becomes a clean refusal.

Gold set (120), current default config. Multi-perspective HyDE, two
independent runs (seed 7 / seed 11, i.e. fresh sampled drafts):

| measure | run A | run B |
|---|---|---|
| retrieval@4 hit rate | 108/120 = 90.0% | 107/120 = 89.2% |
| validated accuracy | 95/120 = **79.2%** | 87/120 = **72.5%** |
| shipped answers | 102 | 97 |
| precision on shipped answers | 93.1% | 89.7% |
| clean refusals | 18 | 23 |
| fabricated quotes shipped | **0** | **0** |

Headline: **~76% validated accuracy (±4) with ~91% precision on what it
ships, and zero fabricated quotes ever shipped.** The gate's retry is now
informative: when a quote is verbatim-true but attributed to the wrong
section (the AIM restates FARs in paraphrase, so the model quotes the FAR
while citing the AIM), the verifier locates the true source corpus-wide and
the retry says "your quote is verbatim in 14 CFR § 91.159, which you did not
cite" -- converting would-be refusals into properly attributed answers.
Audit of rejected spans before this change: 84/190 were true quotes with
wrong attribution, 106/190 true fabrications (which still never pass --
verified 0/40 leaks on closed-book fabrications).

(An earlier hypothesis -- that scraped-table furniture (pipe/dot runs)
broke table quotes -- was tested and REJECTED: the table-fold matcher
rescued 0/45 rejections. The failures were word-level paraphrases, i.e.
the model quoting the parallel FAR. Code removed.)

Progression of the same scorer/config line: dense 61.7% -> +BM25 64.2% ->
+windowed embeddings & single HyDE 69.2% -> +3-perspective HyDE 70.8-75.0%
-> +cross-source attribution retry 72.5-79.2%.

## ACS gold set (120 sampled objectives, seed 7) -- link-walk is the answer

Retrieval mode (superseded for ACS) vs deterministic link-walk mode
(`acs_link_candidates`, default for --gold acs; --no-acs-links to disable):

| measure | retrieval mode | **link-walk (current)** |
|---|---|---|
| retrieval@4 hit rate | 24.2% | **100%** |
| validated accuracy | 21.7% | **51.7%** |
| shipped answers | 57 | 64 |
| precision on shipped | 45.6% | **96.9%** |
| clean refusals | 63 | 56 |
| fabricated quotes shipped | 0 | **0** |

Why retrieval mode was doomed: ACS objectives are context-free fragments
("Common errors related to this Task.") and the gold links are build-time
LLM full-text judgments (evidence field: llm full-text 313/313; the ACS
PDFs' own refs column is empty) pinned to single chunks -- chapter-relaxed
retrieval is 72%@4/93%@16, so retrieval found the right chapter but lost
points citing a different chunk than the build LLM picked. Query enrichment
from acs_tasks.jsonl HURT (recall@4 18->12%): the links are editorial, not
semantically recoverable. The links already exist in data/acs/acs_links.jsonl
(18,945/18,967 elements, 317/317 gold coverage in the sample, top-6 by
evidence quality keeps 120/120) -- so ACS mode walks them: linked sections
become the excerpts (handbook/FAR/AIM, no rerank on student links, per
the original design), the served model drafts the student-facing answer,
and the same verbatim-quote gate guards it.

Gate lessons from the link-walk iterations (each measured, not assumed):
- Objective-text quotes: ACS wording quoted verbatim is allowed as extra
  text (it IS FAA text) but is NOT a citable source -- students need the
  handbook cited, not the task restated. Making the objective a citable
  excerpt dropped accuracy 51.7->20.8% (model cited the easy thing).
- Quote-discipline prompt sentence ("use quotes only for verbatim copy"):
  caused paraphrase-without-quotes and 20 unresolvable-citation refusals.
  Removed.
- One-shot exemplar from a verified answer: 51.7->45%. The model imitates
  exemplar CONTENT, not its discipline. Kept behind --acs-exemplar.

Remaining refusal cause (56): model paraphrases explanatory handbook prose
inside quotation marks -- gate correctly rejects what it cannot verify.

Coverage push (multi-retry + greedy drafting), two independent samples:

| measure | retries=1, temp 0.2 | **retries=3, temp 0.0 (now default)** |
|---|---|---|
| validated accuracy | 51.7% | **64.2% / 66.7%** |
| shipped answers | 64 | 78 / 80 |
| precision on shipped | 96.9% | **98.7% / 100%** |
| refusals | 56 | 42 / 40 |

~35% of shipped answers now arrive via retry (each retry is fed the
specific failing quote); first-pass failures on ACS handbook prose are
63%, and greedy drafting + 3 feedback retries convert most of the
recoverable ones. FAR/AIM gold set under the same defaults: validated
accuracy 78.3%, shipped 103 at 91.3% precision, 17 refusals (best yet)
-- no regression, so 3/0.0 became the global defaults. The residual
~33% refusals are paraphrase-in-quotes the model keeps re-attempting;
they are refusals to ship unverifiable wording, never fabrications.

How it got here, per change:
1. **Sliding-window embeddings** (600-char windows / 400 stride, title
   repeated, max-pooled per doc; cache work/rag_corpus_winemb_*.npz). The
   original [:1200]-char truncation made late text in long sections (AIM
   3-5-3 at 11k chars, FAR 107.140 at 4.5k) invisible to dense retrieval.
2. **HyDE query expansion** (--no-hyde; --hyde-n 1..3): the served model
   drafts regulatory-style text per query (perspectives: rule text, key
   terms, examiner restatement), drafts are embedded and max-fused. Closes
   the colloquial-vs-regulatory vocabulary gap (the seven "drone"/Part-107
   questions both original channels missed). Single-draft pool recall@16
   84->92%; three perspectives lift ranking-quality (offline recall@4
   77->83%) and end-to-end accuracy ~+4 pts.
3. **BM25** auto-disabled when HyDE is on: windowed+HyDE dense captures
   everything the lexical channel used to rescue, and its weight was
   measurably degrading the pool (84% -> 80%). Available for non-HyDE
   configs via --bm25-weight with --no-hyde.
4. **Cross-source attribution retry** (Verifier.corpus + leak detection in
   verify): rejected spans are matched against every section in the corpus;
   a span that is verbatim-true in an uncited section produces a targeted
   retry message instead of a refusal. Motivated by the table-gold audit
   (table-expected items scored ~65% vs ~75% prose -- because AIM tables
   paraphrase FAR rules and the model quoted the FAR verbatim while citing
   the AIM).

Earlier dense-only detail, `work/rag_gold_final.jsonl`:

| measure | value |
|---|---|
| retrieval@4 hit rate | 90/120 = 75.0% |
| validated accuracy | 74/120 = 61.7% |
| precision on shipped answers | 74/96 = 77.1% |
| fabricated quotes shipped | 0 (gate-enforced) |
| clean refusals | 24/120 = 20.0% |
| gate: retry repairs | 29/53 first-pass failures repaired |
| gate: false-reject cost | 16 refusals would have cited correctly |
| validated acc when retrieval hits | 74/90 = 82.2% |

vs the same model WITHOUT validation: ~49-62% raw accuracy with the
remainder confident fabrications ("15 minutes before the operation",
§101.33(b)(1), invented handbook quotes). The gate converts hallucinations
into refusals -- that is the reliability the fine-tune failed to deliver,
manufactured at inference instead.

Remaining headroom (in order of expected payoff): the 18 gold sections
missed by BOTH retrieval channels (harder queries -- a stronger embedder or
hybrid query expansion), table-heavy AIM sections as the dominant
false-reject source (few-shot exemplars in the prompt), k=6.

## Reading

1. **Oracle mode is the metric that matters.** 95.8% shows the fine-tune
   learned its actual job: extract, quote verbatim, and cite the governing
   text when given the excerpt. The 5 rejects quote correct governing text
   but cite an adjacent paragraph or miss a second required citation
   (3-2-1 vs 4-1-15; 105.25 without 105.17; 3-4-9 x2; 3-5-10) — citation-
   string misses, not content hallucinations. True ceiling ~96-98%.

2. **Closed-book scores do not discriminate** merged (17.5%) vs base
   (18.3%) — the LoRA adds nothing to verbatim recall, as expected: 42k
   verbatim-cited pairs cannot be memorized into 27B weights. Also
   21/120 gold questions leak the expected citation into the question text
   ("Under 14 CFR § 105.1, ..."), so the ~18% is largely echo-of-prompt.
   ACS closed (9%) has no such leaks and measures pure parametric recall.

3. **No retraining on account of the closed numbers.** Eval loss bottomed
   ~epoch 1 (0.63) and rose to 0.688; rerunning 2 epochs @ 5e-5 will not
   move closed-book citation accuracy — that is a model-capacity/task
   limit, not a recipe artifact. Deployment contract: answers must be
   retrieval-grounded (oracle-mode behavior), and any closed-book answer
   should be gated by the same verbatim quote-in-section check the data
   pipeline enforces (`SectionIndex.validate_pair` / `quote_in_section`).

## Artifacts
- `work/eval_merged_offline.jsonl` — first closed run (thinking ON, preamble;
  superseded by eval_merged_offline2.jsonl)
- ACS coverage histogram (300 sample): 273 zeros, 5 full, remainder partial.

## Open items
- publish dataset (currently private) — user's call
- quantize merge (llmcompressor compressed-tensors) for TensorFold serving,
  then served eval_gold with --url http://localhost:8888/v1 --model faraim-27b
