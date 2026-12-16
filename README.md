# AskHR - Enterprise HR Policy Assistant (Hybrid RAG)

A chatbot that answers employee questions about **leave, travel, insurance and remote work** from HR policy PDFs, **with source citations** (file + page).

**Stack:** LangChain - FAISS (semantic) + BM25 (keyword) hybrid retrieval - Gemini (generation + embeddings) - RAGAS (LLM-judged evaluation) - Streamlit UI.

```
 PDFs --> loader (pypdf, header/footer strip) --> chunking (fixed | recursive)
                                                        |
                            +---------------------------+---------------------------+
                            v                                                       v
                     BM25 (rank_bm25)                                  FAISS (cosine, Gemini/HF/offline embeddings)
                            |  top-N by keyword                                     |  top-N by meaning
                            +------------- Reciprocal Rank Fusion (weighted) -------+
                                                        |
                                           top-k passages [1]..[k]
                                                        |
                          Gemini (grounded prompt, cites [n])  --or--  offline extractive answerer
                                                        |
                              answer + sources (file, page, snippet, BM25/FAISS ranks)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/generate_sample_pdfs.py     # 4 sample policy PDFs -> data/policies/  (skip if you add your own)
cp .env.example .env                       # add GOOGLE_API_KEY=... for Gemini (optional, see below)

streamlit run app.py                       # chat UI
python -m askhr ask "How many days of annual leave do I get?"
pytest -q                                  # 42 tests
```

**With no API key** the project still runs end-to-end in *offline mode* (deterministic hashing embeddings + an extractive answerer that cites sentences). This is what the tests/CI use. **With `GOOGLE_API_KEY`** (get one at https://aistudio.google.com/apikey) it automatically switches to Gemini for both generation (`gemini-2.5-flash`) and embeddings (`gemini-embedding-001`). Use your own PDFs by dropping them in `data/policies/` (or upload them in the sidebar); the index rebuilds automatically when files or settings change.

## Commands

| Command | What it does |
|---|---|
| `python -m askhr ingest` | Rebuild the BM25 + FAISS index |
| `python -m askhr ask "..." [--mode hybrid\|bm25\|dense] [--top-k 4] [--json]` | Ask from the CLI |
| `python -m askhr experiments --embeddings hashing,gemini,huggingface:BAAI/bge-small-en-v1.5` | Grid: chunking x size x embeddings x retriever x top-k (hit-rate, MRR, context precision) -> `eval/results/` |
| `python -m askhr ragas --prompt v1` / `--prompt v2` | RAGAS scores (faithfulness, answer relevancy, context precision) - needs `GOOGLE_API_KEY` |
| `python -m askhr ragas --dry-run` | Build the RAGAS dataset only (no LLM judge) |

## Project layout

```
app.py                      Streamlit chat UI (sources, retrieval mode + top-k controls, PDF upload)
askhr/loader.py             PDF -> page Documents (cleans headers/footers, re-flows clauses)
askhr/chunking.py           fixed (CharacterTextSplitter) vs recursive (RecursiveCharacterTextSplitter)
askhr/embeddings.py         gemini | huggingface | hashing (offline)
askhr/retriever.py          HybridRetriever: BM25 + FAISS + weighted RRF, save/load, LangChain BaseRetriever adapter
askhr/indexing.py           build / persist / auto-invalidate the index
askhr/prompts.py            v1 (baseline) and v2 (tuned) prompts
askhr/llm.py                GeminiAnswerer + offline ExtractiveAnswerer
askhr/rag.py                AskHR pipeline -> answer + citations (+ graceful fallback if Gemini fails)
askhr/evaluation/           golden-set metrics, experiment grid, RAGAS harness
eval/golden_set.json        40 labelled questions (28 natural, 12 exact-term) ; eval/unanswerable.json
tests/                      42 tests (unit, pipeline, Streamlit AppTest)
```

## How hybrid retrieval works

BM25 and FAISS each return their top `4k` chunks. Scores are not comparable, so they are fused by **weighted Reciprocal Rank Fusion**: `score(chunk) = w_bm25/(60+rank_bm25) + w_dense/(60+rank_dense)` (default 0.5/0.5, `ASKHR_BM25_WEIGHT`). BM25 rescues identifiers and exact terms (`Form T-12`, `MediAssist`, `HR-LV-004`, phone numbers); dense retrieval rescues paraphrases ("time off" vs "leave"). The tokenizer keeps hyphenated identifiers whole, normalises `5,00,000` -> `500000`, and applies a tiny stemmer plus an HR synonym table for query expansion (`askhr/text_utils.py` - extend it with your vocabulary).

## Experiment results (measured in this repo)

`python -m askhr experiments` on the sample corpus (4 PDFs, 7 pages, 40 labelled questions). A retrieved chunk is "relevant" if it is from the right PDF **and** contains the evidence phrase, so splitting evidence across chunks is penalised. Averages over all grid cells (3 embeddings x 3 chunk sizes x 3 retrievers x k in {1,3,5}):

| Chunking | hit-rate | MRR | ctx-precision |   | Chunk size | hit-rate | MRR |
|---|---|---|---|---|---|---|---|
| fixed | 0.980 | 0.961 | 0.511 |   | 300 | 0.972 | 0.943 |
| recursive | **0.994** | **0.990** | **0.518** |   | 600 | 0.993 | 0.988 |
|  |  |  |  |   | 1000 | **0.997** | **0.994** |

| Retriever (k=3) | hit-rate | MRR |
|---|---|---|
| BM25 | 1.000 | 0.988 |
| FAISS (dense) | 0.995 | 0.968 |
| **Hybrid** | 1.000 | 0.986 |

**Findings, and honest caveats**
- **Recursive > fixed**, most clearly at small chunk sizes (it keeps clauses intact; fixed windows cut evidence in half). At 600 chars with k=3 the two are within noise on this small corpus.
- **Bigger chunks score slightly higher** on these short-answer questions; the default is 600 chars / 100 overlap as a balance (1000 hurts precision of citations and prompt size on longer policies). Re-tune on your documents.
- **Hybrid beats dense-only** (esp. exact-term questions) and **matches BM25** here. That is expected with the offline embeddings used for this run: they are lexical (hashed words/char n-grams), so they cannot add *semantic* recall over BM25. The semantic benefit of hybrid shows up only with real embeddings - run `python -m askhr experiments --embeddings gemini,huggingface:...` on your corpus to measure it.
- With 25 chunks and 40 questions the grid is small; differences of ~0.01 are not significant.

## RAGAS evaluation and tuning

`askhr/evaluation/ragas_eval.py` runs every golden question through the pipeline and scores **faithfulness**, **response (answer) relevancy** and **context precision** with Gemini as judge. Suggested tuning loop:

```bash
export GOOGLE_API_KEY=...
for p in v1 v2; do python -m askhr ragas --prompt $p; done                       # prompt A/B
ASKHR_CHUNK_SIZE=800 ASKHR_CHUNK_OVERLAP=120 ASKHR_TOP_K=5 python -m askhr ragas   # chunk size / top-k
```
Scores land in `eval/results/ragas_scores_<config>.csv`. `v1` is a naive prompt; `v2` adds grounding rules, mandatory `[n]` citations, exact quoting of numbers/conditions and an explicit refusal sentence - these target faithfulness. Lower top-k raises context precision; higher top-k raises recall - pick per your scores.

## Configuration (env / `.env`)

`GOOGLE_API_KEY`, `ASKHR_LLM_MODEL`, `ASKHR_EMBEDDING_PROVIDER` (`gemini|huggingface|hashing`), `ASKHR_EMBEDDING_MODEL`, `ASKHR_CHUNK_STRATEGY`, `ASKHR_CHUNK_SIZE`, `ASKHR_CHUNK_OVERLAP`, `ASKHR_TOP_K`, `ASKHR_RETRIEVAL_MODE`, `ASKHR_BM25_WEIGHT`, `ASKHR_PROMPT_VERSION`, `ASKHR_POLICY_DIR`, `ASKHR_INDEX_DIR`, `ASKHR_HELPDESK_EMAIL`. See `.env.example`.

## What is tested

42 pytest tests: PDF loading/cleaning, both chunkers, embeddings, BM25/dense/hybrid retrieval (incl. exact-identifier queries), index persistence + invalidation, citations, refusal of out-of-scope questions, Gemini chain (with a fake chat model), LLM-failure fallback, experiment grid, RAGAS dataset build, CLI, and the Streamlit UI (via `AppTest`).
**Not exercised in CI** (need network/API key): live Gemini calls, live RAGAS scoring, HuggingFace embeddings.

## Limitations

Single-turn Q&A (no chat memory); text PDFs only (scanned PDFs need OCR first); the offline extractive mode is a heuristic fallback, not a substitute for Gemini; policy content in `data/policies/` is fictional sample data.

## License

MIT - see `LICENSE`.
