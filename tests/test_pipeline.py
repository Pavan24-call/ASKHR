import json

import pytest

from askhr.chunking import split_documents
from askhr.embeddings import HashingEmbeddings, get_embeddings
from askhr.evaluation.dataset import load_golden, load_unanswerable
from askhr.evaluation.retrieval_metrics import evaluate_retrieval, is_relevant
from askhr.indexing import build_retriever, load_or_build
from askhr.llm import ExtractiveAnswerer, GeminiAnswerer
from askhr.loader import clean_page_text, load_policies
from askhr.prompts import NOT_FOUND, get_prompt
from askhr.retriever import HybridRetriever
from askhr.text_utils import normalize_ws, stem, tokenize


# ------------------------------------------------------------------ text utils / loader
def test_tokenizer_keeps_identifiers_and_numbers():
    toks = tokenize("Form T-12 for HR-LV-004 costs INR 5,00,000")
    assert "t-12" in toks and "hr-lv-004" in toks and "500000" in toks
    assert "for" not in toks


def test_stemmer_is_consistent():
    assert stem("leaves") == stem("leave") == "leav"
    assert stem("approved") == stem("approve")


def test_loader_extracts_pages_and_strips_footers(policy_dir):
    docs = load_policies(policy_dir)
    assert {d.metadata["source"] for d in docs} == {
        "leave_policy.pdf", "travel_expense_policy.pdf", "health_insurance_policy.pdf", "remote_work_policy.pdf"}
    assert all(d.metadata["page"] >= 1 for d in docs)
    assert not any("Internal use only" in d.page_content for d in docs)
    assert not any("Page 1" in d.page_content for d in docs)


def test_clean_page_text_splits_clauses():
    raw = "Title\n1. Scope\n1.1 First. Some wrapped\nline of text.\n1.2 Second. More."
    out = clean_page_text(raw)
    assert "Some wrapped line of text." in out
    assert out.count("\n\n") >= 3


def test_every_golden_evidence_phrase_exists_in_its_source(policy_dir):
    """Guards the eval set: labelled evidence must really be in the labelled PDF."""
    docs = load_policies(policy_dir)
    for item in load_golden():
        text = " ".join(normalize_ws(d.page_content) for d in docs if d.metadata["source"] == item["source"])
        assert normalize_ws(item["evidence"]) in text, item["id"]


# ------------------------------------------------------------------------------ chunking
@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_chunking_respects_size_and_metadata(policy_dir, strategy):
    docs = load_policies(policy_dir)
    chunks = split_documents(docs, strategy, 300, 40)
    assert len(chunks) > len(docs)
    assert all(len(c.page_content) <= 300 for c in chunks)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_recursive_splits_on_clause_boundaries_more_often_than_fixed(policy_dir):
    docs = load_policies(policy_dir)
    rec = split_documents(docs, "recursive", 300, 40)
    fixed = split_documents(docs, "fixed", 300, 40)
    starts_clean = lambda cs: sum(c.page_content[0].isdigit() or c.page_content[0].isupper() for c in cs) / len(cs)
    assert starts_clean(rec) > starts_clean(fixed)


def test_invalid_chunk_config():
    with pytest.raises(ValueError):
        split_documents([], "fixed", 100, 100)
    with pytest.raises(ValueError):
        split_documents([], "bogus", 100, 10)


# ---------------------------------------------------------------------------- embeddings
def test_hashing_embeddings_are_normalised_and_deterministic():
    e = HashingEmbeddings()
    a, b = e.embed_query("annual leave"), e.embed_query("annual leave")
    assert a == b
    assert abs(sum(x * x for x in a) - 1) < 1e-4
    assert len(e.embed_documents(["x y", "z"])) == 2


def test_unknown_embedding_provider():
    with pytest.raises(ValueError):
        get_embeddings("nope")


# --------------------------------------------------------------------------- retrieval
def test_retrieval_modes_return_expected_top_hit(app):
    r = app.retriever
    for mode in ("bm25", "dense", "hybrid"):
        hits = r.search("Which form is needed for international travel?", top_k=3, mode=mode)
        assert hits[0].doc.metadata["source"] == "travel_expense_policy.pdf", mode
    with pytest.raises(ValueError):
        r.search("x", mode="bogus")


def test_hybrid_has_both_signals_and_exact_term_match(app):
    hits = app.retriever.search("Form T-12", top_k=3, mode="hybrid")
    assert "T-12" in hits[0].doc.page_content
    assert hits[0].bm25_rank == 1
    assert any(h.dense_rank for h in hits)
    assert hits == sorted(hits, key=lambda h: h.score, reverse=True)


def test_exact_identifier_found_by_bm25_alone(app):
    hit = app.retriever.search("+91-40-5550-0199", top_k=1, mode="bm25")[0]
    assert "5550-0199" in hit.doc.page_content


def test_langchain_retriever_adapter(app):
    docs = app.retriever.as_langchain_retriever(top_k=2).invoke("paternity leave")
    assert len(docs) == 2 and "paternity" in docs[0].page_content.lower()


def test_retrieval_quality_thresholds(app):
    golden = load_golden()
    sc = evaluate_retrieval(app.retriever, golden, top_k=4, mode="hybrid")
    assert sc.n == len(golden)
    assert sc.hit_rate >= 0.95, sc
    assert sc.mrr >= 0.85, sc


def test_hybrid_not_worse_than_dense_on_exact_terms(app):
    exact = [g for g in load_golden() if g["type"] == "exact"]
    hyb = evaluate_retrieval(app.retriever, exact, 3, "hybrid")
    dense = evaluate_retrieval(app.retriever, exact, 3, "dense")
    assert hyb.hit_rate >= dense.hit_rate and hyb.mrr >= dense.mrr - 1e-9


def test_is_relevant_requires_right_source(app):
    item = {"source": "leave_policy.pdf", "evidence": "form t-12"}
    doc = app.retriever.search("Form T-12", top_k=1)[0].doc
    assert not is_relevant(doc, item)


# --------------------------------------------------------------------------- persistence
def test_index_persistence_roundtrip_and_invalidation(settings, tmp_path):
    s = settings.with_(index_dir=tmp_path / "idx")
    r1 = build_retriever(s)
    assert (s.index_dir / "faiss" / "index.faiss").exists()
    r2 = load_or_build(s)  # loads from disk
    q = "How many days of sick leave?"
    assert [h.doc.metadata["chunk_id"] for h in r1.search(q)] == [h.doc.metadata["chunk_id"] for h in r2.search(q)]
    meta = json.loads((s.index_dir / "meta.json").read_text())
    r3 = load_or_build(s.with_(chunk_size=400, chunk_overlap=50))  # settings changed -> rebuild
    assert len(r3.chunks) > len(r1.chunks)
    assert json.loads((s.index_dir / "meta.json").read_text()) != meta


def test_empty_chunks_rejected():
    with pytest.raises(ValueError):
        HybridRetriever([], HashingEmbeddings())


# ------------------------------------------------------------------------------ RAG
CASES = [
    ("How many days of annual leave do I get each year?", "24 days", "leave_policy.pdf"),
    ("Which form is needed for international travel approval?", "Form T-12", "travel_expense_policy.pdf"),
    ("What is the room rent cap per day under the insurance?", "INR 5,000 per day", "health_insurance_policy.pdf"),
    ("What is the monthly work from home allowance?", "INR 2,000", "remote_work_policy.pdf"),
    ("What is the mileage rate if I use my own car for business?", "INR 12 per km", "travel_expense_policy.pdf"),
    ("Can I work from abroad?", "not permitted", "remote_work_policy.pdf"),
    ("Can I claim alcohol on a business trip?", "not reimbursable", "travel_expense_policy.pdf"),
]


@pytest.mark.parametrize("question,expected,source", CASES)
def test_answers_are_grounded_and_cited(app, question, expected, source):
    r = app.ask(question)
    assert r.answered and expected in r.answer
    assert r.sources and r.sources[0].file == source
    assert "[1]" in r.answer or "[2]" in r.answer
    assert r.contexts and r.latency_s >= 0


def test_out_of_scope_questions_are_declined(app):
    declined = [app.ask(q) for q in load_unanswerable()]
    assert all(not r.answered and r.sources == [] for r in declined), [r.answer for r in declined if r.answered]
    assert all("hr-helpdesk@acme-example.com" in r.answer for r in declined)


def test_offline_answer_accuracy_on_golden_set(app):
    """Evidence's key numbers should appear in the answer for most natural questions."""
    import re

    ok = total = 0
    for item in [g for g in load_golden() if g["type"] == "natural"]:
        nums = re.findall(r"\d[\d,.:]*", item["evidence"])
        if not nums:
            continue
        total += 1
        ans = app.ask(item["question"]).answer.replace(" ", "")
        ok += all(n.replace(" ", "") in ans for n in nums[:1])
    assert ok / total >= 0.8, (ok, total)


def test_empty_question_rejected(app):
    with pytest.raises(ValueError):
        app.ask("   ")


def test_llm_failure_falls_back_to_extractive(settings, app):
    class Boom:
        name = "boom"

        def answer(self, q, hits):
            raise RuntimeError("quota")

    from askhr.rag import AskHR

    failing = AskHR(app.retriever, Boom(), settings)
    r = failing.ask("How many days of sick leave do I get?")
    assert r.warning and "RuntimeError" in r.warning
    assert "12 days" in r.answer


def test_gemini_chain_with_fake_llm_parses_citations(settings, app):
    """Exercises prompt | llm | parser and citation filtering without network access."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from askhr.rag import AskHR

    fake = FakeListChatModel(responses=["Employees get 12 days of paid Sick Leave per year [2]."])
    answerer = GeminiAnswerer(settings.with_(llm_provider="gemini"), llm=fake)
    r = AskHR(app.retriever, answerer, settings).ask("How many sick leave days?")
    assert [s.id for s in r.sources] == [2]
    assert r.answerer.startswith("gemini:")


def test_gemini_declined_answer_has_no_sources(settings, app):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from askhr.rag import AskHR

    fake = FakeListChatModel(responses=[NOT_FOUND.format(helpdesk_email=settings.helpdesk_email)])
    r = AskHR(app.retriever, GeminiAnswerer(settings, llm=fake), settings).ask("dress code?")
    assert not r.answered and r.sources == []


def test_prompts():
    for v in ("v1", "v2"):
        p = get_prompt(v)
        assert {"context", "question"} <= set(p.input_variables)
    with pytest.raises(ValueError):
        get_prompt("v9")


def test_extractive_answerer_handles_no_hits():
    assert "couldn't find" in ExtractiveAnswerer().answer("anything", [])


# ------------------------------------------------------------------------ experiments / ragas
def test_experiment_grid_runs(settings):
    from askhr.evaluation import experiments as ex

    df = ex.run_grid(settings, ["hashing"], chunk_sizes=(300,), top_ks=(3,), progress=lambda *_: None)
    assert set(df.retriever) == {"bm25", "dense", "hybrid"} and set(df.chunking) == {"fixed", "recursive"}
    assert {"hit_rate", "mrr", "context_precision", "qtype"} <= set(df.columns)
    assert "Best overall" in ex.summarize(df)


def test_ragas_dataset_dry_run(settings, tmp_path):
    from askhr.evaluation import ragas_eval as rg

    df = rg.run_ragas(settings, limit=3, dry_run=True, out_dir=tmp_path)
    assert list(df.columns) == ["user_input", "retrieved_contexts", "response", "reference"]
    assert len(df) == 3 and all(len(c) > 0 for c in df.retrieved_contexts)
    assert list(tmp_path.glob("ragas_dataset_*.csv"))
    from ragas import EvaluationDataset

    assert len(EvaluationDataset.from_list(df.to_dict("records"))) == 3


def test_ragas_metrics_and_wrappers_importable():
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference, ResponseRelevancy

    assert all([LangchainLLMWrapper, LangchainEmbeddingsWrapper, Faithfulness, ResponseRelevancy,
                LLMContextPrecisionWithoutReference])


def test_cli_ask_json(settings, monkeypatch, capsys):
    monkeypatch.setenv("ASKHR_POLICY_DIR", str(settings.policy_dir))
    monkeypatch.setenv("ASKHR_INDEX_DIR", str(settings.index_dir))
    monkeypatch.setenv("ASKHR_LLM_PROVIDER", "offline")
    monkeypatch.setenv("ASKHR_EMBEDDING_PROVIDER", "hashing")
    from askhr.cli import main

    assert main(["ask", "--json", "How many sick leave days?"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "12 days" in out["answer"]
