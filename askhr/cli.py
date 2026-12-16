"""Command line interface:  python -m askhr <command>"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .settings import ROOT, Settings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="askhr", description="AskHR - HR policy assistant (hybrid RAG)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ingest", help="(re)build the BM25 + FAISS index from data/policies/*.pdf")

    a = sub.add_parser("ask", help="ask a question")
    a.add_argument("question")
    a.add_argument("--mode", choices=["hybrid", "bm25", "dense"])
    a.add_argument("--top-k", type=int)
    a.add_argument("--json", action="store_true")

    e = sub.add_parser("experiments", help="compare chunking / embeddings / retrievers (label-based metrics)")
    e.add_argument("--embeddings", default="hashing,hashing-word,hashing-char")
    e.add_argument("--chunk-sizes", default="300,600,1000")
    e.add_argument("--top-ks", default="1,3,5")

    r = sub.add_parser("ragas", help="RAGAS evaluation (faithfulness, relevancy, context precision)")
    r.add_argument("--prompt", choices=["v1", "v2"])
    r.add_argument("--limit", type=int)
    r.add_argument("--dry-run", action="store_true", help="only build the RAGAS dataset (no LLM judge)")

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    settings = Settings.from_env()

    if args.cmd == "ingest":
        from .indexing import build_retriever

        ret = build_retriever(settings)
        print(f"Indexed {len(ret.chunks)} chunks into {settings.index_dir}")
        return 0

    if args.cmd == "ask":
        from .rag import AskHR

        ov = {k: v for k, v in {"top_k": args.top_k, "retrieval_mode": args.mode}.items() if v}
        app = AskHR.from_settings(settings.with_(**ov))
        resp = app.ask(args.question)
        if args.json:
            print(json.dumps(resp.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"\n{resp.answer}\n")
            for s in resp.sources:
                print(f"  [{s.id}] {s.file}, page {s.page}")
            print(f"\n({resp.answerer}, {resp.latency_s}s)")
            if resp.warning:
                print("warning:", resp.warning)
        return 0

    if args.cmd == "experiments":
        from .evaluation import experiments as ex

        df = ex.run_grid(
            settings,
            [x for x in args.embeddings.split(",") if x],
            chunk_sizes=[int(x) for x in args.chunk_sizes.split(",")],
            top_ks=[int(x) for x in args.top_ks.split(",")],
        )
        print(ex.summarize(df))
        print("\nSaved:", ex.save(df, ROOT / "eval" / "results"))
        return 0

    if args.cmd == "ragas":
        from .evaluation import ragas_eval as rg

        if args.prompt:
            settings = settings.with_(prompt_version=args.prompt)
        if not args.dry_run and not settings.uses_gemini:
            print("RAGAS needs a Gemini key: set GOOGLE_API_KEY (or use --dry-run).", file=sys.stderr)
            return 2
        df = rg.run_ragas(settings, limit=args.limit, dry_run=args.dry_run)
        print(f"Dataset rows: {len(df)}" if args.dry_run else rg.summarize(df))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
