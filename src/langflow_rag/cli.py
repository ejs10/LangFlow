"""Command-line interface: ``langflow ingest | query | chat | info``.

Thin presentation layer over :class:`RAGPipeline`. All behavior is configured via environment
variables / ``.env`` (see :class:`Settings`); flags cover only per-invocation choices.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import Settings
from .memory import ConversationMemory
from .pipeline import RAGPipeline


def _build_pipeline() -> RAGPipeline:
    return RAGPipeline(Settings())


def _cmd_ingest(args: argparse.Namespace) -> int:
    pipeline = _build_pipeline()
    target = Path(args.path)
    if not target.exists():
        print(f"error: path not found: {target}", file=sys.stderr)
        return 1
    if target.is_dir():
        count = pipeline.ingest_directory(target, pattern=args.pattern)
    else:
        count = pipeline.ingest_path(target)
    pipeline.persist()
    print(f"Ingested {count} chunks. Store now holds {len(pipeline.store)} chunks "
          f"across {len(pipeline.store.sources)} source(s).")
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    pipeline = _build_pipeline()
    if len(pipeline.store) == 0:
        print("Store is empty — run `langflow ingest <path>` first.", file=sys.stderr)
        return 1

    result = pipeline.query(args.question, source=args.source, generate=not args.no_generate)

    if result.answer is not None:
        ans = result.answer
        print(f"\nAnswer ({ans.confidence} confidence, used_context={ans.used_context}):\n")
        print(ans.answer)
        if ans.citations:
            print("\nCitations:")
            for c in ans.citations:
                print(f"  - {c.source_id}: \"{c.quote}\"")
    else:
        print("\n(generation disabled — showing retrieved context)\n")

    print("\nRetrieved context:")
    for chunk in result.chunks:
        preview = chunk.text[:160].replace("\n", " ")
        print(f"  [{chunk.source_id}] score={chunk.score:.3f}  {preview}...")
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    pipeline = _build_pipeline()
    if not pipeline.client.available:
        print("Chat requires ANTHROPIC_API_KEY to be set.", file=sys.stderr)
        return 1
    memory = ConversationMemory(max_tokens=pipeline.settings.max_history_tokens)
    print("Chatting with your knowledge base. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        print("bot> ", end="", flush=True)
        for delta in pipeline.stream_chat(question, memory):
            print(delta, end="", flush=True)
        print("\n")
    return 0


def _cmd_info(_: argparse.Namespace) -> int:
    settings = Settings()
    pipeline = RAGPipeline(settings)
    print("LangFlow RAG configuration:")
    for key, value in settings.redacted().items():
        print(f"  {key}: {value}")
    print(f"\nStore: {len(pipeline.store)} chunks across "
          f"{len(pipeline.store.sources)} source(s).")
    print(f"Generation available: {pipeline.client.available}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="langflow", description="LangFlow RAG over Claude.")
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="ingest a text file or directory")
    p_ingest.add_argument("path", help="file or directory to ingest")
    p_ingest.add_argument("--pattern", default="*.txt", help="glob for directory ingest")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_query = sub.add_parser("query", help="ask a one-shot question")
    p_query.add_argument("question", help="the question to answer")
    p_query.add_argument("--source", help="restrict retrieval to a single source file")
    p_query.add_argument("--no-generate", action="store_true", help="retrieval only")
    p_query.set_defaults(func=_cmd_query)

    p_chat = sub.add_parser("chat", help="interactive streaming chat")
    p_chat.set_defaults(func=_cmd_chat)

    p_info = sub.add_parser("info", help="show config and store status")
    p_info.set_defaults(func=_cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
