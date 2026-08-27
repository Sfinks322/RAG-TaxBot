from __future__ import annotations

import argparse
import json
from pathlib import Path

from .answer import LlamaAnswerer, extractive_answer
from .ingest import DEFAULT_START_URLS, CrawlConfig, FNSCrawler, chunk_document, write_chunks
from .retrieval import HybridRetriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Citation-first RAG assistant for FNS materials")
    sub = parser.add_subparsers(dest="command", required=True)
    crawl = sub.add_parser("crawl", help="Fetch and chunk official FNS pages")
    crawl.add_argument("--output", default="data/processed/chunks.jsonl")
    crawl.add_argument("--max-pages", type=int, default=60)
    crawl.add_argument("--max-depth", type=int, default=2)
    ask = sub.add_parser("ask", help="Answer one question from a chunks JSONL file")
    ask.add_argument("question")
    ask.add_argument("--chunks", default="data/processed/chunks.jsonl")
    ask.add_argument("--model", help="Optional local GGUF model path")
    ask.add_argument("--embedding-model", help="Optional sentence-transformers model for semantic reranking")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "crawl":
        crawler = FNSCrawler(CrawlConfig(max_pages=args.max_pages, max_depth=args.max_depth))
        documents = crawler.crawl(DEFAULT_START_URLS)
        chunks = [chunk for document in documents for chunk in chunk_document(document)]
        output = write_chunks(chunks, args.output)
        print(json.dumps({"documents": len(documents), "chunks": len(chunks), "output": str(output)}, ensure_ascii=False))
        return
    retriever = HybridRetriever.from_jsonl(args.chunks, semantic_model=args.embedding_model)
    results = retriever.search(args.question, top_k=5)
    if args.model:
        answer = LlamaAnswerer(args.model).answer(args.question, results)
    else:
        answer = extractive_answer(args.question, results)
    print(json.dumps(answer.__dict__, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
