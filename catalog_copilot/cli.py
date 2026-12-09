"""Command line entry point.

    python -m catalog_copilot extract --offline
    python -m catalog_copilot index
    python -m catalog_copilot search "noise cancelling headphones" -k 3
    python -m catalog_copilot eval
    python -m catalog_copilot verify
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .config import ROOT, Settings
from .agent import Agent, format_trace, format_usage, get_tool_llm
from .catalog import load_products
from .embed import get_embedder
from .evaluate import format_comparison, format_report, load_queries, run_eval
from .extract import ExtractionError, extract_many, heuristic_extract
from .graph import build_catalog_graph
from .index import build_store
from .llm import LLMError, get_llm
from .mcp_client import http_session, stdio_session
from .mcp_host import MCPToolbox
from .pgstore import PgVectorError, PgVectorIndex
from .retrieve import DenseRetriever, PgVectorRetriever, build_retrievers
from .schemas import Product, RawListing
from .store import VectorStore
from .tools import CatalogTools
from .verify import format_report as format_verify_report, run_checks
from .vision import OfflineCaptioner, caption_products, get_captioner


def _dedupe_ids(products: list[Product]) -> list[Product]:
    seen: dict[str, int] = {}
    for product in products:
        count = seen.get(product.id, 0) + 1
        seen[product.id] = count
        if count > 1:
            product.id = f"{product.id}-{count}"
    return products


def load_listings(path: Path) -> list[RawListing]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [RawListing.model_validate(item) for item in payload]


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def cmd_extract(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    listings = load_listings(Path(args.input))
    if args.limit:
        listings = listings[: args.limit]

    if args.offline or settings.offline:
        print(f"Offline mode: heuristic extractor over {len(listings)} listings")
        products, failures = [], []
        for listing in listings:
            try:
                products.append(heuristic_extract(listing))
            except ExtractionError as exc:
                failures.append((listing.source_id, str(exc)))
    else:
        llm = get_llm(settings)
        print(f"{settings.provider}/{settings.llm_model}: {len(listings)} listings")
        products, failures = asyncio.run(extract_many(listings, llm))

    products = _dedupe_ids(products)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps([p.model_dump(mode="json") for p in products], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nWrote {len(products)} products -> {out}")
    for product in products:
        print(f"  {product.id:<34} {product.category.value:<14} {product.price_usd:>9,.2f}")
    if failures:
        print(f"\n{len(failures)} failed:")
        for source_id, error in failures:
            print(f"  {source_id}: {error}")
        return 1
    return 0


def cmd_caption(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    products = load_products(Path(args.products))
    captioner = get_captioner(settings)
    captioned = asyncio.run(caption_products(products, captioner, ROOT))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps([p.model_dump(mode="json") for p in captioned], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    done = sum(1 for p in captioned if p.visual_description)
    print(f"Captioned {done}/{len(captioned)} with {type(captioner).__name__} -> {out}")
    if isinstance(captioner, OfflineCaptioner):
        print("note: offline captioner echoes the record; add GEMINI_API_KEY for real vision")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    path = Path(args.products)
    if not path.exists():
        fallback = ROOT / "data/processed/products.json"
        if fallback.exists():
            print(f"note: {path.name} not found; indexing uncaptioned {fallback.name}")
            path = fallback
    products = load_products(path)
    embedder = get_embedder(settings)
    index = (
        PgVectorIndex.for_embedder(settings.pgvector_dsn, embedder)
        if args.backend == "pgvector"
        else None
    )
    store = asyncio.run(build_store(products, embedder))
    if index is not None:
        index.replace(store.records)
        print(f"Indexed {len(store)} products in PostgreSQL (dim {embedder.dim}).")
        return 0

    out = Path(args.output)
    store.save(out)
    print(f"Indexed {len(store)} products with {type(embedder).__name__} (dim {embedder.dim}) -> {out}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    embedder = get_embedder(settings)
    if args.backend == "pgvector":
        index = PgVectorIndex.for_embedder(settings.pgvector_dsn, embedder)
        retriever = PgVectorRetriever(index, embedder, index.size())
    else:
        retriever = DenseRetriever(VectorStore.load(Path(args.index)), embedder)
    hits = asyncio.run(
        retriever.search(args.query, k=args.k, category=args.category, max_price=args.max_price)
    )

    if not hits:
        print("No matches.")
        return 0

    for rank, hit in enumerate(hits, start=1):
        meta = hit.record.metadata
        print(f"{rank}. {hit.score:.3f}  {hit.record.id}")
        print(f"   {meta['category']:<14} ${meta['price_usd']:,.2f}  ({meta['source_id']})")
    return 0


def _print_graph_state(state: dict, trace: bool) -> None:
    print(state.get("answer", ""))
    if not trace:
        return
    print("\nGraph state:")
    print(f"route: {state.get('route')} ({state.get('reason', '')})")
    print(f"tools: {', '.join(state.get('tools', [])) or 'none'}")
    print(f"cited: {', '.join(state.get('cited', [])) or 'none'}")
    print(f"reflection: {state.get('reflection') or 'clean'}")
    if state.get("first_reflection"):
        print(f"first reflection: {state['first_reflection']}")
    print(f"repaired: {state.get('repaired', False)}")
    print(format_usage(state.get("usage")))


def _print_agent_run(run, trace: bool) -> None:
    print(run.answer)
    if not trace:
        return
    print("\nTool trace:")
    print(format_trace(run))
    print(f"cited products: {', '.join(run.cited_ids) or 'none'}")
    print(format_usage(run.usage))


async def _ask_over_mcp(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    context = (
        http_session(args.mcp_url)
        if args.mcp_url
        else stdio_session(env={"CATALOG_OFFLINE": "1"}, quiet=True)
    )
    async with context as session:
        tools = await MCPToolbox.connect(session)
        if args.engine == "graph":
            graph = build_catalog_graph(settings, tools, max_steps=args.max_steps)
            state = await graph.ainvoke({"question": args.question})
            _print_graph_state(state, args.trace)
            return 1 if state.get("reflection") else 0

        agent = Agent(get_tool_llm(settings), tools, max_steps=args.max_steps)
        run = await agent.run(args.question)
        _print_agent_run(run, args.trace)
        return 1 if run.truncated else 0


def cmd_ask(args: argparse.Namespace) -> int:
    if args.mcp or args.mcp_url:
        return asyncio.run(_ask_over_mcp(args))

    settings = Settings.from_env()
    products = load_products(Path(args.products))
    embedder = get_embedder(settings)
    store = asyncio.run(build_store(products, embedder))
    retriever = DenseRetriever(store, embedder)
    tools = CatalogTools(retriever, products)

    if args.engine == "graph":
        graph = build_catalog_graph(settings, tools, max_steps=args.max_steps)
        state = asyncio.run(graph.ainvoke({"question": args.question}))
        _print_graph_state(state, args.trace)
        return 1 if state.get("reflection") else 0

    agent = Agent(get_tool_llm(settings), tools, max_steps=args.max_steps)
    run = asyncio.run(agent.run(args.question))
    _print_agent_run(run, args.trace)
    return 1 if run.truncated else 0


def cmd_eval(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    products = load_products(Path(args.products))
    queries = load_queries(Path(args.queries))
    embedder = get_embedder(settings)
    compare_pgvector = args.mode == "compare-pgvector"
    index = (
        PgVectorIndex.for_embedder(settings.pgvector_dsn, embedder, namespace="benchmark")
        if compare_pgvector
        else None
    )
    store = asyncio.run(build_store(products, embedder))
    if index is not None:
        index.replace(store.records)
        retrievers = {
            "dense": DenseRetriever(store, embedder),
            "pgvector": PgVectorRetriever(index, embedder, len(store)),
        }
        modes = ["dense", "pgvector"]
    else:
        retrievers = build_retrievers(store, embedder, store.records)
        modes = ["dense", "bm25", "hybrid"] if args.mode == "all" else [args.mode]
    vectors = None
    if any(m in ("dense", "hybrid") for m in modes):
        # Embed the whole query set once: 58 queries, one batch, one quota hit.
        vectors = asyncio.run(embedder.embed([q.query for q in queries], kind="query"))

    reports = {}
    for mode in modes:
        reports[mode] = asyncio.run(
            run_eval(
                retrievers[mode], queries, k=args.k, vectors=vectors, measure_latency=compare_pgvector
            )
        )
        reports[mode]["embedder"] = type(embedder).__name__
        print(format_report(reports[mode]))
        print()

    if compare_pgvector:
        dense_rows = reports["dense"]["results"]
        postgres_rows = reports["pgvector"]["results"]
        same_order = sum(a["got"] == b["got"] for a, b in zip(dense_rows, postgres_rows, strict=True))
        reports["pgvector"]["same_rank_order_as_dense"] = same_order
        print(f"Identical top-{args.k} rankings: {same_order}/{len(queries)}")
        for mode, report in reports.items():
            print(f"{mode} median search: {report['median_search_ms']:.2f} ms")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = reports if len(reports) > 1 else next(iter(reports.values()))
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if len(reports) > 1 and not compare_pgvector:
        print(format_comparison(reports))
    print(f"\nReport -> {out}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    checks = asyncio.run(
        run_checks(
            Path(args.products),
            include_mcp=not args.skip_mcp,
            include_app=not args.skip_app,
        )
    )
    print(format_verify_report(checks))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            [
                {
                    "name": check.name,
                    "ok": check.ok,
                    "detail": check.detail,
                    "seconds": round(check.seconds, 4),
                }
                for check in checks
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Report -> {out}")
    return 0 if all(check.ok for check in checks) else 1


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="catalog", description="Catalog Copilot")
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract", help="Turn raw listings into validated products")
    extract.add_argument("--input", default=str(ROOT / "data/raw/products.json"))
    extract.add_argument("--output", default=str(ROOT / "data/processed/products.json"))
    extract.add_argument("--offline", action="store_true", help="Skip the API, use the heuristic stub")
    extract.add_argument("--limit", type=int, default=None)
    extract.set_defaults(func=cmd_extract)

    caption = sub.add_parser("caption", help="Describe product images for the multimodal index")
    caption.add_argument("--products", default=str(ROOT / "data/processed/products.json"))
    caption.add_argument("--output", default=str(ROOT / "data/processed/products_captioned.json"))
    caption.set_defaults(func=cmd_caption)

    index = sub.add_parser("index", help="Embed the processed products into a vector store")
    index.add_argument("--products", default=str(ROOT / "data/processed/products_captioned.json"))
    index.add_argument("--output", default=str(ROOT / "data/index/store.json"))
    index.add_argument("--backend", choices=["memory", "pgvector"], default="memory")
    index.set_defaults(func=cmd_index)

    search = sub.add_parser("search", help="Semantic search over the index")
    search.add_argument("query")
    search.add_argument("--index", default=str(ROOT / "data/index/store.json"))
    search.add_argument("--backend", choices=["memory", "pgvector"], default="memory")
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--category", default=None)
    search.add_argument("--max-price", type=float, default=None, dest="max_price")
    search.set_defaults(func=cmd_search)

    ask = sub.add_parser("ask", help="Ask the tool-calling agent a shopping question")
    ask.add_argument("question")
    ask.add_argument("--products", default=str(ROOT / "data/processed/products.json"))
    ask.add_argument("--max-steps", type=int, default=6, dest="max_steps")
    ask.add_argument(
        "--engine",
        choices=["agent", "graph"],
        default="agent",
        help="agent: one loop with all tools; graph: router + specialists + reflection",
    )
    ask.add_argument("--trace", action="store_true", help="Print every tool call and its result")
    ask.add_argument(
        "--mcp",
        action="store_true",
        help="Discover tools from a local MCP stdio server instead of using them in-process",
    )
    ask.add_argument(
        "--mcp-url",
        default=None,
        help="Discover tools from an MCP Streamable HTTP endpoint",
    )
    ask.set_defaults(func=cmd_ask)

    ev = sub.add_parser("eval", help="Score retrieval against the labelled query set")
    ev.add_argument("--products", default=str(ROOT / "data/processed/products.json"))
    ev.add_argument("--queries", default=str(ROOT / "data/eval/queries.json"))
    ev.add_argument("--output", default=str(ROOT / "data/processed/eval.json"))
    ev.add_argument("-k", type=int, default=5)
    ev.add_argument(
        "--mode",
        choices=["all", "dense", "bm25", "hybrid", "compare-pgvector"],
        default="all",
        help="Use compare-pgvector to measure Python and PostgreSQL cosine search side by side",
    )
    ev.set_defaults(func=cmd_eval)

    verify = sub.add_parser(
        "verify", help="Run offline end-to-end checks (no API key or model)"
    )
    verify.add_argument(
        "--products", default=str(ROOT / "data/reference/products.json")
    )
    verify.add_argument(
        "--output", default=str(ROOT / "data/processed/integration_report.json")
    )
    verify.add_argument(
        "--skip-mcp",
        action="store_true",
        dest="skip_mcp",
        help="Skip the stdio client check",
    )
    verify.add_argument(
        "--skip-app",
        action="store_true",
        dest="skip_app",
        help="Skip building the Gradio app",
    )
    verify.set_defaults(func=cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (LLMError, ExtractionError, PgVectorError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
