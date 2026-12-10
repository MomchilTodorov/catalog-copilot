"""Gradio UI.

Deliberately thin: all the intelligence is in `store`, `retrieve`, `tools` and
`agent`. The UI's job is to show the two ways to use the catalogue -- direct
search, and an agent that decides which tools to call.

    python -m catalog_copilot.app
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path
from time import perf_counter

import gradio as gr
import httpx

from .agent import Agent, format_trace, format_usage, get_tool_llm, progress_reporter
from .catalog import load_products
from .config import ROOT, RateLimits, Settings
from .embed import Embedder, get_embedder
from .graph import build_catalog_graph
from .index import build_store
from .pgstore import PgVectorError, PgVectorIndex
from .ratelimit import RateLimiter, client_ip
from .retrieve import BM25Retriever, DenseRetriever, PgVectorRetriever, Retriever
from .schemas import Product
from .store import VectorStore
from .tools import CatalogTools


ASK_TIMEOUT_SECONDS = 10
logger = logging.getLogger(__name__)


def _gallery(hits) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for hit in hits:
        image = hit.record.metadata.get("image")
        if not image:
            continue
        path = ROOT / image
        if path.exists():
            items.append((str(path), f"{hit.record.metadata['name']}  ({hit.score:.2f})"))
    return items


def _details(hits) -> str:
    if not hits:
        return "No matches. Try a broader query."
    lines = []
    for rank, hit in enumerate(hits, start=1):
        meta = hit.record.metadata
        lines.append(
            f"**{rank}. {meta['name']}**  \n"
            f"`{meta['category']}` · ${meta['price_usd']:,.2f} · score **{hit.score:.3f}**  \n"
            f"<sub>source {meta['source_id']}</sub>"
        )
    return "\n\n".join(lines)


def build_app(
    store: VectorStore,
    embedder: Embedder,
    settings: Settings,
    products: list[Product],
    limiter: RateLimiter | None = None,
    *,
    retriever: Retriever | None = None,
) -> gr.Blocks:
    categories = sorted({r.metadata["category"] for r in store._records})
    limiter = limiter or RateLimiter(RateLimits.from_env())
    retriever = retriever or DenseRetriever(store, embedder)
    keyword_tools = CatalogTools(BM25Retriever(store.records), products) if len(store) else None
    agent_slot = asyncio.Semaphore(1)
    active_session: str | None = None
    agent_status = ""

    async def search(
        query: str,
        k: int,
        category: str,
        max_price: float | None,
        request: gr.Request,
    ):
        if not query or not query.strip():
            return [], "Type a query first."
        decision = limiter.check(client_ip(request), "search")
        if not decision.allowed:
            return [], decision.message
        hits = await retriever.search(
            query,
            k=int(k),
            category=None if category in (None, "all") else category,
            max_price=max_price or None,
        )
        return _gallery(hits), _details(hits)

    agent: Agent | None = None
    graph = None
    agent_error = ""
    try:
        tools = CatalogTools(retriever, products)
        agent = Agent(get_tool_llm(settings), tools, max_steps=6)
        graph = build_catalog_graph(settings, tools, max_steps=6)
    except Exception as exc:  # a missing key must not take the whole UI down
        agent_error = f"The agent needs a Gemini key: {exc}"

    async def catalogue_fallback(question: str, reason: str) -> tuple[str, str]:
        if keyword_tools is None:
            return reason, reason
        result = await keyword_tools.search_catalog(question, k=3)
        matches = result.get("results", [])
        trace = f"{reason}\nFallback: catalogue keyword search (BM25)."
        if not matches:
            return f"{reason} Try searching for a product name.", trace
        rows = [
            f"- **{item['name']}** (${item['price_usd']:,.2f}) — {item['summary']}"
            for item in matches
        ]
        trace += "\nMatched products: " + ", ".join(item["id"] for item in matches)
        return f"{reason} Here are keyword matches from the catalogue.\n\n" + "\n".join(rows), trace

    async def run_agent(agent: Agent, question: str, engine: str) -> tuple[str, str]:
        if engine == "graph" and graph is not None:
            state = await graph.ainvoke({"question": question})
            answer = state.get("answer", "")
            if state.get("reflection"):
                answer += f"\n\n_(reflection: {state['reflection']})_"
            trace = (
                f"route: {state.get('route')} ({state.get('reason', '')})\n"
                f"tools: {', '.join(state.get('tools', [])) or 'none'}\n"
                f"cited: {', '.join(state.get('cited', [])) or 'none'}\n"
                f"reflection: {state.get('reflection') or 'clean'}\n"
                + (
                    f"first reflection: {state['first_reflection']}\n"
                    if state.get("first_reflection")
                    else ""
                )
                + f"repaired: {state.get('repaired', False)}\n"
                + format_usage(state.get("usage"))
            )
            return answer, trace

        run = await agent.run(question)
        answer = run.answer
        if run.truncated:
            answer += "\n\n_(stopped at the step limit)_"
        trace = format_trace(run)
        if run.cited_ids:
            trace += "\n\ncited: " + ", ".join(run.cited_ids)
        trace += "\n" + format_usage(run.usage)
        return answer, trace

    async def ask(question: str, engine: str, request: gr.Request):
        nonlocal active_session, agent_status
        if agent is None:
            return agent_error, ""
        if not question or not question.strip():
            return "Type a question first.", ""
        decision = limiter.check(client_ip(request), "ask")
        if not decision.allowed:
            return decision.message, ""
        if agent_slot.locked():
            return await catalogue_fallback(question, "The agent is busy.")

        # Keep one model run in flight without making other requests wait for it.
        async with agent_slot:
            started = perf_counter()
            active_session = request.session_hash
            agent_status = "Starting the agent…"

            def update_status(message: str) -> None:
                nonlocal agent_status
                agent_status = message

            token = progress_reporter.set(update_status)
            try:
                async with asyncio.timeout(ASK_TIMEOUT_SECONDS):
                    return await run_agent(agent, question, engine)
            except TimeoutError:
                reason = f"The agent timed out after {ASK_TIMEOUT_SECONDS} seconds."
            except (httpx.HTTPError, RuntimeError) as exc:
                reason = "The agent could not complete the request."
                logger.warning("Catalogue agent error: %s", type(exc).__name__)
            finally:
                progress_reporter.reset(token)
                active_session = None
            logger.warning("Catalogue agent stopped after %.2fs: %s", perf_counter() - started, reason)
        return await catalogue_fallback(question, reason)

    async def start_status():
        return "Starting the agent…", gr.update(active=True)

    async def read_status(request: gr.Request):
        if active_session is not None and request.session_hash == active_session:
            return agent_status
        return gr.skip()

    async def stop_status():
        return "", gr.update(active=False)

    mode = (
        "offline (hashing embeddings)"
        if settings.offline or not settings.api_key
        else f"Gemini ({settings.llm_model})"
    )

    with gr.Blocks(title="Catalog Copilot") as demo:
        gr.Markdown(
            "## Catalog Copilot\n"
            "A 103-product catalogue with semantic search and a tool-calling agent. "
            f"Embeddings: **{mode}** · indexed products: **{len(store)}**\n\n"
            f"<sub>Public demo limits: **{limiter.limits.ask_per_ip_hour or 'unlimited'}** "
            f"agent questions and **{limiter.limits.search_per_ip_hour or 'unlimited'}** "
            "searches per hour per visitor, plus a shared daily budget.</sub>"
        )
        with gr.Tabs():
            with gr.Tab("Search"):
                query = gr.Textbox(
                    label="What are you looking for?",
                    placeholder="noise cancelling headphones for flights under 400",
                    autofocus=True,
                )
                with gr.Row():
                    k = gr.Slider(1, 10, value=5, step=1, label="Results")
                    category = gr.Dropdown(["all", *categories], value="all", label="Category")
                    max_price = gr.Number(value=None, label="Max price (USD)", minimum=0)

                button = gr.Button("Search", variant="primary")
                gallery = gr.Gallery(label="Matches", columns=3, height="auto")
                details = gr.Markdown()

                button.click(search, [query, k, category, max_price], [gallery, details])
                query.submit(search, [query, k, category, max_price], [gallery, details])

            with gr.Tab("Agent"):
                gr.Markdown(
                    "The agent chooses among `search_catalog`, `get_product`, "
                    "`compare_products` and `list_categories`. Every claim must come "
                    "from a tool result; the trace shows what it actually called."
                )
                question = gr.Textbox(
                    label="Ask for a recommendation",
                    placeholder="Compare the Sony WH-1000XM5 with the Bose QuietComfort SE for commuting",
                )
                engine = gr.Radio(
                    ["agent", "graph"],
                    value="agent",
                    label="Engine (graph = router + specialists + reflection)",
                )
                ask_button = gr.Button("Ask", variant="primary")
                status = gr.Markdown()
                status_timer = gr.Timer(0.6, active=False)
                answer = gr.Markdown()
                trace = gr.Textbox(label="Tool trace", lines=12, interactive=False)

                # Short status polls work even if the host stalls Gradio's event stream.
                status_timer.tick(
                    read_status, outputs=status, api_name="agent_status",
                    queue=False, show_progress="hidden", api_visibility="undocumented",
                )
                for trigger, api_name in ((ask_button.click, "ask"), (question.submit, "ask_1")):
                    start = trigger(
                        start_status, outputs=[status, status_timer], queue=False,
                        show_progress="hidden", api_visibility="private",
                    )
                    run = start.then(
                        ask, [question, engine], [answer, trace], api_name=api_name,
                        queue=False, show_progress_on=answer,
                    )
                    run.then(
                        stop_status, outputs=[status, status_timer], queue=False,
                        show_progress="hidden", api_visibility="private",
                    )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(prog="catalog-app")
    parser.add_argument(
        "--products",
        default=str(ROOT / "data/processed/products.json"),
        help="Processed products; falls back to data/reference/products.json",
    )
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument(
        "--host",
        default=None,
        help="Bind address; defaults to CATALOG_HOST, GRADIO_SERVER_NAME, then 127.0.0.1",
    )
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--backend", choices=["memory", "pgvector"], default="memory")
    args = parser.parse_args()

    settings = Settings.from_env()
    path = Path(args.products)
    if not path.exists():
        path = ROOT / "data/reference/products.json"
    products = load_products(path)
    embedder = get_embedder(settings)
    store = asyncio.run(build_store(products, embedder))
    retriever = None
    if args.backend == "pgvector":
        try:
            index = PgVectorIndex.for_embedder(settings.pgvector_dsn, embedder)
            index.replace(store.records)
            retriever = PgVectorRetriever(index, embedder, len(store))
        except PgVectorError as exc:
            parser.exit(2, f"error: {exc}\n")

    host = (
        args.host
        or os.environ.get("CATALOG_HOST")
        or os.environ.get("GRADIO_SERVER_NAME")
        or "127.0.0.1"
    )
    port = (
        args.port
        or int(os.environ.get("PORT", "0"))
        or int(os.environ.get("GRADIO_SERVER_PORT", "0"))
        or 7860
    )
    auth = os.environ.get("CATALOG_APP_AUTH", "")
    auth_pair = tuple(auth.split(":", 1)) if ":" in auth else None

    build_app(store, embedder, settings, products, retriever=retriever).launch(
        server_name=host,
        server_port=port,
        share=args.share,
        auth=auth_pair,
    )


if __name__ == "__main__":
    main()
