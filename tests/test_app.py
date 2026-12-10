"""Exercise the mounted Gradio Ask routes without spending model quota."""

import asyncio
import json
from contextlib import asynccontextmanager

import gradio as gr
import httpx
import pytest
from fastapi import FastAPI

from catalog_copilot import app
from catalog_copilot.agent import AssistantTurn, ScriptedToolLLM, ToolCall
from catalog_copilot.catalog import load_products
from catalog_copilot.config import ROOT, Settings
from catalog_copilot.embed import get_embedder
from catalog_copilot.store import VectorStore, product_record


QUESTION = "Compare the Sony WH-1000XM5 with the Bose QuietComfort SE for commuting."


class WaitingAgent:
    def __init__(self):
        self.started = asyncio.Event()
        self.finish = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def turn(self, **kwargs):
        self.started.set()
        try:
            await self.finish.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        return AssistantTurn(text="Finished normally.")

    async def ainvoke(self, _state):
        turn = await self.turn()
        return {"answer": turn.text}


@asynccontextmanager
async def browser_client(monkeypatch, llm):
    monkeypatch.setattr(app, "get_tool_llm", lambda _: llm)
    monkeypatch.setattr(app, "build_catalog_graph", lambda *_args, **_kwargs: llm)
    settings = Settings(offline=True)
    products = load_products(ROOT / "data/reference/products.json")
    store = VectorStore([product_record(product) for product in products])
    demo = app.build_app(store, get_embedder(settings), settings, products)
    ask_events = [event for event in demo.config["dependencies"] if event["api_name"] in {"ask", "ask_1"}]
    assert len(ask_events) == 2
    for event in ask_events:
        assert event["queue"] is True
        assert demo.fns[event["id"]].tracks_progress
        assert demo.fns[event["id"]].concurrency_limit is None
    mounted = gr.mount_gradio_app(FastAPI(), demo, path="/")
    transport = httpx.ASGITransport(app=mounted)
    async with mounted.router.lifespan_context(mounted), httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        yield client


async def ask(client, api_name="ask", engine="agent"):
    response = await client.post(f"/gradio_api/run/{api_name}", json={"data": [QUESTION, engine]})
    assert response.status_code == 200, response.text
    return response.json()["data"]


@pytest.mark.parametrize("engine", ["agent", "graph"])
async def test_timed_out_agent_returns_real_catalogue_matches(monkeypatch, engine):
    llm = WaitingAgent()
    monkeypatch.setattr(app, "ASK_TIMEOUT_SECONDS", 0.02)
    async with browser_client(monkeypatch, llm) as client:
        answer, trace = await ask(client, engine=engine)

    assert llm.cancelled.is_set()
    assert "timed out" in answer
    assert "Sony WH-1000XM5" in answer and "Bose QuietComfort SE" in answer
    assert "catalogue keyword search (BM25)" in trace


async def test_click_and_enter_share_capacity_without_queueing(monkeypatch):
    llm = WaitingAgent()
    async with browser_client(monkeypatch, llm) as client:
        first = asyncio.create_task(ask(client))
        try:
            await asyncio.wait_for(llm.started.wait(), timeout=1)
            answer, trace = await asyncio.wait_for(ask(client, "ask_1"), timeout=1)
            assert "agent is busy" in answer
            assert "catalogue keyword search" in trace
        finally:
            llm.finish.set()
            completed, _ = await first
    assert completed == "Finished normally."


async def test_normal_answer_keeps_the_tool_trace(monkeypatch):
    updates = []
    monkeypatch.setattr(gr.Progress, "__call__", lambda _tracker, _progress, desc: updates.append(desc))
    llm = ScriptedToolLLM([
        AssistantTurn(tool_calls=[ToolCall("get_product", {"product_id": "sony-wh-1000xm5"})]),
        AssistantTurn(text="Sony WH-1000XM5 costs $349.99."),
    ])
    async with browser_client(monkeypatch, llm) as client:
        answer, trace = await ask(client)

    assert answer == "Sony WH-1000XM5 costs $349.99."
    assert "get_product" in trace
    assert "sony-wh-1000xm5" in trace
    assert updates == [
        "Asking Gemini…",
        "Looking up product details…",
        "Gemini is reviewing catalogue results…",
    ]


async def test_browser_receives_progress_before_the_answer(monkeypatch):
    llm = WaitingAgent()
    monkeypatch.setattr(app, "ASK_TIMEOUT_SECONDS", 1)
    async with browser_client(monkeypatch, llm) as client:
        config = (await client.get("/config")).json()
        event = next(item for item in config["dependencies"] if item["api_name"] == "ask")
        session = "live-status-test"
        joined = await client.post("/gradio_api/queue/join", json={
            "fn_index": event["id"], "session_hash": session, "data": [QUESTION, "agent"],
        })
        assert joined.status_code == 200, joined.text
        response = await asyncio.wait_for(
            client.get("/gradio_api/queue/data", params={"session_hash": session}), timeout=5
        )

    messages = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    completed = next(index for index, message in enumerate(messages) if message["msg"] == "process_completed")
    assert any(
        item.get("desc") == "Asking Gemini…"
        for message in messages[:completed] if message["msg"] == "progress"
        for item in message["progress_data"]
    )
    assert "timed out" in messages[completed]["output"]["data"][0]
