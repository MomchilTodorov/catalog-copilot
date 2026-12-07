# Curriculum map: IBM RAG and Agentic AI Professional Certificate

Crawled 2026-12-03 from the ten public course pages. This is the plan of record
for Catalog Copilot: it maps every official module to a build milestone, records
what we deliberately skip, and defines how each milestone is verified.

## 1. What the certificate actually contains

- **10 courses, 30 modules, 101 nominal hours.**
- The landing page advertises "8 weeks at 3 hours a week" (24 h). The module
  hours add up to 101 h, and that excludes the readings. Treat 60-80 h as a
  realistic part-time pace for the certificate as taught.
- The capstone is a **restaurant recommender**: restaurant descriptions, review
  images, recipes. We build the same pipeline for a **product catalog**. The
  skills are identical; only the corpus differs. That also means the official
  lab data is not usable without enrolling, so ours is synthetic.

### Inventory

| # | Course | Modules | Hours |
|---|--------|---------|-------|
| 1 | Develop Generative AI Applications: Get Started | 3 | 10 |
| 2 | Build RAG Applications: Get Started | 3 | 6 |
| 3 | Vector Databases for RAG: An Introduction | 2 | 9 |
| 4 | Advanced RAG with Vector Databases and Retrievers | 2 | 8 |
| 5 | Build Multimodal Generative AI Applications | 3 | 8 |
| 6 | Fundamentals of Building AI Agents | 3 | 12 |
| 7 | Agentic AI with LangChain and LangGraph | 3 | 12 |
| 8 | Agentic AI with LangGraph, CrewAI, AutoGen and BeeAI | 3 | 13 |
| 9 | Build AI Agents using MCP | 3 | 9 |
| 10 | RAG and Agentic AI Capstone Project | 5 | 14 |

### Module-level detail

**1. Develop Generative AI Applications: Get Started (10 h)**
1. Foundations of Generative AI and Prompt Engineering (4 h)
2. Introduction to LangChain in GenAI Applications (3 h)
3. Build a Generative AI Application with LangChain (3 h)
   - Flask app, `JsonOutputParser`, model comparison.

**2. Build RAG Applications: Get Started (6 h)**
1. Introduction to RAG (2 h)
2. Build Apps with RAG (2 h) - Gradio interface
3. Build RAG Apps with LlamaIndex (2 h) - chunking, retrievers, comparison with LangChain

**3. Vector Databases for RAG: An Introduction (9 h)**
1. Introduction to Vector Databases and ChromaDB (4 h)
2. Vector Databases for Recommendation Systems and RAG (5 h)
   - Similarity search, CRUD on collections, a food search recommender.

**4. Advanced RAG with Vector Databases and Retrievers (8 h)**
1. Advanced Retrievers for RAG (4 h)
   - Multi-query, self-querying, parent-document, vector-store retrievers.
2. Build a Comprehensive RAG Application (4 h)
   - FAISS, HNSW, semantic search, LangChain + FAISS + Gradio.

**5. Build Multimodal Generative AI Applications (8 h)**
1. Foundations of Multimodal AI (3 h) - text and speech
2. Integrating Visual and Video Modalities (2 h) - captioning, text-to-image, Sora
3. Advanced Multimodal Applications (3 h) - cross-modal retrieval, multimodal QA

**6. Fundamentals of Building AI Agents (12 h)**
1. Foundations of Tool Calling and Chaining (3 h)
2. LCEL and Manual Tool Calling in LangChain (5 h)
3. Using Built-in Agents in LangChain (4 h) - DataFrame and SQL agents

**7. Agentic AI with LangChain and LangGraph (12 h)**
1. Introduction to LangGraph (4 h) - nodes, edges, shared state
2. Build Self-Improving Agents with LangGraph (5 h) - Reflection, Reflexion, ReAct
3. Multi-Agent Systems and Agentic RAG with LangGraph (3 h)

**8. Agentic AI with LangGraph, CrewAI, AutoGen and BeeAI (13 h)**
1. Agentic Frameworks and LangGraph Design Patterns (3 h)
2. CrewAI Fundamentals and Advanced Applications (5 h)
3. Alternative Agentic Frameworks: BeeAI and AG2 / AutoGen (5 h)

**9. Build AI Agents using MCP (9 h)**
1. Getting Started with MCP (3 h) - architecture, clients, servers, transports
2. MCP Server (2 h) - tools, resources, prompts, RAG over MCP
3. MCP Hosts and Clients (4 h) - lifecycle, pooling, sampling, roots

**10. RAG and Agentic AI Capstone Project (14 h)**
1. Build a Structured Generative AI Application (4 h)
2. Design a Multimodal RAG System (3 h)
3. Combine Agents into a Multi-Agent System (3 h)
4. Integrate Agents, RAG, and Tools with MCP (3 h)
5. Final Project and Course Wrap-Up (1 h)

## 2. The eleven concepts that actually transfer

The 30 modules are mostly the same handful of ideas applied to a new library.
Ranked by how much they change your capability:

| # | Concept | Taught in | Where we build it |
|---|---------|-----------|-------------------|
| 1 | Structured output as a contract (schema + validation) | 1.1, 1.3, 10.1 | M1 |
| 2 | Prompt design with measurable effect (few-shot, CoT, templates) | 1.1, 1.3 | M1 |
| 3 | Chunking, embeddings, similarity search | 2.1, 3.1 | M2 |
| 4 | Retrieval evaluation before optimisation | not taught | M2 |
| 5 | Vector DB mechanics (Chroma CRUD, FAISS, HNSW) | 3.1, 4.2 | M2, M4 |
| 6 | Advanced retrieval (multi-query, self-query, parent, rerank) | 4.1 | M4 |
| 7 | Multimodal indexing and late fusion | 5.3, 10.2 | M3 |
| 8 | Tool calling and agent loops | 6.1, 6.2 | M5 |
| 9 | Stateful orchestration (LangGraph), reflection, routing | 7.1, 7.2 | M6 |
| 10 | Multi-agent role design and framework trade-offs | 7.3, 8.1-8.3, 10.3 | M6, M7 |
| 11 | MCP: tools/resources/prompts over stdio and HTTP, sampling, roots | 9.1-9.3, 10.4 | M8 |

Everything else in the certificate is a tour of a specific vendor tool. Useful
to recognise, cheap to learn later.

## 3. Milestone plan v2

Each milestone has a build deliverable **and** a verification artifact. The
verification is the substitute for the course's graded labs and quizzes: if the
number is not written down, the milestone is not done.

| # | Milestone | Official modules | Verify with | Est. |
|---|-----------|------------------|-------------|------|
| 0 | Repo, config, test harness | - | `pytest` green | done |
| 1 | Structured extraction | 1.1-1.3, 10.1 | >= 90% valid records, 0 invented specs; 3 prompt variants compared | done (v1) |
| 1b | LangChain port + prompt study | 1.1-1.3 | credited: course 1 completed by the learner | done |
| 2 | Retrieval baseline | 2.1-2.3, 3.1-3.2 | Recall@5 on 20 labelled queries, recorded as `baseline.json` | done |
| 3 | Multimodal + UI | 5.1-5.3, 2.2, 10.2 | Image captions in the index; eval improves or a written reason why not | done |
| 4 | Retrieval quality | 4.1-4.2 | Recall@5 vs baseline, latency and cost table | done |
| 5 | Tool calling | 6.1-6.2 (+6.3 optional) | 10/10 tool-use tasks pass; failure taxonomy written | done |
| 6 | LangGraph orchestration | 7.1-7.3 | 4-route graph; grounding measured against the single agent | done |
| 7 | Framework comparison | 8.1-8.3, 10.3 | CrewAI rebuild of M6; LOC/quality/latency comparison | done |
| 8 | MCP | 9.1-9.3, 10.4 | Server + client over stdio and HTTP; permission-denied path tested | done |
| 9 | Integration | 10.3, 10.5 | End-to-end demo + eval report + README | done |
| 10 | Optional backlog + deploy | - | token medians, hard task set, MCP host, human protocol, live URL | done (human ratings pending) |

Compressed total: **~35-40 h**, against 101 h as taught. The saving comes from
dropping lectures, not from skipping the work.

### M1b - what the first course adds that we skipped

Our M1 used raw `httpx` and pydantic, which teaches the mechanism but not the
framework the course is built around. The port exercise is deliberately small:

- `ChatPromptTemplate` with a system + human message
- `JsonOutputParser(pydantic_object=Product)`
- `model.with_structured_output(Product)` as the modern alternative
- Run the same 16 listings through zero-shot, few-shot, and few-shot + explicit
  category list; record validity rate for each.

That last line is the actual lesson of course 1: prompt engineering is an
experiment, not a writing style.

### M2 - the part the certificate does not teach

The courses show you how to build a retriever. They do not show you how to tell
whether it is any good. We add, before any tuning:

- 20 queries with known-correct products (held out from the index build)
- Recall@5 and MRR, plus a failure list ("what did it return instead?")
- `baseline.json` committed, so every later change has something to beat

This is the single highest-value deviation from the syllabus.

## 4. Deliberate exclusions

| Skipped | Why | Cost to add later |
|---------|-----|-------------------|
| IBM watsonx.ai, Granite models | Vendor-specific; the API shape is the same as Gemini | ~2 h |
| BeeAI | Niche, IBM-internal ecosystem | ~3 h |
| GPT Image / Sora generation | Generation, not retrieval; the capstone only embeds images | ~2 h |
| Flask app | Gradio covers the UI requirement with less code | ~2 h |
| DataFrame / SQL agents (6.3) | Nice demo, not core to the capstone; the tool surface stays catalogue-specific (search, detail, compare, categories) | ~2 h |
| 176 graded quiz items | They test recall, not build skill | n/a |

LlamaIndex is **not** skipped: it appears in course 2 and is a real hiring
signal, so M2 includes a short port of the retriever to LlamaIndex.

## 5. Differences from the official capstone

| Official | Ours | Consequence |
|----------|------|-------------|
| Restaurant descriptions + review images | Product listings + product cards | Same schema-extraction, same multimodal index |
| CLI browser for restaurants (10.1) | `python -m catalog_copilot` subcommands | Equivalent |
| Multi-agent recipe + restaurant recommendation (10.3) | Planner / retriever / critic over products | Equivalent |
| Screenshots submitted for grading (10.5) | Eval report + demo script in the repo | Stronger artifact |

## 6. Schedule

Three weeks at ~12 h/week, evenings:

- **Week 1:** M1b, M2, M3 - extraction, baseline retrieval, multimodal index
- **Week 2:** M4, M5, M6 - retrieval quality, tools, LangGraph
- **Week 3:** M7, M8, M9 - framework comparison, MCP, integration

Checkpoint at the end of each week: run the eval, write one paragraph on what
improved and what regressed. If a milestone's verification artifact is missing,
the week is not finished.

## 7. Final rubric

Mirrors the five capstone modules. All five must pass:

1. **Structured data** - every listing becomes a valid `Product`; invalid input
   is rejected with a useful error, not silently dropped.
2. **Multimodal retrieval** - text and image signals both reach the index;
   Recall@5 is measured and above the baseline.
3. **Multi-agent** - specialised roles with distinct prompts; the system
   degrades gracefully when one agent fails.
4. **MCP** - tools exposed over MCP and consumed by a separate client process;
   a denied permission is handled, not crashed on.
5. **Integration** - one command runs the demo; the eval report is reproducible
   from a clean checkout.
