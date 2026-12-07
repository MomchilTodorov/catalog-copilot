# Milestone 8: the same tools behind MCP

M5 built four tools for an agent that lives in this repository. M8 puts those
tools behind the Model Context Protocol, so a host we do not control -- an IDE, a
desktop client, another agent -- can discover and call them without importing our
Python.

The tool implementations do not change. `mcp_server.py` is a transport and
permission boundary in front of `CatalogTools`; `mcp_client.py` is a client that
speaks the protocol to it.

```
host / client  -- stdio or Streamable HTTP -->  mcp_server  -->  CatalogTools  -->  Retriever
```

## What crosses the boundary

The four tools are the same four from M5:

| tool | returns | why it is exposed |
|---|---|---|
| `search_catalog` | ids, names, categories, prices, one-line summaries | the only entry point for a shopping request |
| `get_product` | the full record for one id | detail after a search |
| `compare_products` | two to four records side by side | "which of these?" |
| `list_categories` | categories, counts, price ranges | vague requests and valid filter values |

FastMCP derives each input schema from the Python signature and each description
from the docstring. That is the third time in this project schemas are generated
from source (M5 hand-wrote them, M7 let CrewAI derive them); the lesson is the
same every time: **the docstring is API documentation for a model, not for a
maintainer.** It has to say when to call the tool, not just what it does.

Results keep the M5 contract. Domain errors are values:

```json
{"error": "unknown product id 'ghost'", "valid_categories": [...]}
```

A permission denial is different: it is a protocol error (`isError: true`),
because the caller asked for a tool this server does not expose. The client turns
that into a non-zero exit code; an unknown product comes back as data with exit
code 0. The distinction is deliberate -- recoverable domain errors stay in-band,
authorization failures stay out-of-band.

## The permission gate

`--allow search_catalog,get_product` (or `CATALOG_MCP_ALLOW`) narrows the
surface. It does two things:

1. **Discovery is filtered.** The server subclasses `FastMCP` so `list_tools`
   returns only the allowed tools. A host cannot see, and therefore cannot
   propose, a tool it lacks.
2. **Direct calls fail closed.** Every handler checks the allow-list before
   delegating. A client that knows the name and calls it anyway gets
   `tool 'compare_products' is not permitted on this server`, not a result.

Both paths are tested. What the gate is **not** is authentication: the server is
a local process, and anyone who can launch it can pass `--allow` themselves. It
models capability scoping, not identity. A real deployment needs transport auth
and TLS; MCP makes that a host concern, not a tool concern.

## Transports

| transport | how it starts | who owns the process | used here |
|---|---|---|---|
| stdio | host launches the server | host | default; the client CLI and tests |
| Streamable HTTP | server runs independently | operator | `--transport http --port 8765` |

stdio is one client per process and no network surface. HTTP is the shared case:
one server, many sessions, a session per connection. The client does not care
which is in use -- `stdio_session()` and `http_session()` yield the same
`ClientSession`, and the tests exercise both through the same helpers.

The server builds the index at startup. With no key that is the hashing embedder
and the committed catalogue, so both transports run offline. With a key the
embeddings come from the cache first, which keeps restarts cheap.

## A real host

The client CLI proves the protocol; it does not prove an agent can use it.
`mcp_host.py` adds the missing adapter: `MCPToolbox` discovers the server's tool
list once and exposes the same `specs()` / `call()` surface that `CatalogTools`
gives the M5 loop. The model does not know whether its tools are in-process or in
another process.

```powershell
# discover tools from a stdio server and let the agent choose
.\.venv\Scripts\python.exe -m catalog_copilot ask "what categories do you have?" --mcp --trace

# or point at a server already running over Streamable HTTP
.\.venv\Scripts\python.exe -m catalog_copilot ask "compare the Sony WH-1000XM5 with the Bose QuietComfort SE" --mcp-url http://127.0.0.1:8765/mcp --engine graph --trace
```

This is the integration the M8 write-up originally deferred. Discovery, calls,
domain errors and permission denials all cross the process boundary, and the
agent's token trace still works because the usage metadata is collected on the
model side, not the tool side.

## What was measured

`tests/test_mcp.py` adds eight tests:

- in-process: the four tools are listed with descriptions; delegation preserves
  the data contract; a denied tool raises before the handler runs; single-tool
  discovery hides the rest; the allow-list parser rejects unknown names;
- stdio: launch the real server, list two tools, call one, get a denial for the
  other;
- HTTP: launch the real server on a free port, wait for it to accept connections,
  list four tools, call `list_categories`, shut it down;
- client argument merging (`--args` JSON plus repeatable `--arg key=value`).

Full suite: **109 passed** in 3.7 s. Nothing in these tests calls a model, so
they are deterministic and free.

Manual check, server running with only two tools:

```
$ python -m catalog_copilot.mcp_client --url http://127.0.0.1:8765/mcp --list
search_catalog
get_product

$ python -m catalog_copilot.mcp_client --url http://127.0.0.1:8765/mcp \
    compare_products --arg 'product_ids=["sony-wh-1000xm5"]'
Error executing tool compare_products: tool 'compare_products' is not permitted
on this server; allowed: get_product, search_catalog
```

## Three things the port exposed

- **`FastMCP.call_tool` returns a tuple.** In-process it gives
  `(content_blocks, structured_content)`, while the wire protocol returns a
  `CallToolResult`. The first test assumed the wire shape and failed with
  `tuple indices must be integers`. The test now unpacks both, which is also a
  reminder that a framework's in-process API is not its protocol API.
- **Discovery needed its own gate.** `FastMCP.list_tools` knows nothing about
  handler checks, so before `ScopedFastMCP` a restricted server still advertised
  all four tools. The denial worked; the catalogue of capabilities lied. Filtering
  discovery is the half that prevents a host from trying.
- **`streamablehttp_client` is deprecated.** MCP 1.30 points at
  `streamable_http_client`; switching removed the warning. The protocol is
  stable, the Python helpers are still moving.

One quality-of-life fix came from using the CLI in PowerShell: `--args '{"k": 1}'`
arrives with its quotes stripped by the shell, so the client now also accepts
repeatable `--arg key=value` pairs and parses each value as JSON when possible.
That is a demo affordance, not a protocol feature.

## What this milestone does not do

- **Tools only.** MCP also defines resources (read-only documents), prompts
  (reusable templates), sampling (server asks the host's model), roots (client
  file scopes) and elicitation (server asks the user). None are used. The
  catalogue is a tool surface; a product record could be a resource, but that
  would duplicate `get_product` without teaching a new behaviour.
- **No auth, TLS or rate limiting.** The HTTP transport is plain and local. The
  allow-list scopes capability; it does not authenticate a caller.
- **No client pooling or reconnect policy.** Each CLI invocation opens one
  session and closes it. A long-lived host would add retry and session reuse.
- **No model in the client CLI.** `mcp_client.py` is a protocol client, not an
  agent host. The separate `mcp_host.py` adapter is what lets the M5/M6 loop use
  the server's tools; the CLI itself stays a thin protocol exerciser.
- **No benchmark.** There is no latency or quality claim here. The tests verify
  framing, discovery, delegation and denial.

## Verdict

The important result is negative: **making the tools portable required no change
to the tools.** `tools.py` is untouched; the server delegates to the same
handlers the agent calls, and the client gets the same dictionaries the model
sees. That is what a good boundary buys -- the agent framework and the transport
can change independently.

The permission gate is small and worth keeping. It makes capability scope visible
in discovery and fail closed on direct calls, which is the behaviour a host should
be able to rely on. Do not mistake it for security; it is a contract.

## Run it

```powershell
# stdio: the client launches the server
$env:CATALOG_OFFLINE = "1"
.\.venv\Scripts\python.exe -m catalog_copilot.mcp_client --list
.\.venv\Scripts\python.exe -m catalog_copilot.mcp_client get_product --arg product_id=sony-wh-1000xm5
.\.venv\Scripts\python.exe -m catalog_copilot.mcp_client search_catalog --arg query="noise cancelling" --arg k=3

# Streamable HTTP: start the server first, then call it from another shell
.\.venv\Scripts\python.exe -m catalog_copilot.mcp_server --transport http --port 8765 --allow search_catalog,get_product
.\.venv\Scripts\python.exe -m catalog_copilot.mcp_client --url http://127.0.0.1:8765/mcp --list
```
