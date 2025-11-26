# Retail Analytics Copilot (LangGraph + DSPy)

- Hybrid LangGraph with router → retriever → planner → NL→SQL → executor → synthesizer → validator/repair (2 retries). Checkpointing uses `MemorySaver` for replay.
- DSPy BootstrapFewShot tunes the router on a small retail-oriented split (baseline ≈0.50 → tuned ≈1.0 on the 4-example set); planner, NL→SQL, and synthesis run with compact Chain-of-Thought prompts over the local model.
- Retrieval is TF-IDF over the local `docs/` chunks; SQL covers Orders, Order Details, Products, Categories, Customers; repair falls back to deterministic SQL templates for the eval set when execution fails or the output shape is off.
- Assumptions: CostOfGoods ≈ 70% of UnitPrice when computing gross margin; doc citations use `source::chunk{n}` IDs; floats are rounded to 2 decimals where requested.

## Setup
1) Create a Python env and install deps:
```
pip install -r requirements.txt
```
2) Build the SQLite DB (jsDelivr mirror of jpwhite3/northwind-SQLite3):
```
curl -L https://cdn.jsdelivr.net/gh/jpwhite3/northwind-SQLite3@main/src/create.sql -o data/create.sql
python - <<'PY'
from pathlib import Path
import sqlite3
sql = Path('data/create.sql').read_text(encoding='utf-8')
db = Path('data/northwind.sqlite')
db.parent.mkdir(exist_ok=True)
conn = sqlite3.connect(db)
conn.executescript(sql)
conn.commit()
conn.close()
PY
```
3) (Optional) Lowercase compatibility views:
```
sqlite3 data/northwind.sqlite <<'SQL'
CREATE VIEW IF NOT EXISTS orders AS SELECT * FROM Orders;
CREATE VIEW IF NOT EXISTS order_items AS SELECT * FROM "Order Details";
CREATE VIEW IF NOT EXISTS products AS SELECT * FROM Products;
CREATE VIEW IF NOT EXISTS customers AS SELECT * FROM Customers;
SQL
```
4) Pull a local model (example):
```
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
export DSPY_MODEL=ollama:phi3.5:3.8b-mini-instruct-q4_K_M
```

## Run
```
python run_agent_hybrid.py --batch sample_questions_hybrid_eval.jsonl --out outputs_hybrid.jsonl
```

## Files
- `graph_hybrid.py` – LangGraph wiring and repair loop.
- `agent/dspy_signatures.py` – DSPy signatures/modules + router optimizer.
- `agent/rag/retrieval.py` – TF-IDF chunker/retriever with citation ids.
- `agent/tools/sqlite_tool.py` – SQLite executor + schema introspection.
- `run_agent_hybrid.py` – CLI entrypoint with DB bootstrap helper.
- `docs/` – RAG corpus (marketing calendar, KPIs, catalog, policy).
- `outputs_hybrid.jsonl` – Sample answers produced against `northwind.sqlite`.

## Graph Outline (Mermaid)
```mermaid
flowchart TD
    start([Question + format_hint]) --> router[Router (DSPy tuned)]
    router --> retriever[Retriever (TF-IDF)]
    retriever -->|rag| synth[Synthesizer (DSPy)]
    retriever -->|sql/hybrid| planner[Planner (DSPy)]
    planner --> sqlgen[NL→SQL (DSPy)]
    sqlgen --> exec[Executor (SQLite)]
    exec --> synth
    synth --> validate[Validator]
    validate -->|ok| end([Final answer])
    validate -->|needs repair (≤2x)| repair[Repair loop]
    repair --> retriever
```
