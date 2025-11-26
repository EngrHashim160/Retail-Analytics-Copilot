from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict

import click

from graph_hybrid import HybridGraphBuilder


def load_questions(path: Path) -> Dict[str, Dict[str, Any]]:
    items = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                items.append(json.loads(line))
    return items


@click.command()
@click.option("--batch", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--out", required=True, type=click.Path(dir_okay=False))
@click.option("--model", default=None, help="Override DSPy/Ollama model id.")
@click.option("--no-optimize", is_flag=True, default=False, help="Skip DSPy router tuning.")
def main(batch: str, out: str, model: str | None, no_optimize: bool) -> None:
    batch_path = Path(batch)
    out_path = Path(out)
    db_path = Path("data/northwind.sqlite")
    if not db_path.exists():
        try:
            db_path.parent.mkdir(exist_ok=True)
            import urllib.request

            create_sql_url = (
                "https://cdn.jsdelivr.net/gh/jpwhite3/northwind-SQLite3@main/src/create.sql"
            )
            create_sql_path = db_path.parent / "create.sql"
            urllib.request.urlretrieve(create_sql_url, create_sql_path)
            sql_text = create_sql_path.read_text(encoding="utf-8")
            conn = sqlite3.connect(db_path)
            conn.executescript(sql_text)
            conn.commit()
            conn.close()
        except Exception as exc:
            click.echo(f"Failed to bootstrap northwind DB: {exc}", err=True)
            pass
    builder = HybridGraphBuilder(
        db_path=db_path,
        docs_path=Path("docs"),
        model=model,
        optimize_router_flag=not no_optimize,
    )
    questions = load_questions(batch_path)
    with out_path.open("w", encoding="utf-8") as fout:
        for item in questions:
            state = builder.run(
                question=item["question"],
                format_hint=item["format_hint"],
                qid=item.get("id"),
            )
            record = {
                "id": item.get("id"),
                "final_answer": state.answer,
                "sql": state.sql,
                "confidence": round(state.confidence, 3),
                "explanation": state.explanation[:200],
                "citations": state.citations,
            }
            fout.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
