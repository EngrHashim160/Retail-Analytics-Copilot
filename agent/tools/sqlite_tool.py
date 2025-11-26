from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class SQLResult:
    sql: str
    columns: List[str]
    rows: List[Tuple[Any, ...]]
    error: Optional[str] = None


class SQLiteTool:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def describe_schema(self) -> Dict[str, List[str]]:
        schema: Dict[str, List[str]] = {}
        if not self.db_path.exists():
            return schema
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
            tables = [row[0] for row in cursor.fetchall()]
            for table in tables:
                columns_cursor = conn.execute(f"PRAGMA table_info('{table}')")
                columns = [col[1] for col in columns_cursor.fetchall()]
                schema[table] = columns
        finally:
            conn.close()
        return schema

    def execute(self, sql: str, params: Optional[Tuple[Any, ...]] = None) -> SQLResult:
        if not self.db_path.exists():
            return SQLResult(sql=sql, columns=[], rows=[], error="missing database")
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.cursor()
            if params:
                cursor.execute(sql, params)
            else:
                cursor.execute(sql)
            columns = [col[0] for col in cursor.description] if cursor.description else []
            rows = cursor.fetchall()
            return SQLResult(sql=sql, columns=columns, rows=rows)
        except Exception as exc:
            return SQLResult(sql=sql, columns=[], rows=[], error=str(exc))
        finally:
            conn.close()
