import json
from pathlib import Path
import sqlite3
import time
import uuid

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "research_memory.db"
_MODULE_API_VERSION = 2


def _connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection and ensure parent directories and schema exist."""
    resolved = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS research_reports (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            topic TEXT NOT NULL,
            domain TEXT NOT NULL DEFAULT 'General',
            depth TEXT NOT NULL DEFAULT 'Standard',
            provider_used TEXT NOT NULL DEFAULT '',
            search_backend TEXT NOT NULL DEFAULT '',
            critic_score TEXT NOT NULL DEFAULT 'N/A',
            rubric_json TEXT NOT NULL DEFAULT '{}',
            source_count INTEGER NOT NULL DEFAULT 0,
            scraped_count INTEGER NOT NULL DEFAULT 0,
            duration_seconds REAL NOT NULL DEFAULT 0.0,
            report TEXT NOT NULL,
            feedback TEXT NOT NULL,
            search_results TEXT NOT NULL DEFAULT '',
            scraped_content TEXT NOT NULL DEFAULT '',
            sources_json TEXT NOT NULL DEFAULT '[]',
            trace_json TEXT NOT NULL DEFAULT '[]',
            sub_queries_json TEXT NOT NULL DEFAULT '[]',
            search_warning TEXT NOT NULL DEFAULT '',
            llm_warning TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            created_ts REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def init_db(db_path: Path | str | None = None) -> None:
    """Initialize the persistent SQLite research memory database."""
    conn = _connect(db_path)
    conn.close()


def save_report(
    result: dict,
    user_id: str = "default",
    db_path: Path | str | None = None,
) -> str:
    """Persist a completed research result and return its record ID."""
    record_id = str(result.get("id") or uuid.uuid4().hex[:12])
    created_at = str(result.get("created_at") or time.strftime("%Y-%m-%d %H:%M"))
    created_ts = float(result.get("created_ts") or time.time())

    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT OR REPLACE INTO research_reports (
                id, user_id, topic, domain, depth, provider_used, search_backend,
                critic_score, rubric_json, source_count, scraped_count,
                duration_seconds, report, feedback, search_results, scraped_content,
                sources_json, trace_json, sub_queries_json, search_warning,
                llm_warning, created_at, created_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                str(user_id or "default"),
                str(result.get("topic") or "Untitled"),
                str(result.get("domain") or "General"),
                str(result.get("depth") or "Standard"),
                str(result.get("provider_used") or ""),
                str(result.get("search_backend") or ""),
                str(result.get("critic_score") or "N/A"),
                json.dumps(result.get("rubric") or {}),
                int(result.get("source_count") or 0),
                int(result.get("scraped_count") or 0),
                float(result.get("duration_seconds") or 0.0),
                str(result.get("report") or ""),
                str(result.get("feedback") or ""),
                str(result.get("search_results") or ""),
                str(result.get("scraped_content") or ""),
                json.dumps(result.get("sources") or []),
                json.dumps(result.get("execution_trace") or []),
                json.dumps(result.get("sub_queries") or []),
                str(result.get("search_warning") or ""),
                str(result.get("llm_warning") or ""),
                created_at,
                created_ts,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return record_id


def _row_to_dict(row: sqlite3.Row) -> dict:
    item = dict(row)
    for json_col, target_key, default in (
        ("rubric_json", "rubric", {}),
        ("sources_json", "sources", []),
        ("trace_json", "execution_trace", []),
        ("sub_queries_json", "sub_queries", []),
    ):
        try:
            item[target_key] = json.loads(item.pop(json_col) or json.dumps(default))
        except Exception:
            item[target_key] = default
    if not item.get("search_warning"):
        item.pop("search_warning", None)
    if not item.get("llm_warning"):
        item.pop("llm_warning", None)
    return item


def list_reports(
    user_id: str | None = None,
    limit: int = 50,
    db_path: Path | str | None = None,
) -> list[dict]:
    """Return saved reports ordered newest-first, optionally filtered by user_id."""
    conn = _connect(db_path)
    try:
        if user_id:
            rows = conn.execute(
                "SELECT * FROM research_reports WHERE user_id = ? ORDER BY created_ts DESC LIMIT ?",
                (str(user_id), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM research_reports ORDER BY created_ts DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]
    finally:
        conn.close()


def find_related_reports(
    topic: str,
    user_id: str | None = None,
    limit: int = 3,
    db_path: Path | str | None = None,
) -> list[dict]:
    """Find prior reports in persistent memory sharing significant keywords with topic."""
    tokens = {
        tok
        for tok in str(topic or "").lower().replace("-", " ").split()
        if len(tok) >= 3 and tok not in {"the", "and", "for", "with", "about", "what", "how"}
    }
    if not tokens:
        return []
    candidates = list_reports(user_id=user_id, limit=50, db_path=db_path)
    scored: list[tuple[int, dict]] = []
    for item in candidates:
        item_tokens = set(str(item.get("topic", "")).lower().replace("-", " ").split())
        overlap = len(tokens & item_tokens)
        if overlap > 0:
            scored.append((overlap, item))
    scored.sort(key=lambda pair: (pair[0], pair[1].get("created_ts", 0.0)), reverse=True)
    return [item for _, item in scored[:limit]]


def delete_report(record_id: str, db_path: Path | str | None = None) -> None:
    """Delete a single persisted report by ID."""
    conn = _connect(db_path)
    try:
        conn.execute("DELETE FROM research_reports WHERE id = ?", (str(record_id),))
        conn.commit()
    finally:
        conn.close()


def clear_reports(user_id: str | None = None, db_path: Path | str | None = None) -> None:
    """Delete persisted reports for a user (or all reports if user_id is None)."""
    conn = _connect(db_path)
    try:
        if user_id:
            conn.execute("DELETE FROM research_reports WHERE user_id = ?", (str(user_id),))
        else:
            conn.execute("DELETE FROM research_reports")
        conn.commit()
    finally:
        conn.close()
