from collections.abc import Mapping
import json
import os
from pathlib import Path
import sqlite3
import time
import uuid

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "research_memory.db"
_MODULE_API_VERSION = 2
_INITIALIZED_PG_URLS: set[str] = set()


def _resolve_database_url(db_path: Path | str | None = None) -> str:
    """Return a PostgreSQL DATABASE_URL when db_path is unset and a Postgres URL is configured."""
    if db_path is not None:
        return ""
    url = str(os.environ.get("DATABASE_URL") or "").strip()
    if not url:
        try:
            import streamlit as st

            url = str(st.secrets.get("DATABASE_URL") or "").strip()
        except Exception:
            url = ""
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    return url if url.startswith("postgresql://") else ""


def get_storage_backend_name(db_path: Path | str | None = None) -> str:
    """Return a human-readable storage backend label for diagnostics."""
    return "PostgreSQL (DATABASE_URL)" if _resolve_database_url(db_path) else "SQLite (local file)"


class _DbHandle:
    """Thin adapter supporting both SQLite and PostgreSQL with unified SQL queries."""

    def __init__(self, conn, is_postgres: bool = False):
        self.conn = conn
        self.is_postgres = is_postgres

    def execute(self, sql: str, params: tuple = ()):
        query = sql.replace("?", "%s") if self.is_postgres else sql
        return self.conn.execute(query, params)

    def commit(self) -> None:
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def _ensure_schema(db: _DbHandle) -> None:
    """Create research_reports, search_history, and chat_threads tables if missing."""
    db.execute(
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
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS search_history (
            user_id TEXT NOT NULL,
            query TEXT NOT NULL,
            last_searched_at REAL NOT NULL,
            hit_count INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY (user_id, query)
        )
        """
    )
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_threads (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            title TEXT NOT NULL,
            messages_json TEXT NOT NULL DEFAULT '[]',
            latest_result_json TEXT NOT NULL DEFAULT '{}',
            created_ts REAL NOT NULL,
            updated_ts REAL NOT NULL
        )
        """
    )
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            email TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            password_salt TEXT NOT NULL,
            created_ts REAL NOT NULL,
            last_login_ts REAL NOT NULL
        )
        """
    )
    db.commit()


def _connect(db_path: Path | str | None = None) -> _DbHandle:
    """Open a SQLite or PostgreSQL connection and ensure schema tables exist."""
    pg_url = _resolve_database_url(db_path)
    if pg_url:
        try:
            import psycopg
            from psycopg.rows import dict_row

            conn = psycopg.connect(pg_url, row_factory=dict_row, connect_timeout=5)
            db = _DbHandle(conn, is_postgres=True)
            if pg_url not in _INITIALIZED_PG_URLS:
                _ensure_schema(db)
                _INITIALIZED_PG_URLS.add(pg_url)
            return db
        except ImportError as exc:
            raise RuntimeError(
                "DATABASE_URL is configured for PostgreSQL, but 'psycopg' is not installed. "
                "Add 'psycopg[binary]' to requirements.txt."
            ) from exc

    resolved = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    db = _DbHandle(conn, is_postgres=False)
    _ensure_schema(db)
    return db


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
            INSERT INTO research_reports (
                id, user_id, topic, domain, depth, provider_used, search_backend,
                critic_score, rubric_json, source_count, scraped_count,
                duration_seconds, report, feedback, search_results, scraped_content,
                sources_json, trace_json, sub_queries_json, search_warning,
                llm_warning, created_at, created_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                user_id = excluded.user_id,
                topic = excluded.topic,
                domain = excluded.domain,
                depth = excluded.depth,
                provider_used = excluded.provider_used,
                search_backend = excluded.search_backend,
                critic_score = excluded.critic_score,
                rubric_json = excluded.rubric_json,
                source_count = excluded.source_count,
                scraped_count = excluded.scraped_count,
                duration_seconds = excluded.duration_seconds,
                report = excluded.report,
                feedback = excluded.feedback,
                search_results = excluded.search_results,
                scraped_content = excluded.scraped_content,
                sources_json = excluded.sources_json,
                trace_json = excluded.trace_json,
                sub_queries_json = excluded.sub_queries_json,
                search_warning = excluded.search_warning,
                llm_warning = excluded.llm_warning,
                created_at = excluded.created_at,
                created_ts = excluded.created_ts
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


def _row_to_dict(row: Mapping | sqlite3.Row) -> dict:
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


def record_search_query(
    query: str,
    user_id: str = "default",
    limit: int = 20,
    db_path: Path | str | None = None,
) -> list[str]:
    """Persist a search bar query for the user and return updated recent queries."""
    cleaned = " ".join(str(query or "").split()).strip()
    if not cleaned:
        return list_search_history(user_id=user_id, limit=limit, db_path=db_path)

    now = time.time()
    uid = str(user_id or "default")
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO search_history (user_id, query, last_searched_at, hit_count)
            VALUES (?, ?, ?, 1)
            ON CONFLICT(user_id, query) DO UPDATE SET
                last_searched_at = excluded.last_searched_at,
                hit_count = search_history.hit_count + 1
            """,
            (uid, cleaned, now),
        )
        conn.commit()
    finally:
        conn.close()
    return list_search_history(user_id=uid, limit=limit, db_path=db_path)


def list_search_history(
    user_id: str = "default",
    limit: int = 20,
    db_path: Path | str | None = None,
) -> list[str]:
    """Return unique saved search bar queries ordered newest-first."""
    uid = str(user_id or "default")
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT query FROM search_history WHERE user_id = ? ORDER BY last_searched_at DESC LIMIT ?",
            (uid, int(limit)),
        ).fetchall()
        queries = [str(r["query"]) for r in rows if r["query"]]
        if queries:
            return queries

        # Backfill seamlessly from prior reports if search_history is empty
        report_rows = conn.execute(
            "SELECT topic FROM research_reports WHERE user_id = ? ORDER BY created_ts DESC LIMIT ?",
            (uid, int(limit)),
        ).fetchall()
        seen: set[str] = set()
        for r in report_rows:
            t = " ".join(str(r["topic"] or "").split()).strip()
            if t and t not in seen:
                seen.add(t)
                queries.append(t)
        return queries
    finally:
        conn.close()


def delete_search_query(
    query: str,
    user_id: str = "default",
    db_path: Path | str | None = None,
) -> None:
    """Remove a single query from the user's search bar history."""
    cleaned = " ".join(str(query or "").split()).strip()
    if not cleaned:
        return
    conn = _connect(db_path)
    try:
        conn.execute(
            "DELETE FROM search_history WHERE user_id = ? AND query = ?",
            (str(user_id or "default"), cleaned),
        )
        conn.commit()
    finally:
        conn.close()


def clear_search_history(
    user_id: str = "default",
    db_path: Path | str | None = None,
) -> None:
    """Clear all saved search bar queries for the user."""
    conn = _connect(db_path)
    try:
        conn.execute(
            "DELETE FROM search_history WHERE user_id = ?",
            (str(user_id or "default"),),
        )
        conn.commit()
    finally:
        conn.close()


def _row_to_thread_dict(row) -> dict:
    item = dict(row)
    try:
        item["messages"] = json.loads(item.pop("messages_json") or "[]")
    except Exception:
        item["messages"] = []
    try:
        latest = json.loads(item.pop("latest_result_json") or "{}")
        item["latest_result"] = latest if isinstance(latest, dict) and latest else None
    except Exception:
        item["latest_result"] = None
    return item


def save_chat_thread(
    thread_id: str,
    user_id: str,
    title: str,
    messages: list[dict],
    latest_result: dict | None = None,
    db_path: Path | str | None = None,
) -> str:
    """Persist a ChatGPT-style conversation thread and its active research context."""
    tid = str(thread_id or uuid.uuid4().hex[:12])
    uid = str(user_id or "default")
    clean_title = " ".join(str(title or "New chat").split()).strip()[:120] or "New chat"
    now = time.time()
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO chat_threads (
                id, user_id, title, messages_json, latest_result_json, created_ts, updated_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                user_id = excluded.user_id,
                title = excluded.title,
                messages_json = excluded.messages_json,
                latest_result_json = excluded.latest_result_json,
                updated_ts = excluded.updated_ts
            """,
            (
                tid,
                uid,
                clean_title,
                json.dumps(messages or []),
                json.dumps(latest_result or {}),
                now,
                now,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return tid


def list_chat_threads(
    user_id: str = "default",
    limit: int = 25,
    db_path: Path | str | None = None,
) -> list[dict]:
    """Return saved conversation threads for a user ordered most-recently-updated first."""
    uid = str(user_id or "default")
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM chat_threads WHERE user_id = ? ORDER BY updated_ts DESC LIMIT ?",
            (uid, int(limit)),
        ).fetchall()
        return [_row_to_thread_dict(r) for r in rows]
    finally:
        conn.close()


def get_chat_thread(
    thread_id: str,
    user_id: str | None = None,
    db_path: Path | str | None = None,
) -> dict | None:
    """Fetch a single conversation thread by ID."""
    conn = _connect(db_path)
    try:
        if user_id:
            row = conn.execute(
                "SELECT * FROM chat_threads WHERE id = ? AND user_id = ?",
                (str(thread_id), str(user_id)),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM chat_threads WHERE id = ?",
                (str(thread_id),),
            ).fetchone()
        return _row_to_thread_dict(row) if row is not None else None
    finally:
        conn.close()


def delete_chat_thread(thread_id: str, db_path: Path | str | None = None) -> None:
    """Delete a single persisted chat thread by ID."""
    conn = _connect(db_path)
    try:
        conn.execute("DELETE FROM chat_threads WHERE id = ?", (str(thread_id),))
        conn.commit()
    finally:
        conn.close()


def clear_chat_threads(user_id: str | None = None, db_path: Path | str | None = None) -> None:
    """Clear persisted chat threads for a user (or all users if None)."""
    conn = _connect(db_path)
    try:
        if user_id:
            conn.execute("DELETE FROM chat_threads WHERE user_id = ?", (str(user_id),))
        else:
            conn.execute("DELETE FROM chat_threads")
        conn.commit()
    finally:
        conn.close()


def get_user_by_email(email: str, db_path: Path | str | None = None) -> dict | None:
    """Fetch a registered user record by normalized email address."""
    norm = str(email or "").strip().lower()
    if not norm:
        return None
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT email, display_name, password_hash, password_salt, created_ts, last_login_ts "
            "FROM users WHERE email = ?",
            (norm,),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def create_user(
    email: str,
    display_name: str,
    password_hash: str,
    password_salt: str,
    db_path: Path | str | None = None,
) -> dict:
    """Persist a new registered user account; raise ValueError if the email already exists."""
    norm = str(email or "").strip().lower()
    clean_name = " ".join(str(display_name or "").split()).strip()[:80] or norm.split("@")[0]
    now = time.time()
    conn = _connect(db_path)
    try:
        existing = conn.execute("SELECT email FROM users WHERE email = ?", (norm,)).fetchone()
        if existing is not None:
            raise ValueError("An account with this email already exists. Please sign in instead.")
        conn.execute(
            """
            INSERT INTO users (email, display_name, password_hash, password_salt, created_ts, last_login_ts)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (norm, clean_name, password_hash, password_salt, now, now),
        )
        conn.commit()
    finally:
        conn.close()
    return {
        "email": norm,
        "display_name": clean_name,
        "created_ts": now,
        "last_login_ts": now,
    }


def update_user_last_login(email: str, db_path: Path | str | None = None) -> None:
    """Update last_login_ts for a registered user."""
    norm = str(email or "").strip().lower()
    if not norm:
        return
    conn = _connect(db_path)
    try:
        conn.execute("UPDATE users SET last_login_ts = ? WHERE email = ?", (time.time(), norm))
        conn.commit()
    finally:
        conn.close()
