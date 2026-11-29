"""记忆变更事件日志（bootstrap 阶段 B）。

写入点在同事务里记一条 memory_changes；调用方按 agent 水位拉取，
ACK 后水位单调前进。首次接入只建水位、不复放历史。
"""
from __future__ import annotations

import re
import time
import sqlite3

OPS = ("added", "merged", "updated", "superseded", "archived", "approved",
       "pinned", "unpinned", "note_upserted", "note_removed",
       "accepted", "rejected")
WRITE_OPS = ("added", "merged", "updated", "superseded")


def _summary(text: str, n: int = 120) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s[:n] + ("…" if len(s) > n else "")


def record(con: sqlite3.Connection, op: str, memory_id: str, *,
           related_id: str = "", scope: str = "", kind: str = "",
           agent: str = "", session_id: str = "", summary: str = "",
           ts: int | None = None) -> int:
    if op not in OPS:
        raise ValueError(f"未知变更类型：{op}")
    cur = con.execute(
        "INSERT INTO memory_changes(ts,op,memory_id,related_id,scope,kind,agent,session_id,summary)"
        " VALUES(?,?,?,?,?,?,?,?,?)",
        (int(ts or time.time()), op, str(memory_id), str(related_id or ""),
         str(scope or ""), str(kind or ""), str(agent or ""), str(session_id or ""),
         _summary(summary)))
    return int(cur.lastrowid)


def highwater(con: sqlite3.Connection) -> int:
    r = con.execute("SELECT COALESCE(MAX(seq),0) FROM memory_changes").fetchone()
    return int(r[0] or 0)


def _row_out(r: sqlite3.Row) -> dict:
    return {k: r[k] for k in ("seq", "ts", "op", "memory_id", "related_id",
                              "scope", "kind", "agent", "session_id", "summary")}


def fetch(con: sqlite3.Connection, agent: str, limit: int = 20) -> dict:
    """取 (cursor, highwater] 的变更；首次接入建水位、不回放。"""
    agent = (agent or "").strip()
    if not agent:
        raise ValueError("agent 不能为空")
    hw = highwater(con)
    row = con.execute("SELECT cursor FROM agent_cursor WHERE agent=?", (agent,)).fetchone()
    if row is None:
        con.execute("INSERT OR IGNORE INTO agent_cursor(agent,cursor,updated_at) VALUES(?,?,?)",
                    (agent, hw, int(time.time())))
        con.commit()
        return {"supported": True, "cursor": hw, "highwater": hw,
                "next_cursor": hw, "has_more": False, "items": [],
                "first_pull": True}
    cursor = int(row["cursor"])
    cursor = min(cursor, hw)
    lim = max(1, min(int(limit or 20), 200))
    rows = con.execute(
        "SELECT * FROM memory_changes WHERE seq>? AND seq<=? ORDER BY seq LIMIT ?",
        (cursor, hw, lim)).fetchall()
    items = [_row_out(r) for r in rows]
    nxt = items[-1]["seq"] if items else cursor
    return {"supported": True, "cursor": cursor, "highwater": hw,
            "next_cursor": nxt, "has_more": nxt < hw, "items": items,
            "first_pull": False}


def ack(con: sqlite3.Connection, agent: str, cursor: int) -> dict:
    """ACK 幂等单调：只会前进，且不超过 highwater。"""
    agent = (agent or "").strip()
    if not agent:
        raise ValueError("agent 不能为空")
    hw = highwater(con)
    cur = max(0, min(int(cursor), hw))
    row = con.execute("SELECT cursor FROM agent_cursor WHERE agent=?", (agent,)).fetchone()
    if row is None:
        con.execute("INSERT INTO agent_cursor(agent,cursor,updated_at) VALUES(?,?,?)",
                    (agent, cur, int(time.time())))
    else:
        cur = max(int(row["cursor"]), cur)
        con.execute("UPDATE agent_cursor SET cursor=?, updated_at=? WHERE agent=?",
                    (cur, int(time.time()), agent))
    con.commit()
    return {"ok": True, "agent": agent, "cursor": cur, "highwater": hw,
            "behind": max(0, hw - cur)}


def session_writes(con: sqlite3.Connection, agent: str, session_id: str) -> int:
    """本会话已发生的写入次数（配额用）。没有 session_id 时返回 0。"""
    if not session_id:
        return 0
    q = "SELECT COUNT(*) FROM memory_changes WHERE op IN (%s) AND agent=? AND session_id=?" % (
        ",".join("?" * len(WRITE_OPS)))
    r = con.execute(q, (*WRITE_OPS, agent or "", session_id)).fetchone()
    return int(r[0] or 0)


def stats(con: sqlite3.Connection) -> dict:
    total = con.execute("SELECT COUNT(*) FROM memory_changes").fetchone()[0]
    agents = con.execute("SELECT agent,cursor FROM agent_cursor ORDER BY agent").fetchall()
    return {"total": int(total), "highwater": highwater(con),
            "agents": [{"agent": r[0], "cursor": int(r[1]),
                        "behind": max(0, highwater(con) - int(r[1]))} for r in agents]}
