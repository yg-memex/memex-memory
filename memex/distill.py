# -*- coding: utf-8 -*-
"""蒸馏提议：只生成候选、只在你批准后改状态，绝不重写原文。

两类候选：
- near_dup  同一 scope 的两条 facts，相似度落在 [0.86, 0.92)：写入期去重没并掉，但信息高度重叠。
- stale     激活值 < 0.05、重要度 < 0.5、且 90 天没被召回：提议沉底（dormant，可唤醒，不删）。

apply 的语义：
- near_dup → 旧条 superseded 指向保留条（原文都在，历史可查）。
- stale    → 生成即自动执行：status='dormant'（可唤醒、可撤销），但仍记一条 applied 提议备查。
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import changes
from .db import activation, blob_to_vec, vec_to_blob
from .write import Writer


def _pairs(con, lo: float, hi: float, limit: int) -> list[tuple[str, str, float]]:
    rows = con.execute(
        "SELECT id, scope, vec FROM memories WHERE status='active' AND scope='facts' "
        "AND vec IS NOT NULL ORDER BY created_at DESC LIMIT 4000").fetchall()
    if len(rows) < 2:
        return []
    ids = [r["id"] for r in rows]
    mat = np.stack([blob_to_vec(r["vec"]) for r in rows]).astype("float32")
    mat /= np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)
    out, seen = [], set()
    for start in range(0, len(ids), 256):
        block = mat[start:start + 256] @ mat.T
        for i in range(block.shape[0]):
            sims = block[i]
            for j in np.where((sims >= lo) & (sims < hi))[0]:
                a, b = start + i, int(j)
                if a == b:
                    continue
                key = (ids[a], ids[b]) if ids[a] < ids[b] else (ids[b], ids[a])
                if key in seen:
                    continue
                seen.add(key)
                out.append((key[0], key[1], float(sims[j])))
                if len(out) >= limit:
                    return out
    return out


def _stale(con, act_lt: float, imp_lt: float, days: int) -> list[str]:
    now = int(time.time())
    cutoff = now - days * 86400
    rows = con.execute(
        "SELECT id, importance, stability, last_access, created_at FROM memories "
        "WHERE status='active' AND scope='facts'").fetchall()
    out = []
    for r in rows:
        if r["importance"] >= imp_lt:
            continue
        last = r["last_access"] or r["created_at"]
        if last > cutoff:
            continue
        if activation(r["importance"], r["stability"], last, now) < act_lt:
            out.append(r["id"])
    return out


def generate(con, kinds=("near_dup", "stale"), near_lo: float = 0.86,
             near_hi: float = 0.92, act_lt: float = 0.05, imp_lt: float = 0.5,
             days: int = 90, limit: int = 200) -> dict:
    now = int(time.time())
    made = 0
    if "near_dup" in kinds:
        for a, b, sim in _pairs(con, near_lo, near_hi, limit):
            key = json.dumps(sorted([a, b]))
            if con.execute("SELECT 1 FROM distill_proposals WHERE kind='near_dup' "
                           "AND memory_ids=? AND status='open'", (key,)).fetchone():
                continue
            con.execute("INSERT INTO distill_proposals(kind,memory_ids,payload,created_at) "
                        "VALUES('near_dup',?,?,?)",
                        (key, json.dumps({"sim": round(sim, 4)}), now))
            made += 1
    if "stale" in kinds:
        for mid in _stale(con, act_lt, imp_lt, days)[:limit]:
            key = json.dumps([mid])
            if con.execute("SELECT 1 FROM distill_proposals WHERE kind='stale' "
                           "AND memory_ids=? AND status='open'", (key,)).fetchone():
                continue
            cur = con.execute("INSERT INTO distill_proposals(kind,memory_ids,payload,created_at) "
                              "VALUES('stale',?,'{}',?)", (key, now))
            con.commit()
            # 沉底可逆（可唤醒、可撤销），所以默认自动执行；仍留一条 applied 记录可审计
            try:
                apply(con, cur.lastrowid, by="auto")
            except ValueError:
                pass
            made += 1
    con.commit()
    return {"ok": True, "created": made,
            "open": con.execute("SELECT count(*) FROM distill_proposals WHERE status='open'").fetchone()[0]}


def listing(con, status: str = "open", limit: int = 100) -> list[dict]:
    rows = con.execute(
        "SELECT * FROM distill_proposals WHERE status=? ORDER BY id DESC LIMIT ?",
        (status, max(1, min(500, limit)))).fetchall()
    out = []
    for r in rows:
        ids = json.loads(r["memory_ids"])
        items = []
        for mid in ids:
            m = con.execute("SELECT id, scope, kind, text, importance, status, created_at "
                            "FROM memories WHERE id=?", (mid,)).fetchone()
            if m:
                items.append({k: m[k] for k in m.keys()})
        out.append({"id": r["id"], "kind": r["kind"], "status": r["status"],
                    "created_at": r["created_at"], "payload": json.loads(r["payload"] or "{}"),
                    "memories": items})
    return out


def _pick(con, ids: list[str]) -> tuple[str, str]:
    """保留新的那条；同时间取重要度高的。返回 (keep, drop)。"""
    rows = con.execute(
        "SELECT id, created_at, importance FROM memories WHERE id IN (%s)" % ",".join("?" * len(ids)),
        ids).fetchall()
    rows = sorted(rows, key=lambda r: (r["created_at"], r["importance"]), reverse=True)
    return rows[0]["id"], rows[1]["id"]


def apply(con, pid: int, by: str = "panel") -> dict:
    row = con.execute("SELECT * FROM distill_proposals WHERE id=?", (pid,)).fetchone()
    if not row:
        raise ValueError("提议不存在")
    if row["status"] != "open":
        raise ValueError(f"提议已处理：{row['status']}")
    ids = json.loads(row["memory_ids"])
    w = Writer(con)
    if row["kind"] == "near_dup":
        keep, drop = _pick(con, ids)
        w.supersede(drop, keep, agent=by, session_id="distill")
        note = f"合并：{drop[:8]} → {keep[:8]}"
    elif row["kind"] == "stale":
        mid = ids[0]
        con.execute("UPDATE memories SET status='dormant' WHERE id=? AND status='active'", (mid,))
        con.execute("INSERT INTO memory_changes(ts,op,memory_id,related_id,scope,kind,agent,session_id,summary) "
                    "VALUES(?, 'dormant', ?, '', 'facts', 'fact', ?, 'distill', ?)",
                    (int(time.time()), mid, by, "沉底（可唤醒）"))
        note = f"沉底：{mid[:8]}"
    else:
        raise ValueError(f"未知提议类型：{row['kind']}")
    con.execute("UPDATE distill_proposals SET status='applied', decided_at=?, decided_by=? WHERE id=?",
                (int(time.time()), by, pid))
    con.commit()
    return {"ok": True, "note": note}


def reject(con, pid: int, by: str = "panel") -> dict:
    con.execute("UPDATE distill_proposals SET status='rejected', decided_at=?, decided_by=? "
                "WHERE id=? AND status='open'", (int(time.time()), by, pid))
    con.commit()
    return {"ok": True, "rejected": pid}
