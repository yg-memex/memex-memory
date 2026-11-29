# -*- coding: utf-8 -*-
"""蒸馏提议自检：只提议、批准才动、原文不丢。"""
import json
import os
import sys
import time
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from memex import db, distill, write  # noqa: E402


def _mk():
    d = tempfile.mkdtemp(prefix="memex-distill-")
    p = os.path.join(d, "t.db")
    con = db.connect(p)
    con.executescript(db.SCHEMA)
    db.migrate(con)
    return con


def _vec(seed: int):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=1024).astype("float32")
    return v / np.linalg.norm(v)


def _add(con, text, vec, imp=0.5, created=None, last=None):
    mid = db.new_id()
    ts = created or int(time.time())
    con.execute(
        "INSERT INTO memories(id,scope,kind,text,importance,stability,decay_tier,created_at,"
        "last_access,access_count,status,vec) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (mid, "facts", "fact", text, imp, 1.0, 30, ts, last or ts, 0, "active", db.vec_to_blob(vec)))
    con.commit()
    return mid


def test_near_dup_and_apply():
    con = _mk()
    base = _vec(7)
    a = _add(con, "TTS 用 breeze 引擎，端口 9886", base)
    o = _vec(8)
    o = o - float(np.dot(o, base)) * base
    o = o / np.linalg.norm(o)
    v = (0.88 * base + np.sqrt(1 - 0.88 ** 2) * o).astype("float32")
    b = _add(con, "TTS 引擎是 breeze，跑在 9886 端口", v)
    r = distill.generate(con, kinds=("near_dup",))
    assert r["created"] >= 1, r
    # 幂等：再跑不重复
    r2 = distill.generate(con, kinds=("near_dup",))
    assert r2["created"] == 0, r2
    items = distill.listing(con)
    prop = [x for x in items if x["kind"] == "near_dup"][0]
    out = distill.apply(con, prop["id"])
    assert out["ok"]
    rows = {x["id"]: x for x in con.execute("SELECT id,status,superseded_by FROM memories").fetchall()}
    old = [i for i in (a, b) if rows[i]["status"] == "superseded"]
    assert len(old) == 1, rows
    assert rows[old[0]]["superseded_by"] in (a, b)
    print("  PASS near_dup 提议 + 幂等 + 合并")


def test_stale_and_revive():
    con = _mk()
    old = _add(con, "很久以前的一条小事实", _vec(11), imp=0.2,
               created=int(time.time()) - 400 * 86400, last=int(time.time()) - 300 * 86400)
    r = distill.generate(con, kinds=("stale",))
    assert r["created"] == 1, r
    assert not distill.listing(con), "stale 不应再有 open 提议（已自动沉底）"
    assert len(distill.listing(con, status="applied")) == 1
    st = con.execute("SELECT status FROM memories WHERE id=?", (old,)).fetchone()["status"]
    assert st == "dormant", st
    n = con.execute("UPDATE memories SET status='active' WHERE id=? AND status='dormant'", (old,)).rowcount
    assert n == 1
    print("  PASS stale 沉底 + 可唤醒")


def test_reject():
    con = _mk()
    base = _vec(3)
    o = _vec(4)
    o = o - float(np.dot(o, base)) * base
    o = o / np.linalg.norm(o)
    a = _add(con, "x", base)
    b = _add(con, "y", (0.88 * base + np.sqrt(1 - 0.88 ** 2) * o).astype("float32"))
    distill.generate(con, kinds=("near_dup",))
    pid = distill.listing(con)[0]["id"]
    distill.reject(con, pid)
    assert not distill.listing(con)
    assert con.execute("SELECT status FROM memories WHERE id=?", (a,)).fetchone()["status"] == "active"
    print("  PASS 驳回不改库")


if __name__ == "__main__":
    test_near_dup_and_apply()
    test_stale_and_revive()
    test_reject()
    print("distill 3/3 通过")
