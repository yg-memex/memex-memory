#!/usr/bin/env python3
"""自动入库分级：显式/导入/长文/冲突/干净 五种落点。"""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memex.db import connect, vec_to_blob  # noqa: E402
from memex import server_mcp as S  # noqa: E402


class Stub:
    def __init__(self, vec):
        self.vec = np.asarray(vec, dtype=np.float32)

    def embed_one(self, text):
        return self.vec


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="mx-auto-"))
    con = connect(tmp / "t.db")

    def unit(x):
        v = np.asarray(x, dtype=np.float32)
        return v / (np.linalg.norm(v) or 1.0)

    q = unit([1, 0, 0])
    old = S.ENGINE.embedder
    try:
        S.ENGINE.embedder = Stub(q)
        # 1 显式
        st, extra = S._auto_lane(con, "facts", "显式记住的一条", 0.5, "dsh", True)
        assert st == "active" and extra.get("explicit") == 1, (st, extra)
        # 2 导入
        st, _ = S._auto_lane(con, "facts", "导入的一条", 0.5, "import", False)
        assert st == "pending"
        # 3 长文
        st, extra = S._auto_lane(con, "facts", "长" * 1300, 0.5, "dsh", False)
        assert st == "pending" and extra.get("review") == "long"
        # 4 冲突带 0.88
        v88 = unit([0.88, 0.475, 0])  # cos ≈ 0.88 with [1,0,0]
        con.execute("INSERT INTO memories(id,text,scope,kind,source,created_at,updated_at,valid_from,status,vec,importance,decay_tier,stability,last_access,access_count,meta,pinned,core_slot,source_id,valid_to,superseded_by_id) "
                    "VALUES('m88','旧条','facts','fact','x',1,1,1,'active',?,0.5,60,60,0,0,'{}',0,'','',0,'')", (vec_to_blob(v88),))
        con.commit()
        st, extra = S._auto_lane(con, "facts", "疑似撞车", 0.5, "dsh", False)
        assert st == "pending" and extra.get("review") == "conflict" and extra["top_sim"] > 0.85, (st, extra)
        # 5 干净
        con.execute("DELETE FROM memories WHERE id='m88'")
        con.commit()
        st, extra = S._auto_lane(con, "facts", "全新一条", 0.5, "dsh", False)
        assert st == "active" and extra.get("auto_approved") == 1, (st, extra)
    finally:
        S.ENGINE.embedder = old
    con.close()
    print("auto-lane ok: 5 项全过")


if __name__ == "__main__":
    main()
