"""SQLite 持久化层：轮次、上报、退回记录 + 权重文件存储。

线程模型：FastAPI 在线程池中执行同步端点，因此用一把进程内锁串行化所有
写事务；SQLite 打开 ``check_same_thread=False`` 并配合短事务。
发布事务使用 ``BEGIN IMMEDIATE``，保证“发布生效前快照”的一致性：
快照之后才提交的更正不会被本轮合并，但会作为已接纳上报保留在已封轮次中。
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .model import ModelWeights, parse_weights

SCHEMA = """
CREATE TABLE IF NOT EXISTS rounds (
    round_no      INTEGER PRIMARY KEY,
    status        TEXT NOT NULL CHECK (status IN ('open', 'sealed')),
    opened_at     TEXT NOT NULL,
    sealed_at     TEXT,
    source_round  INTEGER,
    source_summary TEXT
);

CREATE TABLE IF NOT EXISTS reports (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    round_no        INTEGER NOT NULL,
    station_id      TEXT NOT NULL,
    revision        INTEGER NOT NULL CHECK (revision >= 1),
    sample_count    INTEGER NOT NULL CHECK (sample_count > 0),
    weight_sha256   TEXT NOT NULL,
    weight_file     TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('accepted', 'superseded')),
    created_at      TEXT NOT NULL,
    superseded_at   TEXT,
    UNIQUE (round_no, station_id, revision)
);

CREATE INDEX IF NOT EXISTS idx_reports_round
    ON reports (round_no, station_id, status, revision);

CREATE TABLE IF NOT EXISTS rejections (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    round_no     INTEGER,
    station_id   TEXT,
    revision     INTEGER,
    reason       TEXT NOT NULL,
    detail       TEXT,
    created_at   TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Rejection(Exception):
    """上报被退回。``reason`` 为稳定机器码，``detail`` 为中文说明。"""

    def __init__(self, reason: str, detail: str, http_status: int = 422):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail
        self.http_status = http_status

    def __str__(self) -> str:  # pragma: no cover - 仅调试用
        return f"{self.reason}: {self.detail}"


@dataclass(frozen=True)
class RoundInfo:
    round_no: int
    status: str
    opened_at: str
    sealed_at: str | None
    source_round: int | None
    source_summary: dict | None
    weight_path: Path


@dataclass(frozen=True)
class ReportRow:
    id: int
    round_no: int
    station_id: str
    revision: int
    sample_count: int
    weight_sha256: str
    weight_file: str
    status: str
    created_at: str
    superseded_at: str | None


class Store:
    def __init__(self, db_path: str | Path, weights_dir: str | Path):
        self.db_path = Path(db_path)
        self.weights_dir = Path(weights_dir)
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(SCHEMA)
        self._init_round_one()

    # ------------------------------------------------------------------ 基础
    def _init_round_one(self) -> None:
        with self._lock:
            row = self._conn.execute(
                "SELECT round_no FROM rounds WHERE round_no=1").fetchone()
            if row is None:
                from .model import initial_weights  # 避免循环导入
                w0 = initial_weights()
                blob = w0.to_npz_bytes()
                self._save_weight_file(1, "initial", blob)
                # 稳定下载路径 round_1/model.npz
                stable = self.round_weight_path(1)
                stable.parent.mkdir(parents=True, exist_ok=True)
                stable.write_bytes(blob)
                self._conn.execute(
                    "INSERT INTO rounds(round_no, status, opened_at) "
                    "VALUES (1, 'open', ?)", (utc_now_iso(),))

    def _save_weight_file(self, round_no: int, tag: str, data: bytes) -> str:
        digest = sha256_hex(data)
        # 内容寻址 + 业务前缀，便于人工辨认且天然去重
        rel = Path(f"round_{round_no}") / f"{tag}_{digest[:12]}.npz"
        full = self.weights_dir / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        if not full.exists():
            tmp = full.with_suffix(".npz.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, full)
        return str(rel)

    def weight_path(self, rel: str) -> Path:
        return self.weights_dir / rel

    def round_weight_path(self, round_no: int) -> Path:
        return self.weights_dir / f"round_{round_no}" / "model.npz"

    # ------------------------------------------------------------------ 查询
    def get_round(self, round_no: int) -> RoundInfo:
        row = self._conn.execute(
            "SELECT * FROM rounds WHERE round_no=?", (round_no,)).fetchone()
        if row is None:
            raise Rejection("round_not_found", f"轮次 {round_no} 不存在", 404)
        summary = json.loads(row["source_summary"]) if row["source_summary"] else None
        return RoundInfo(
            round_no=row["round_no"], status=row["status"],
            opened_at=row["opened_at"], sealed_at=row["sealed_at"],
            source_round=row["source_round"], source_summary=summary,
            weight_path=self.round_weight_path(row["round_no"]))

    def current_round(self) -> RoundInfo:
        row = self._conn.execute(
            "SELECT MAX(round_no) AS r FROM rounds").fetchone()
        return self.get_round(row["r"])

    def list_rounds(self) -> list[RoundInfo]:
        rows = self._conn.execute(
            "SELECT round_no FROM rounds ORDER BY round_no").fetchall()
        return [self.get_round(r["round_no"]) for r in rows]

    def list_reports(self, round_no: int) -> list[ReportRow]:
        rows = self._conn.execute(
            "SELECT * FROM reports WHERE round_no=? ORDER BY station_id, revision, id",
            (round_no,)).fetchall()
        return [ReportRow(**dict(r)) for r in rows]

    def latest_accepted(self, round_no: int) -> dict[str, ReportRow]:
        """各站在指定轮次中最新（修订号最大）的已接纳上报。"""
        rows = self._conn.execute(
            """SELECT r.* FROM reports r
               JOIN (SELECT station_id, MAX(revision) AS max_rev
                     FROM reports WHERE round_no=? AND status='accepted'
                     GROUP BY station_id) m
                 ON r.station_id=m.station_id AND r.revision=m.max_rev
               WHERE r.round_no=? AND r.status='accepted'""",
            (round_no, round_no)).fetchall()
        return {r["station_id"]: ReportRow(**dict(r)) for r in rows}

    def list_rejections(self, limit: int = 50) -> list[sqlite3.Row]:
        return list(self._conn.execute(
            "SELECT * FROM rejections ORDER BY id DESC LIMIT ?", (limit,)).fetchall())

    # ------------------------------------------------------------------ 上报
    def submit_report(self, round_no: int, station_id: str, revision: int,
                      sample_count: int, weight_bytes: bytes) -> tuple[ReportRow, str]:
        """接纳一次上报。

        :returns: ``(上报行, 动作)``，动作为 ``created`` / ``superseded`` /
            ``duplicate``（原样重传，幂等不重复计数）。
        :raises Rejection: 错轮、同号异文、字段非法等退回情形。
        """
        station_id = (station_id or "").strip()
        if not station_id:
            raise Rejection("invalid_station", "站号不能为空")
        if not isinstance(revision, int) or revision < 1:
            raise Rejection("invalid_revision", "修订号必须为 >=1 的整数")
        if not isinstance(sample_count, int) or sample_count <= 0:
            raise Rejection("invalid_sample_count", "样本数必须为正整数")
        try:
            parse_weights(weight_bytes)  # 结构校验，不通过直接退回
        except ValueError as exc:
            raise Rejection("bad_weight", f"权重校验失败: {exc}") from exc

        digest = sha256_hex(weight_bytes)
        with self._lock:
            current = self.current_round()
            if round_no != current.round_no:
                self._log_rejection(round_no, station_id, revision,
                                    "wrong_round",
                                    f"上报轮次 {round_no} 不是当前开放轮次 {current.round_no}")
                raise Rejection(
                    "wrong_round",
                    f"错轮退回：当前开放第 {current.round_no} 轮，收到第 {round_no} 轮上报", 409)

            existing = self._conn.execute(
                "SELECT * FROM reports WHERE round_no=? AND station_id=? AND revision=?",
                (round_no, station_id, revision)).fetchone()
            if existing is not None:
                if existing["weight_sha256"] == digest:
                    if existing["sample_count"] != sample_count:
                        self._log_rejection(
                            round_no, station_id, revision, "duplicate_conflict",
                            f"同修订号原样重传但样本数 {existing['sample_count']}->"
                            f"{sample_count} 不一致")
                        raise Rejection(
                            "duplicate_conflict",
                            "同站同修订号已存在且权重相同，但样本数不一致，退回", 409)
                    return ReportRow(**dict(existing)), "duplicate"
                self._log_rejection(
                    round_no, station_id, revision, "revision_conflict",
                    f"同修订号 {revision} 已存在不同权重 "
                    f"({existing['weight_sha256'][:12]} != {digest[:12]})")
                raise Rejection(
                    "revision_conflict",
                    f"同号异文退回：站 {station_id} 修订号 {revision} 已存在不同权重", 409)

            rel = self._save_weight_file(round_no, f"station_{station_id}_r{revision}",
                                         weight_bytes)
            now = utc_now_iso()
            cur = self._conn.execute(
                "INSERT INTO reports(round_no, station_id, revision, sample_count, "
                "weight_sha256, weight_file, status, created_at) "
                "VALUES (?,?,?,?,?,?,'accepted',?)",
                (round_no, station_id, revision, sample_count, digest, rel, now))
            new_row = ReportRow(**dict(self._conn.execute(
                "SELECT * FROM reports WHERE id=?", (cur.lastrowid,)).fetchone()))

            # 同站只保留一个 accepted：把该站更小修订号的已接纳上报置为 superseded
            self._conn.execute(
                "UPDATE reports SET status='superseded', superseded_at=? "
                "WHERE round_no=? AND station_id=? AND revision<? AND status='accepted'",
                (now, round_no, station_id, revision))
            action = "created" if revision == 1 else "superseded"
            return new_row, action

    def _log_rejection(self, round_no, station_id, revision, reason: str,
                       detail: str) -> None:
        self._conn.execute(
            "INSERT INTO rejections(round_no, station_id, revision, reason, detail, "
            "created_at) VALUES (?,?,?,?,?,?)",
            (round_no, station_id, revision, reason, detail, utc_now_iso()))

    # ------------------------------------------------------------------ 发布
    def publish_round(self, merge_delay: float = 0.0,
                      fail_once: bool = False) -> dict:
        """封轮发布。

        步骤（全部在同一把锁 + IMMEDIATE 事务内）：
        1. 取当前开放轮次，快照“发布生效前各站最新已接纳权重”；
        2. 不足两站 → 抛 ``Rejection``，不改动任何数据；
        3. （可选）``fail_once`` 在写盘前模拟崩溃，验证失败保留现场；
        4. 样本数加权平均 → 写新轮次模型、封旧轮、开新轮。
        ``merge_delay`` 用于实测“合并期间照常接纳更正”：延迟窗口内
        其他线程的上报会阻塞在锁上，按提交时刻决定纳入或留到下一轮。
        """
        with self._lock:
            current = self.current_round()
            if current.status != "open":  # 理论上不会发生，防御性检查
                raise Rejection("round_not_open", f"轮次 {current.round_no} 已封轮", 409)

            latest = self.latest_accepted(current.round_no)
            if len(latest) < 2:
                raise Rejection(
                    "insufficient_stations",
                    f"发布需要至少 2 个站点的已接纳上报，当前仅 {len(latest)} 个站")

            # 快照固定下来，之后到达的更正不影响本轮合并
            snapshot = [
                {"station_id": sid, "revision": row.revision,
                 "sample_count": row.sample_count,
                 "weight_sha256": row.weight_sha256,
                 "weight_file": row.weight_file}
                for sid, row in sorted(latest.items())
            ]
            if merge_delay:
                time.sleep(merge_delay)
            if fail_once:
                # 模拟合并/写盘阶段失败：异常在任何写操作之前抛出
                raise RuntimeError("注入的发布失败（fail_once）：合并中止，现场未改动")

            self._conn.execute("BEGIN IMMEDIATE")
            try:
                items: list[tuple[ModelWeights, int]] = []
                for item in snapshot:
                    w = parse_weights(
                        (self.weights_dir / item["weight_file"]).read_bytes())
                    items.append((w, item["sample_count"]))
                from .model import weighted_average
                merged = weighted_average(items)

                new_no = current.round_no + 1
                new_bytes = merged.to_npz_bytes()
                rel = self._save_weight_file(new_no, "model", new_bytes)
                # 同时给出稳定路径，方便网页/客户端直接下载
                stable = self.round_weight_path(new_no)
                stable.parent.mkdir(parents=True, exist_ok=True)
                stable.write_bytes((self.weights_dir / rel).read_bytes())
                now = utc_now_iso()
                summary = {
                    "published_round": current.round_no,
                    "total_samples": sum(i["sample_count"] for i in snapshot),
                    "stations": snapshot,
                    "weight_sha256": sha256_hex(new_bytes),
                }
                self._conn.execute(
                    "UPDATE rounds SET status='sealed', sealed_at=? WHERE round_no=?",
                    (now, current.round_no))
                self._conn.execute(
                    "INSERT INTO rounds(round_no, status, opened_at, source_round, "
                    "source_summary) VALUES (?,?,?,?,?)",
                    (new_no, "open", now, current.round_no, json.dumps(summary,
                                                                       ensure_ascii=False)))
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

            return {"sealed_round": current.round_no, "new_round": new_no,
                    "merged_weights": merged.as_dict(), "summary": summary}

    def close(self) -> None:
        self._conn.close()
