"""端到端业务规则测试（无需 Docker，使用 FastAPI TestClient + 临时目录）。

覆盖：
1. 起始权重下载与结构校验；
2. 同站修订号覆盖（最大修订号生效，旧修订标记 superseded）；
3. 原样重传幂等只计一次；同号异文退回；
4. 错轮上报退回；
5. 不足两站发布被拒且现场保留；
6. 发布按样本数加权平均（独立复算核对数值）；
7. 合并期间接纳更正（并发交错），发布快照语义正确；
8. 发布失败（注入）保留现行模型与本轮上报，复位后重试成功；
9. 进程重启后状态完整，可继续上报/重试发布；
10. 封轮后旧轮上报退回、历史轮次权重与来源可查。
"""

from __future__ import annotations

import io
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import create_app  # noqa: E402
from app.model import (STRUCTURE_KEY, ModelWeights, fit_local,  # noqa: E402
                       initial_weights, parse_weights, weighted_average)


# --------------------------------------------------------------------- 辅助
def npz_blob(W, b) -> bytes:
    return ModelWeights(W=np.asarray(W, dtype=np.float64), b=float(b)).to_npz_bytes()


@pytest.fixture()
def client(tmp_path):
    app = create_app(db_path=tmp_path / "fed.db",
                     weights_dir=tmp_path / "weights")
    with TestClient(app) as c:
        yield c


def upload(client, round_no, station, revision, n, blob):
    return client.post(
        f"/api/rounds/{round_no}/reports",
        data={"station_id": station, "revision": str(revision),
              "sample_count": str(n)},
        files={"weights": ("w.npz", blob, "application/octet-stream")})


@pytest.fixture()
def station_weights():
    rng = np.random.default_rng(7)
    base = initial_weights()
    out = {}
    for sid in ("PS-01", "PS-02", "PS-03"):
        out[sid] = ModelWeights(W=base.W + rng.normal(0, 0.05, 4),
                                b=base.b + rng.normal(0, 0.02))
    return out


# --------------------------------------------------------------------- 测试
def test_01_initial_weights_download_and_structure(client):
    state = client.get("/api/state").json()
    assert state["current_round"] == 1
    assert state["current_status"] == "open"

    resp = client.get("/api/rounds/current/weights")
    assert resp.status_code == 200
    assert resp.headers["x-round-no"] == "1"
    w = parse_weights(resp.content)
    assert w.W.shape == (4,)
    # 落盘文件本身带结构键
    with np.load(io.BytesIO(resp.content)) as npz:
        assert str(npz["structure"]) == STRUCTURE_KEY


def test_02_bad_structure_is_rejected(client):
    buf = io.BytesIO()
    np.savez(buf, structure=np.array("other-model-v9"),
             W=np.zeros(4), b=np.array(0.0))
    resp = upload(client, 1, "PS-01", 1, 100, buf.getvalue())
    assert resp.status_code == 422
    assert resp.json()["detail"]["reason"] == "bad_weight"
    state = client.get("/api/state").json()
    assert state["reports"] == []
    assert state["rejections"][0]["reason"] == "bad_weight"


def test_03_same_station_max_revision_wins(client, station_weights):
    w1 = station_weights["PS-01"]
    r = upload(client, 1, "PS-01", 1, 100, w1.to_npz_bytes())
    assert r.status_code == 201 and r.json()["action"] == "created"

    w2 = ModelWeights(W=w1.W + 0.1, b=w1.b + 0.2)
    r = upload(client, 1, "PS-01", 2, 130, w2.to_npz_bytes())
    assert r.status_code == 201 and r.json()["action"] == "superseded"

    state = client.get("/api/state").json()
    statuses = {x["revision"]: x["status"] for x in state["reports"]}
    assert statuses == {1: "superseded", 2: "accepted"}
    latest = state["latest_accepted"]["PS-01"]
    assert latest["revision"] == 2 and latest["sample_count"] == 130

    # 乱序补一个更小的新修订号（r3 已存在时一般不会发生，但 r1 重传应被同号异文拦截）
    r = upload(client, 1, "PS-01", 1, 100,
               ModelWeights(W=w1.W + 0.9, b=0.0).to_npz_bytes())
    assert r.status_code == 409
    assert r.json()["detail"]["reason"] == "revision_conflict"


def test_04_identical_resend_is_idempotent(client, station_weights):
    blob = station_weights["PS-01"].to_npz_bytes()
    r1 = upload(client, 1, "PS-01", 1, 100, blob)
    assert r1.status_code == 201
    r2 = upload(client, 1, "PS-01", 1, 100, blob)
    assert r2.status_code == 200 and r2.json()["action"] == "duplicate"
    r3 = upload(client, 1, "PS-01", 1, 100, blob)
    assert r3.json()["action"] == "duplicate"

    state = client.get("/api/state").json()
    assert len(state["reports"]) == 1  # 原样重传只计一次

    # 同权重但样本数变了 → 退回，防止元数据篡改
    r4 = upload(client, 1, "PS-01", 1, 101, blob)
    assert r4.status_code == 409
    assert r4.json()["detail"]["reason"] == "duplicate_conflict"


def test_05_wrong_round_rejected(client):
    r = upload(client, 2, "PS-01", 1, 10, npz_blob(np.zeros(4), 0.0))
    assert r.status_code == 409
    assert r.json()["detail"]["reason"] == "wrong_round"
    rej = client.get("/api/state").json()["rejections"][0]
    assert rej["reason"] == "wrong_round"


def test_06_publish_needs_two_stations(client, station_weights):
    r = upload(client, 1, "PS-01", 1, 100,
               station_weights["PS-01"].to_npz_bytes())
    assert r.status_code == 201
    p = client.post("/api/rounds/current/publish")
    assert p.status_code == 422
    assert p.json()["detail"]["reason"] == "insufficient_stations"
    # 现场保留：仍是第 1 轮、上报仍在
    state = client.get("/api/state").json()
    assert state["current_round"] == 1
    assert len(state["reports"]) == 1


def test_07_publish_weighted_average_and_seal(client, station_weights):
    specs = [("PS-01", 100), ("PS-02", 160), ("PS-03", 90)]
    for sid, n in specs:
        r = upload(client, 1, sid, 1, n, station_weights[sid].to_npz_bytes())
        assert r.status_code == 201

    p = client.post("/api/rounds/current/publish")
    assert p.status_code == 200
    body = p.json()
    assert body["sealed_round"] == 1 and body["new_round"] == 2

    # 独立复算加权平均
    total = sum(n for _, n in specs)
    expect = weighted_average([(station_weights[s], n) for s, n in specs])
    got = parse_weights(client.get("/api/rounds/2/weights").content)
    np.testing.assert_allclose(got.W, expect.W, rtol=1e-12)
    assert got.b == pytest.approx(expect.b, rel=1e-12)
    np.testing.assert_allclose(
        got.W, sum(station_weights[s].W * n for s, n in specs) / total, rtol=1e-12)

    state = client.get("/api/state").json()
    assert state["current_round"] == 2 and state["current_status"] == "open"
    r1 = next(r for r in state["rounds"] if r["round_no"] == 1)
    assert r1["status"] == "sealed"
    # 发布来源记录在新开启的第 2 轮上（source_round 指向第 1 轮）
    r2 = next(r for r in state["rounds"] if r["round_no"] == 2)
    src = r2["source_summary"]
    assert src["published_round"] == 1
    assert [x["station_id"] for x in src["stations"]] == ["PS-01", "PS-02", "PS-03"]
    assert all(x["revision"] == 1 for x in src["stations"])
    assert src["total_samples"] == 350

    # 旧轮权重（初始模型）与新轮权重都可下载
    old = parse_weights(client.get("/api/rounds/1/weights").content)
    np.testing.assert_allclose(old.W, initial_weights().W)


def test_08_correction_before_effective_point_is_merged(tmp_path,
                                                         station_weights):
    """场景 A：更正赶在发布快照生效前完成接纳 → 合并采用最大修订号。

    屏障保证两个线程同时起跑；更正线程先抢锁并快速完成，发布线程
    随后才取快照。
    """
    from app.storage import Store
    d = tmp_path / "db8a"
    store = Store(d / "fed.db", d / "weights")
    try:
        w1, w2 = station_weights["PS-01"], station_weights["PS-02"]
        store.submit_report(1, "PS-01", 1, 100, w1.to_npz_bytes())
        store.submit_report(1, "PS-02", 1, 160, w2.to_npz_bytes())
        w1_new = ModelWeights(W=w1.W + 0.07, b=w1.b + 0.05)
        box = {}

        def correct():
            ready.wait()       # 等主线程同时放行两个线程
            box["correct"] = store.submit_report(
                1, "PS-01", 2, 120, w1_new.to_npz_bytes())
            done.set()         # 更正完成接纳后再通知发布线程取快照

        def publish():
            ready.wait()
            done.wait(timeout=5)
            box["publish"] = store.publish_round(merge_delay=0.0)

        ready = threading.Event()
        done = threading.Event()
        threads = [threading.Thread(target=correct),
                   threading.Thread(target=publish)]
        for t in threads:
            t.start()
        ready.set()  # 同时起跑；publish 会阻塞到更正落库
        for t in threads:
            t.join(timeout=10)

        assert box["correct"][1] == "superseded"
        used = {(x["station_id"], x["revision"], x["sample_count"])
                for x in box["publish"]["summary"]["stations"]}
        assert used == {("PS-01", 2, 120), ("PS-02", 1, 160)}
        latest = store.latest_accepted(1)
        assert latest["PS-01"].revision == 2
        expect = weighted_average([(w1_new, 120), (w2, 160)])
        # 比对落盘的全精度权重（接口返回的 merged_weights 仅保留 6 位小数）
        got = parse_weights(store.round_weight_path(2).read_bytes())
        np.testing.assert_allclose(got.W, expect.W, rtol=1e-12)
        assert got.b == pytest.approx(expect.b, rel=1e-12)
    finally:
        store.close()


def test_08b_correction_after_snapshot_is_rejected_but_data_kept(
        tmp_path, station_weights):
    """场景 B：发布先取快照并封轮，合并期间到达的更正被错轮退回。

    发布线程在锁内 sleep 模拟合并窗口；更正/新站上报阻塞在锁上，
    获锁时轮次已封 → 错轮退回并写入 rejections，封轮前数据完好。
    """
    from app.storage import Rejection, Store
    d = tmp_path / "db8b"
    store = Store(d / "fed.db", d / "weights")
    try:
        w1, w2, w3 = (station_weights["PS-01"], station_weights["PS-02"],
                      station_weights["PS-03"])
        store.submit_report(1, "PS-01", 1, 100, w1.to_npz_bytes())
        store.submit_report(1, "PS-02", 1, 160, w2.to_npz_bytes())
        box = {}

        def publish():
            box["publish"] = store.publish_round(merge_delay=1.0)

        def late_correction():
            time.sleep(0.3)
            try:
                store.submit_report(
                    1, "PS-01", 2, 120,
                    ModelWeights(W=w1.W + 0.1, b=0.1).to_npz_bytes())
            except Rejection as exc:
                box["rejection"] = exc

        def late_new_station():
            time.sleep(0.45)
            try:
                store.submit_report(1, "PS-03", 1, 90, w3.to_npz_bytes())
            except Rejection as exc:
                box["rejection3"] = exc

        threads = [threading.Thread(target=publish),
                   threading.Thread(target=late_correction),
                   threading.Thread(target=late_new_station)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert box["rejection"].reason == "wrong_round"
        assert box["rejection3"].reason == "wrong_round"
        used = {(x["station_id"], x["revision"]) for x in
                box["publish"]["summary"]["stations"]}
        assert used == {("PS-01", 1), ("PS-02", 1)}
        # 封轮前的已接纳数据完好；第 2 轮已开放且为空
        assert set(store.latest_accepted(1)) == {"PS-01", "PS-02"}
        assert store.current_round().round_no == 2
        assert store.list_reports(2) == []
        expect = weighted_average([(w1, 100), (w2, 160)])
        got = parse_weights(store.round_weight_path(2).read_bytes())
        np.testing.assert_allclose(got.W, expect.W, rtol=1e-12)
        assert got.b == pytest.approx(expect.b, rel=1e-12)
    finally:
        store.close()


def test_09_publish_failure_keeps_state_then_retry_succeeds(tmp_path,
                                                            station_weights):
    from app.storage import Store
    store = Store(tmp_path / "db3" / "fed.db", tmp_path / "db3" / "weights")
    try:
        store.submit_report(1, "PS-01", 1, 100,
                            station_weights["PS-01"].to_npz_bytes())
        store.submit_report(1, "PS-02", 1, 160,
                            station_weights["PS-02"].to_npz_bytes())
        before_files = sorted(p.name for p in
                              (tmp_path / "db3" / "weights").rglob("*") if p.is_file())

        with pytest.raises(RuntimeError):
            store.publish_round(fail_once=True)

        # 现行模型与本轮上报完整保留
        cur = store.current_round()
        assert cur.round_no == 1 and cur.status == "open"
        assert len(store.latest_accepted(1)) == 2
        after_files = sorted(p.name for p in
                             (tmp_path / "db3" / "weights").rglob("*") if p.is_file())
        assert before_files == after_files  # 没有留下半成品文件

        # 复位后重试成功
        result = store.publish_round(fail_once=False)
        assert result["new_round"] == 2
        assert store.current_round().round_no == 2
    finally:
        store.close()


def test_09b_http_publish_failure_then_retry(client, station_weights,
                                             monkeypatch):
    """API 层失败注入：首次发布 500 且现场保留，开关复位后重试成功。"""
    upload(client, 1, "PS-01", 1, 100,
           station_weights["PS-01"].to_npz_bytes())
    upload(client, 1, "PS-02", 1, 160,
           station_weights["PS-02"].to_npz_bytes())

    monkeypatch.setenv("FED_PUBLISH_FAIL_ONCE", "1")
    resp = client.post("/api/rounds/current/publish")
    assert resp.status_code == 500
    assert resp.json()["detail"]["reason"] == "publish_failed"
    # 开关已自动复位
    import os
    assert os.environ["FED_PUBLISH_FAIL_ONCE"] == "0"

    # 现场保留：仍是第 1 轮，重试成功
    assert client.get("/api/state").json()["current_round"] == 1
    again = client.post("/api/rounds/current/publish")
    assert again.status_code == 200
    assert again.json()["new_round"] == 2


def test_09c_flag_file_failure_injection(client, station_weights):
    """标志文件 /data/PUBLISH_FAIL_ONCE 同样触发一次性失败并自动清除。"""
    import app.main as main_mod
    upload(client, 1, "PS-01", 1, 100,
           station_weights["PS-01"].to_npz_bytes())
    upload(client, 1, "PS-02", 1, 160,
           station_weights["PS-02"].to_npz_bytes())
    flag = main_mod.DATA_DIR / "PUBLISH_FAIL_ONCE"
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.touch()
    resp = client.post("/api/rounds/current/publish")
    assert resp.status_code == 500
    assert not flag.exists()  # 自动复位
    assert client.get("/api/state").json()["current_round"] == 1
    ok = client.post("/api/rounds/current/publish")
    assert ok.status_code == 200 and ok.json()["new_round"] == 2


def test_10_restart_persistence_and_resume(tmp_path, station_weights):
    from app.storage import Store
    db = tmp_path / "db4" / "fed.db"
    wd = tmp_path / "db4" / "weights"
    store = Store(db, wd)
    store.submit_report(1, "PS-01", 1, 100,
                        station_weights["PS-01"].to_npz_bytes())
    store.submit_report(1, "PS-02", 1, 160,
                        station_weights["PS-02"].to_npz_bytes())
    # 模拟一次失败发布后进程退出（满足两站门槛，在写盘前注入失败）
    with pytest.raises(RuntimeError):
        store.publish_round(fail_once=True)
    store.close()

    # 新进程重新打开同一份数据
    store2 = Store(db, wd)
    try:
        assert store2.current_round().round_no == 1
        latest = store2.latest_accepted(1)
        assert latest["PS-01"].revision == 1
        assert latest["PS-02"].revision == 1
        # 重启后原样重传 PS-02：幂等只计一次，然后重试发布成功
        row, action = store2.submit_report(
            1, "PS-02", 1, 160, station_weights["PS-02"].to_npz_bytes())
        assert action == "duplicate"
        result = store2.publish_round()
        assert result["sealed_round"] == 1 and result["new_round"] == 2
    finally:
        store2.close()

    # 再重启：第 2 轮开放，可继续新一轮上报
    store3 = Store(db, wd)
    try:
        assert store3.current_round().round_no == 2
        row, action = store3.submit_report(
            2, "PS-01", 1, 110, station_weights["PS-01"].to_npz_bytes())
        assert action == "created" and row.round_no == 2
    finally:
        store3.close()


def test_11_reports_to_sealed_round_rejected_and_history_queryable(
        client, station_weights):
    upload(client, 1, "PS-01", 1, 100, station_weights["PS-01"].to_npz_bytes())
    upload(client, 1, "PS-02", 1, 160, station_weights["PS-02"].to_npz_bytes())
    client.post("/api/rounds/current/publish")

    # 封轮后向第 1 轮上报 → 错轮退回
    r = upload(client, 1, "PS-01", 2, 120,
               station_weights["PS-01"].to_npz_bytes())
    assert r.status_code == 409 and r.json()["detail"]["reason"] == "wrong_round"

    hist = client.get("/api/rounds/1/reports").json()
    assert len(hist["reports"]) == 2
    assert client.get("/api/rounds/99/weights").status_code == 404


def test_12_local_fit_and_full_flow_via_client(tmp_path, client):
    """用 examples 的本地训练路径生成权重，走完整 HTTP 流程并核对发布数值。"""
    rng = np.random.default_rng(11)
    datasets = {}
    for sid, n in (("PS-01", 80), ("PS-02", 120)):
        X = rng.normal(size=(n, 4))
        y = X @ np.array([0.4, 0.2, 0.1, 0.05]) + 0.3 + rng.normal(0, 0.1, n)
        datasets[sid] = (X, y, fit_local(X, y))

    for sid, (X, y, w) in datasets.items():
        r = upload(client, 1, sid, 1, len(y), w.to_npz_bytes())
        assert r.status_code == 201

    p = client.post("/api/rounds/current/publish").json()
    expect = weighted_average([(datasets["PS-01"][2], 80),
                               (datasets["PS-02"][2], 120)])
    got = parse_weights(client.get("/api/rounds/2/weights").content)
    np.testing.assert_allclose(got.W, expect.W, atol=1e-15)
    assert p["summary"]["total_samples"] == 200
