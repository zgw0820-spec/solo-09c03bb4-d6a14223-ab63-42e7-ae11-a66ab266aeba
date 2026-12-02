"""FastAPI 应用：泵站振动模型联合训练网页后端。

环境变量：
    FED_DB_PATH        SQLite 路径（默认 /data/federated.db）
    FED_WEIGHTS_DIR    权重文件目录（默认 /data/weights）
    FED_MERGE_DELAY    发布合并延迟秒数，便于演示“合并期间接纳更正”（默认 0）
    FED_PUBLISH_FAIL_ONCE  置 1 时下一次发布必定失败（用于失败重试演示，默认 0）
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .model import parse_weights
from .storage import Rejection, Store

# 容器内通过 ENV FED_DATA_DIR=/data 覆盖；本地裸跑默认使用工作目录下 ./data
DATA_DIR = Path(os.environ.get("FED_DATA_DIR", Path.cwd() / "data"))
DB_PATH = Path(os.environ.get("FED_DB_PATH", DATA_DIR / "federated.db"))
WEIGHTS_DIR = Path(os.environ.get("FED_WEIGHTS_DIR", DATA_DIR / "weights"))
MERGE_DELAY = float(os.environ.get("FED_MERGE_DELAY", "0"))

STATIC_DIR = Path(__file__).parent / "static"


def create_app(db_path: Path | str = DB_PATH,
               weights_dir: Path | str = WEIGHTS_DIR) -> FastAPI:
    app = FastAPI(title="泵站振动预测联合训练平台", version="1.0.0")
    store = Store(db_path, weights_dir)
    app.state.store = store

    def reject(exc: Rejection) -> HTTPException:
        return HTTPException(status_code=exc.http_status,
                             detail={"reason": exc.reason, "message": exc.detail})

    # ------------------------------------------------------------ 状态查询
    @app.get("/api/state")
    def get_state():
        current = store.current_round()
        rounds = []
        for r in store.list_rounds():
            latest = store.latest_accepted(r.round_no)
            rounds.append({
                "round_no": r.round_no,
                "status": r.status,
                "opened_at": r.opened_at,
                "sealed_at": r.sealed_at,
                "source_summary": r.source_summary,
                "report_count": len(store.list_reports(r.round_no)),
                "station_count": len(latest),
            })
        reports = [_report_dict(row) for row in store.list_reports(current.round_no)]
        rejections = [dict(r) for r in store.list_rejections()]
        return {
            "current_round": current.round_no,
            "current_status": current.status,
            "rounds": rounds,
            "reports": reports,
            "latest_accepted": {
                sid: _report_dict(row) for sid, row in
                store.latest_accepted(current.round_no).items()},
            "rejections": rejections,
            "merge_delay": MERGE_DELAY,
        }

    @app.get("/api/rounds/{round_no}/reports")
    def get_round_reports(round_no: int):
        try:
            store.get_round(round_no)
        except Rejection as exc:
            raise reject(exc) from exc
        return {"round_no": round_no,
                "reports": [_report_dict(r) for r in store.list_reports(round_no)],
                "latest_accepted": {
                    sid: _report_dict(row) for sid, row in
                    store.latest_accepted(round_no).items()}}

    # ------------------------------------------------------------ 权重下发
    @app.get("/api/rounds/current/weights")
    def download_current_weights():
        rnd = store.current_round()
        return _weight_file_response(rnd.round_no)

    @app.get("/api/rounds/{round_no}/weights")
    def download_round_weights(round_no: int):
        try:
            store.get_round(round_no)
        except Rejection as exc:
            raise reject(exc) from exc
        return _weight_file_response(round_no)

    def _weight_file_response(round_no: int) -> FileResponse:
        path = store.round_weight_path(round_no)
        if not path.exists():
            raise HTTPException(500, detail=f"轮次 {round_no} 的权重文件缺失")
        return FileResponse(
            path, media_type="application/octet-stream",
            filename=f"vib_weights_round{round_no}.npz",
            headers={"X-Round-No": str(round_no)})

    # ------------------------------------------------------------ 站点上报
    @app.post("/api/rounds/{round_no}/reports")
    async def upload_report(
        round_no: int,
        station_id: str = Form(...),
        revision: int = Form(..., ge=1),
        sample_count: int = Form(..., ge=1),
        weights: UploadFile = File(..., description="同结构 .npz 权重文件"),
    ):
        blob = await weights.read()
        # 结构错误也登记到退回记录（reason=bad_weight），再由存储层复校验
        try:
            parse_weights(blob)
        except ValueError as exc:
            store._log_rejection(round_no, station_id, revision,
                                 "bad_weight", f"权重校验失败: {exc}")
            raise HTTPException(422, detail={
                "reason": "bad_weight", "message": f"权重校验失败: {exc}"}) from exc
        try:
            row, action = store.submit_report(
                round_no, station_id, revision, sample_count, blob)
        except Rejection as exc:
            raise reject(exc) from exc
        return JSONResponse(
            status_code=200 if action == "duplicate" else 201,
            content={"action": action, "report": _report_dict(row),
                     "message": {
                         "created": "已接纳为新上报",
                         "superseded": "已接纳，并取代本站更小修订号的上报",
                         "duplicate": "原样重传，幂等处理，未重复计数",
                     }[action]})

    # ------------------------------------------------------------ 封轮发布
    @app.post("/api/rounds/current/publish")
    def publish_current():
        # 失败注入两种开关（演示用，失败一次后自动复位，不影响后续重试）：
        # 1) 环境变量 FED_PUBLISH_FAIL_ONCE=1（compose 配置后重建容器）
        # 2) 标志文件 <data_dir>/PUBLISH_FAIL_ONCE（运行中容器可直接 touch）
        flag_file = DATA_DIR / "PUBLISH_FAIL_ONCE"
        fail_once = (os.environ.get("FED_PUBLISH_FAIL_ONCE", "0") == "1"
                     or flag_file.exists())
        try:
            result = store.publish_round(
                merge_delay=MERGE_DELAY, fail_once=fail_once)
        except Rejection as exc:
            raise reject(exc) from exc
        except RuntimeError as exc:
            # 注入失败真正触发：复位一次性开关，现场保留、可直接重试
            os.environ["FED_PUBLISH_FAIL_ONCE"] = "0"
            flag_file.unlink(missing_ok=True)
            raise HTTPException(500, detail={
                "reason": "publish_failed",
                "message": f"发布失败，现行模型与本轮上报均保留，可重试: {exc}"}) from exc
        return {"action": "published", **result}

    @app.get("/api/health")
    def health():
        return {"status": "ok", "current_round": store.current_round().round_no}

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app


def _report_dict(row) -> dict:
    return {
        "id": row.id,
        "round_no": row.round_no,
        "station_id": row.station_id,
        "revision": row.revision,
        "sample_count": row.sample_count,
        "weight_sha256": row.weight_sha256,
        "weight_file": row.weight_file,
        "status": row.status,
        "created_at": row.created_at,
        "superseded_at": row.superseded_at,
    }


app = create_app()
