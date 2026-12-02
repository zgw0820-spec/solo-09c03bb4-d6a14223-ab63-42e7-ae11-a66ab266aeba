"""站端客户端：样本不出站，本地训练后只上报权重。

流程（对应每个站点的一次轮次参与）：
1. 下载平台本轮起始权重（确认结构标识一致）；
2. 用本站巡检 CSV 在本地训练同结构模型；
3. 上报 轮次号 / 站号 / 修订号 / 样本数 / 本地权重 .npz；
4. 原样重传具备幂等性；修订号递增用于上报更正。

仅依赖标准库 + numpy，便于部署到泵站工控机：
    python examples/station_client.py --base-url http://localhost:8000 \
        --station PS-01 --data examples/data/PS-01_inspection.csv --revision 1
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np

# 让脚本在 examples/ 下直接运行时能导入 app.model
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.model import STRUCTURE_KEY, fit_local, parse_weights  # noqa: E402


def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    X = np.array([[float(r[k]) for k in
                   ("vibration_rms", "vibration_peak", "rpm", "bearing_temp")]
                  for r in rows])
    y = np.array([float(r["y_next"]) for r in rows])
    return X, y


def http_get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.read()


def http_post_files(url: str, fields: dict[str, str], file_field: str,
                    filename: str, blob: bytes) -> tuple[int, dict]:
    boundary = "----fedboundary" + uuid.uuid4().hex
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; "
                     f"name=\"{name}\"\r\n\r\n{value}\r\n".encode())
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; "
        f"filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        .encode())
    parts.append(blob)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def main() -> int:
    ap = argparse.ArgumentParser(description="泵站本地训练与权重上报客户端")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--station", required=True, help="站号，如 PS-01")
    ap.add_argument("--data", required=True, type=Path, help="本站巡检 CSV（留站）")
    ap.add_argument("--revision", type=int, default=1, help="修订号，更正时递增")
    ap.add_argument("--round", type=int, default=None,
                    help="指定轮次号，缺省使用平台当前开放轮次")
    ap.add_argument("--resend", action="store_true",
                    help="只重传上一次生成的权重文件，验证原样重传幂等")
    ap.add_argument("--ridge", type=float, default=1e-3,
                    help="岭回归正则系数；更正时可调大/调小以产生不同本地权重")
    ap.add_argument("--out", default=Path(__file__).parent / "local_weights",
                    type=Path, help="站端本地权重输出目录（不上传样本）")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    weight_path = args.out / f"{args.station}_r{args.revision}.npz"

    if args.resend:
        if not weight_path.exists():
            print(f"[错误] 找不到待重传文件 {weight_path}，请先正常训练一次")
            return 2
        blob = weight_path.read_bytes()
        # 样本数以文件配套记录为准（重传必须保持一致）
        meta = json.loads(weight_path.with_suffix(".json").read_text())
        sample_count = meta["sample_count"]
        print(f"[站端] 原样重传 {weight_path.name}（sha256 不变）")
    else:
        X, y = load_csv(args.data)
        weights = fit_local(X, y, ridge=args.ridge)
        blob = weights.to_npz_bytes()
        weight_path.write_bytes(blob)
        weight_path.with_suffix(".json").write_text(json.dumps(
            {"station": args.station, "revision": args.revision,
             "sample_count": len(y), "structure": STRUCTURE_KEY,
             "ridge": args.ridge,
             "weights": weights.as_dict()}, ensure_ascii=False, indent=2))
        sample_count = len(y)
        print(f"[站端] 本地训练完成：{sample_count} 条样本（ridge={args.ridge}），"
              f"权重已保存 {weight_path}")

    # 1. 下载起始权重并核对结构（结构不符则拒绝训练结果外发）
    start_blob = http_get(f"{args.base_url}/api/rounds/current/weights")
    start = parse_weights(start_blob)
    print(f"[站端] 起始权重结构校验通过: {STRUCTURE_KEY}, b={start.b:.4f}")

    # 2. 上报
    state = json.loads(http_get(f"{args.base_url}/api/state").decode())
    round_no = args.round if args.round is not None else state["current_round"]
    status, body = http_post_files(
        f"{args.base_url}/api/rounds/{round_no}/reports",
        fields={"station_id": args.station, "revision": str(args.revision),
                "sample_count": str(sample_count)},
        file_field="weights", filename=weight_path.name, blob=blob)
    if 200 <= status < 300:
        print(f"[平台] 上报成功 ({status})：{body['message']}，动作={body['action']}")
        return 0
    detail = body.get("detail", body)
    print(f"[平台] 上报被退回 ({status})：{detail.get('message', detail)}")
    return 1


if __name__ == "__main__" and __package__ is None:
    sys.exit(main())
