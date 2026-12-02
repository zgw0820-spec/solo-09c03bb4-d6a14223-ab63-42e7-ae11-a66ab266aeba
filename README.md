# 泵站振动预测模型 · 联合训练平台（联邦轮训）

多座泵站联合训练一套振动预测模型：**巡检样本留在各站，只上报同结构本地权重**。
平台用 FastAPI 提供联训网页，SQLite 持久化轮次与上报，按各站样本数加权平均合并权重。

## 一、业务规则与实现对照

| 规则 | 实现 |
| --- | --- |
| 站点下载本轮起始权重 | `GET /api/rounds/current/weights`（历史轮 `GET /api/rounds/{n}/weights`），返回 `.npz`，响应头带 `X-Round-No` |
| 上报轮次、站号、修订号、样本数、同结构本地权重 | `POST /api/rounds/{round}/reports`，`multipart/form-data` 字段 `station_id/revision/sample_count/weights` |
| 同站取最大修订号 | 新修订接纳后，该站同轮更小修订号自动置 `superseded`；合并只查各站 `MAX(revision)` 的 `accepted` 行 |
| 原样重传只计一次 | 权重按 SHA-256 内容寻址；同站同修订同哈希返回 `200 action=duplicate`，不新增记录；若同时篡改样本数则退回 `duplicate_conflict` |
| 错轮退回 | 上报轮次 ≠ 当前开放轮次 → `409 wrong_round`，写入 `rejections` 表 |
| 同号异文退回 | 同站同修订号但哈希不同 → `409 revision_conflict`，写入 `rejections` 表 |
| 至少两站才可发布 | 发布时最新已接纳站点数 < 2 → `422 insufficient_stations`，不改动任何数据 |
| 合并期间照常接纳更正 | 全局写锁 + 发布事务 `BEGIN IMMEDIATE`；快照在锁内固定，窗口内到达的更正按提交时刻：生效前完成则纳入，生效后获锁则错轮退回（数据不丢） |
| 按生效前各站最新已接纳权重、对应样本数加权平均 | `weighted_average`，快照（站号/修订/样本数/哈希）固化进新轮 `source_summary`，网页可展开查看所用站号与修订 |
| 发布成功即封轮、以新权重开下一轮 | 同一事务内：旧轮置 `sealed`、写 `round_{n+1}/model.npz`、插入开放的新轮 |
| 发布失败保留现行模型和本轮上报，重启可接着上报或重试 | 失败注入点在任何写操作之前；事务失败 ROLLBACK；全部状态在 SQLite + 权重文件，进程重启自动恢复 |

### 模型与权重结构

- 模型：4 维振动特征（振动有效值/峰值/转速/轴承温度）的线性回归 `y = W·x + b`
- 权重文件：NumPy `.npz`，固定键 `structure="vib-linreg-v1"`、`W(4,)`、`b()`
- 上报前严格校验结构键、形状、dtype、有限性，不符一律 `422 bad_weight` 退回并留痕
- 站端本地训练：岭回归闭式解（`app/model.py::fit_local`），样本不出站

### 存储布局

```
/data（compose 命名卷 fed_data）
├── federated.db            # rounds / reports / rejections 三张表（WAL 模式）
└── weights/
    ├── round_1/
    │   ├── model.npz                       # 该轮起始/发布权重的稳定下载路径
    │   ├── initial_<hash12>.npz            # 内容寻址归档
    │   └── station_PS-01_r1_<hash12>.npz   # 各站各修订上报原文
    └── round_2/model.npz ...
```

## 二、目录结构

```
app/
  model.py                # 模型结构、权重校验、加权平均、站端本地训练
  storage.py              # SQLite 持久化、上报接纳规则、封轮发布事务
  main.py                 # FastAPI 应用与全部 HTTP 接口
  static/index.html       # 联训网页（轮次状态/上报/发布/退回记录/发布来源）
examples/
  generate_sample_data.py # 生成三站巡检样例 CSV（构建镜像时也会执行）
  station_client.py       # 站端客户端：下载权重→本地训练→上报，仅依赖 numpy+标准库
tests/test_federated.py   # 14 项端到端规则测试（含并发交错、失败重试、重启持久化）
Dockerfile / docker-compose.yml / requirements.txt
```

## 三、启动方式（Docker Compose，带样例）

```bash
docker compose up --build -d
# 网页：http://localhost:8000/
# 健康检查：http://localhost:8000/api/health
```

镜像构建时已生成三站样例数据（`/srv/examples/data/*.csv`）。在容器内模拟各站：

```bash
docker compose exec fed-platform python examples/station_client.py \
  --base-url http://localhost:8000 --station PS-01 \
  --data examples/data/PS-01_inspection.csv --revision 1
docker compose exec fed-platform python examples/station_client.py \
  --base-url http://localhost:8000 --station PS-02 \
  --data examples/data/PS-02_inspection.csv --revision 1
# 原样重传（幂等）：加 --resend
# 更正（修订号递增，可配 --ridge 产生不同权重）：--revision 2 --ridge 0.5
# 网页上点“封轮发布”，或：
curl -X POST http://localhost:8000/api/rounds/current/publish
```

失败重试演示（一次性开关，失败后自动复位）：

```bash
docker compose exec fed-platform touch /data/PUBLISH_FAIL_ONCE
curl -X POST http://localhost:8000/api/rounds/current/publish   # 500，现场保留
curl -X POST http://localhost:8000/api/rounds/current/publish   # 重试成功
```

### 不用 Docker 的本地运行

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python examples/generate_sample_data.py
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## 四、HTTP 接口一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/state` | 当前轮次、全部轮次、本轮上报、各站最新已接纳、退回记录 |
| GET | `/api/rounds/current/weights` | 下载当前轮起始权重 |
| GET | `/api/rounds/{n}/weights` | 下载指定轮权重 |
| GET | `/api/rounds/{n}/reports` | 某轮全部上报与最新已接纳视图 |
| POST | `/api/rounds/{n}/reports` | 站点上报（表单 + `.npz` 文件） |
| POST | `/api/rounds/current/publish` | 封轮发布（不足两站/失败注入均保留现场） |
| GET | `/api/health` | 健康检查 |

退回响应统一形如 `4xx {"detail":{"reason":"wrong_round|revision_conflict|...","message":"..."}}`。

## 五、实测记录

> 交付环境无 Docker 守护进程，Dockerfile/Compose 已完整提供；以下用本机
> Python 3.11 + uvicorn 真实进程实测，自动化测试用 FastAPI TestClient。

### 自动化测试（`pytest tests/`，14 项全部通过）

1. 起始权重下载、结构键与形状校验；
2. 异结构权重 `422 bad_weight` 退回并留痕；
3. 同站修订号覆盖：旧修订 `superseded`，最大修订号生效；同号异文 `409`；
4. 原样重连幂等（连续两次均 `duplicate`，库中仅 1 条）；改样本数则 `409`；
5. 错轮上报 `409 wrong_round` 留痕；
6. 单站发布 `422 insufficient_stations`，现场不变；
7. 三站发布加权平均：独立复算与落盘权重逐元素一致（rtol 1e-12），封轮/开新轮/来源记录正确；
8. **更正与发布交错**：A) 更正先于快照生效 → 合并采用 r2 并按新样本数加权；B) 快照后获锁的更正/新站 → 错轮退回，封轮前数据完好、新轮为空；
9. 发布失败注入：写盘前抛错，轮次仍开放、上报完整、无半成品文件；复位后重试成功；
10. HTTP 层失败注入返回 500 且开关自动复位；
11. **重启持久化**：失败后关进程再开，同一份 SQLite/权重恢复现场，补报后发布成功，再次重启可在新轮继续上报；
12. 封轮后旧轮上报错轮退回；历史轮次权重与来源可查；
13. 站端岭回归训练权重走完整 HTTP 流程，发布数值独立复算一致。

### 真实进程端到端手测（uvicorn + `station_client.py`）

- 三站 r1 上报 → PS-01 原样重传返回 `duplicate`（200，未重复计数）；
- 错轮（向第 2 轮）上报 → `409 wrong_round`；
- PS-01 r2 更正 → r1 置 `superseded`；构造同号异文 → `409 revision_conflict`；
- 开 `FED_PUBLISH_FAIL_ONCE=1` 重启 → 发布 500，仍处第 1 轮、4 条上报完整、未生成 round_2 目录；
- 不带开关再重启 → 重试发布成功，第 1 轮封存、第 2 轮开放；
- 2 秒合并窗口内交错提交 PS-02 r2：获锁时已封轮，按错轮退回；发布来源为
  `PS-01 r2(n=120)、PS-02 r1(n=160)、PS-03 r1(n=90)`，共 370 样本，加权结果独立复算一致；
- 第 2 轮单站发布被拒，补齐三站后再次发布进入第 3 轮；
- 第三次重启后状态完整（第 3 轮开放、前两轮 sealed 且来源可查）；
- `GET /` 返回中文联训网页，可查看上报明细、退回记录与每轮发布所用站号/修订。

## 六、未完成项 / 已知边界

1. **本环境未实际执行 `docker compose build/up`**（无 Docker 守护进程）；
   Dockerfile、compose、healthcheck 与卷配置已写好，需在有 Docker 的机器上验证一次。
2. 当前为单进程部署（一把进程内锁串行化写事务 + SQLite WAL）；多副本水平扩展
   需改用数据库行锁/事务级互斥或引入分布式锁。
3. 权重为演示用小型线性模型（`.npz`）；接入真实振动网络时需同步扩展
   `STRUCTURE_KEY` 与 `parse_weights`，并建议增加上报大小限制和站号白名单/鉴权。
4. 接口暂未加认证鉴权与 HTTPS，联训网页为无依赖单页；生产部署需放反向代理后加鉴权。
5. 失败注入开关（环境变量/标志文件）是演示与演练设施，生产配置应保持关闭。
