# 栎湾桨造·独木舟划桨挠度台架换线

用整批重采样和独立试制批的误差证据，制定划桨质检台的通道采集清单。

栎湾桨造装配与质检组 · 11 人，负责三款独木舟划桨的新桨定挠度试验。班组每次试制改用相同的 160 N 载荷压桨，逐支扫描六个候选通道，另用基准激光测量记录加载端挠度。换线前由台架员手工比较试制批数据，确定下一班的采集路线。

- 同一试制批内多支桨共享胶合、压模和含水条件，逐支随机拆分会高估泛化。
- 不同通道采集耗时不等，只挑相关系数最高的通道无法落实班组节拍。
- 精简通道可能对全体均值影响很小，却集中拖低某个试制批的挠度预测。

**上游** 读取 RIG-04 固定载荷试验的批号、六个候选通道和激光基准挠度。

**下游** 向台架维护班交接保留通道、可停采通道、误差门禁和完整签发状态。

## 业务接口

| 模块 | 接口 |
|---|---|
| 挠度测次批 | `GET /api/datasets` 查询，`POST /api/datasets` 按内容哈希登记 CSV |
| 通道精简复核 | `POST /api/runs` 提交异步计算，`GET /api/runs/{id}` 读取状态、结果和指标 |
| 采集通道决策 | `GET /api/domain/rig-refit/{run_id}` 提供下游结构化数据，`GET /api/runs/{id}/csv` 导出明细 |
| 台架换线单 | `POST /api/runs/{id}/review` 复核签发，`GET /api/runs/{id}/handoff.csv` 导出已签发项目 |
| 审计 | `GET /api/audit` 读取导入、计算、签发、退回记录 |

## 模型与输入

**按试制批 Bootstrap 的 Lasso 稳定性选择与 Ridge 盲测**

进行 80 轮有放回的建模批号抽样，整批拼接后标准化通道和目标，固定 L1 惩罚 0.14 拟合。以非零系数出现频次为稳定度，从频率至少 75% 的通道中枚举预算内组合，优先最大化稳定度之和，再比较绝对系数之和、采集耗时和端口号。分别用全通道和候选通道在建模组拟合标准化 Ridge，于独立整批盲测比较总体和单批 MAE。候选总体 MAE 上限 0.40 mm、最差单批上限 0.55 mm，较全通道的误差增量上限分别为 0.20 mm 和 0.35 mm，任一越线则维持全采。固定随机种子 230429，输入行按测次号排序。通道预算只能选择整数秒，输入不足、批号泄漏或无稳定通道时拒绝出单。

| CSV 字段 | 含义 | 格式 |
|---|---|---|
| `sample_id` | 测次编号 | text |
| `lot` | 试制批号 | text |
| `split` | 数据分组 | 建模 / 盲测 |
| `root_strain` | 桨柄根部应变（με） | 0–4000 |
| `neck_travel` | 过渡颈位移（mm） | 0–10 |
| `tip_accel` | 桨尖振动峰值（g） | 0–25 |
| `clamp_pressure` | 夹具气压（kPa） | 0–400 |
| `shop_temp` | 试验间温度（°C） | 5–45 |
| `return_current` | 回程电流（A） | 0–15 |
| `laser_flex` | 激光基准挠度（mm） | 0–40 |

运行参数 `scan_budget` 默认 20，范围 5–46。按端口计时，保留的候选通道耗时之和须落在预算内。

数据不足或输入口径不成立时，任务返回 `failed` 及诊断信息。演示使用固定种子；可用数据版本 SHA-256、运行参数与依赖版本复现。

## 启动

```bash
cp .env.example .env
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:19502/healthz
```

API `http://127.0.0.1:19502`，OpenAPI 入口 `/docs`，数据库端口 `18002`（loopback）。
网关、FastAPI、计算 worker、PostgreSQL 16、Redis 均由 Compose 管理。SQLAlchemy 负责持久化，scikit-learn/NumPy 与 SciPy 用于计算。

默认演示账号的邮箱为 `analyst@demo.local`、`reviewer@demo.local` 和 `viewer@demo.local`，统一密码 `Yangfan-demo-2026`。

| 角色 | 权限 |
|---|---|
| 分析员 `analyst` | 导入 CSV、提交计算、读取结果与导出 |
| 复核员 `reviewer` | 检查业务结果、签发或退回复核 |
| 观察员 `viewer` | 读取数据、计算、交接与审计 |

```bash
curl -fsS http://127.0.0.1:19502/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email":"analyst@demo.local","password":"Yangfan-demo-2026"}'
```

携带返回的 `token`，以 `Authorization: Bearer <token>` 访问业务接口。

## 演示班次

种子数据 `栎湾_RIG04_160N_换线评估_2026-11-29.csv` 的文件可从数据版本接口导出。

1. 08:10 台架员导出栎湾_RIG04_160N_换线评估_2026-11-29.csv。
2. 08:25 核对 LW-01 至 LW-12 为建模批，共 120 条，LW-13 至 LW-16 为盲测批，共 40 条。
3. 08:40 以每支 20 秒采集预算提交通道精简计算。
4. 08:45 检查 A1 与 A2 的稳定率和 4 个盲测批的误差增量。
5. 09:05 台架员向复核员交接 A1、A2 保留和其余端口停采意见。
6. 09:20 复核员逐一勾选 A1 至 A6 并签发，下一班按完整换线单更新采集表。

## 维护

- 在容器内重播 seed，执行 `docker compose exec -T backend python -m scripts.seed_demo`。同内容只登记一次。
- 本地开发可安装 `backend/requirements.txt`，进入 `backend/` 后为 API 与 worker 设置相同的数据库和 Redis 连接，再分别运行 `uvicorn src.main:app` 和 `python -m src.worker`。
- `backend/src/business` 存放数据生成、核心算法和业务交接，`models/routes/services` 管理存储、认证、任务和复核，`scripts/seed_demo.py` 与 `migrations` 负责初始化。
- `BACKEND_PORT`、`DB_PORT` 控制本机端口，`SEED_DEMO` 控制启动演示数据，`DB_PASSWORD` 和 `JWT_SECRET` 配置连接与签名。部署时使用独立签名密钥及数据库密码，并关闭演示数据。
- `Role`、`Stage`、`Decision` 位于 `src/constants/workflow.py`，用于 JWT、运行响应和复核接口。
- 停止本项目用 `docker compose down`，保留数据库与计算产物命名卷。

本项目采用 MIT 许可，详见 LICENSE。
