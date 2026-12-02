# RIG-04 建模批逐批留出 × 单通道测次重排 · 误差增量研究

对应工单：*有些通道随试制批一起变，想查在同一批里能把挠度估准多少。先锁定建模批的逐批留出安排，再用其余建模批拟合；每个留出批每次只打乱一个通道，与原读数比误差，各通道共用同一套测次重排；盲测批留给换线验收；中断后照原安排续跑，最多重做一个留出批，前一次迟回的结果不入账；同单重试不新增检验；各批齐了回读各通道按批等权的误差增量。*

## 最终答案（按批等权 ΔMAE，单位 mm）

模型：每折用其余 11 个建模批拟合 `StandardScaler + Ridge(alpha=1.0)`（与 `backend/src/business/backtest.py::errors` 同口径）；基线为留出批 10 个测次对 `laser_flex` 原读数的 MAE。

| 排名 | 端口 | 通道 | 采集秒/支 | 锁定重排下 ΔMAE（12 批等权） | 200 套重排敏感性均值 |
|---:|---|---|---:|---:|---:|
| 1 | A2 | `neck_travel` 过渡颈位移 | 10 | **+1.2963** | +1.612 ± 0.114 |
| 2 | A1 | `root_strain` 桨柄根部应变 | 8 | **+0.9911** | +1.059 ± 0.080 |
| 3 | A6 | `return_current` 回程电流 | 5 | +0.0003 | +0.0000 ± 0.0011 |
| 4 | A4 | `clamp_pressure` 夹具气压 | 7 | +0.0001 | +0.0002 ± 0.0003 |
| 5 | A3 | `tip_accel` 桨尖振动峰值 | 10 | +0.0000 | +0.0000 ± 0.0003 |
| 6 | A5 | `shop_temp` 试验间温度 | 6 | −0.0007 | −0.0000 ± 0.0007 |

- **同一批里的挠度估计精度**：12 折全通道 LOBO 基线 **批等权 MAE = 0.0954 mm**（池化 120 测次同为 0.0954 mm），逐批区间 0.0651–0.1361 mm，接近数据生成的 σ=0.10 mm 测次噪声下限。
- **通道依赖**：挠度精度几乎全部来自 A2 颈位移与 A1 根部应变；把任一个通道在批内的测次顺序打乱，MAE 立即上升约 1.0–1.3 mm（锁定方案），而 A3–A6 的扰动增量在 ±0.01 mm 以内。结论在 200 套共用重排方案下不变。
- 这与既有换线验收互相印证：后端官方流程在盲测批 LW-13..16 上得 A1/A2 稳定度 1.0、A3–A6 为 0，预算 20 秒下选 A1+A2（18 秒），盲测全通道 MAE 0.1043、候选 0.1050，门禁通过。**盲测批本研究全程未读取**，正式签发仍归原换线复核流程。

机器可读最终账：`out/result.json`；完整 72 行明细：`out/lot_channel_increments.csv`；人读报告：`out/report.md`。

## 目录与产物

```
lobo_study/
├── README.md                  # 本文件
├── run_study.sh               # 一键按口径顺序复现（幂等）
├── study_common.py            # 口径常量、数据复现、折内计算、原子发布、台账
├── prepare_data.py            # 复现种子 CSV（复用 backend demo_rows，种子 231129）+ 清单哈希
├── lock_schedule.py           # 阶段1：锁定 12 折安排与每折共用置换（种子 230429）
├── run_batches.py             # 阶段2：可续跑/幂等/限次重做的逐批执行器
├── aggregate.py               # 阶段3：回读批次结果 → CSV/result.json/report.md
├── verify.py                  # 109 项不变量校验（含独立复算与等权聚合核对）
├── selftest.py                # 24 项台账语义演练（临时目录，不污染正式账）
├── robustness_check.py        # 200 套共用重排敏感性附录（不进正式账）
├── data/
│   ├── 栎湾_RIG04_160N_换线评估_2026-11-29.csv   # 与后端种子同一生成器产出的 160 行 CSV
│   └── data_manifest.json     # CSV SHA-256、后端 digest 行摘要、批号/行数核对
├── state/
│   ├── schedule.json          # ★ 锁定的逐批留出安排（含每折 permutation、口径与续跑规则）
│   ├── schedule.csv           # 安排的人读表
│   ├── ledger.jsonl           # 追加式事件台账（schedule_locked/batch_started/batch_accepted/…）
│   ├── runner.log             # 执行日志
│   ├── batches/LOBO-LW-01..12.json   # 每批当前有效结果（原子发布，含摘要）
│   ├── batches/history/       # 重做时旧结果归档位（正式账未发生重做）
│   └── quarantine/            # 旧世代迟回结果隔离位（正式账无迟回）
└── out/
    ├── result.json                        # ★ 最终答案（机器可读）
    ├── channel_equal_weight_summary.csv   # ★ 各通道按批等权误差增量
    ├── lot_channel_increments.csv         # 12×6 明细（含每折共用置换与逐误差）
    ├── per_lot_baseline.csv               # 每折基线 MAE/RMSE/最大误差
    ├── report.md                          # 中文完整报告
    ├── permutation_sensitivity.csv/.json/.md  # 多置换敏感性附录
```

## 口径锁定要点（与工单逐条对应）

1. **先锁定安排**：`lock_schedule.py` 在任何拟合前写出 `state/schedule.json`（SHA-256 `ec24e4d2…ab4e4e`）。12 折按 LW-01→LW-12 顺序逐批留出，第 k 折训练集为其余 11 个建模批共 110 行；安排文件不可变，批次结果记录其哈希，续跑时哈希不符即拒。
2. **数据同源**：CSV 由仓库 `backend/src/business/demo.py::demo_rows`（`Random(231129)`）渲染，列序与摘要走 `backend/src/utils/csv_data.py` 的 `PROFILE` 列与 `digest()`；CSV SHA-256 `d07f04b7…fabf7e`，行摘要 `9541fae7…aac0ed`，与应用种子登记口径一致。
3. **盲测隔离**：加载器只取 `split=="建模"`；LW-13..LW-16 不出现在任何计算、结果或台账中。
4. **共用测次重排**：每折对留出批按 `sample_id` 排序的 10 个测次位置，用 `np.random.default_rng(230429)` 按折序抽取一个 0..9 排列（映射 `shuffled[i]=original[perm[i]]`）；该折 6 个通道的扰动引用**同一个 permutation**（见 `schedule.json` 与明细 CSV 的 `shared_permutation` 列）。
5. **单通道扰动 + 原读数比误差**：每折模型只拟合一次；扰动仅作用于留出批的一个特征列，不重拟合；`delta = MAE(打乱该通道) − MAE(原读数)`，MAE 对 `laser_flex`。
6. **按批等权回读**：`aggregate.py` 作为独立进程回读 `state/batches/*.json`（非内存），每通道取 12 个批增量的算术平均（各批均 10 行，等权即工单要求）。
7. **续跑/重试/迟回/重做**：
   - 每个留出批的单号固定为 `LOBO-<lot>`；结果经临时文件 `os.replace` 原子发布后才追加 `batch_accepted`；
   - 续跑跳过摘要校验通过的现有结果，中断残留 `.tmp` 启动时清理；同单再次执行只产生 `runner_invocation` 审计事件，**不新增 `batch_accepted` 检验**；
   - 全研究 `batch_redone` 额度为 1，重做前旧结果移入 `batches/history/`；
   - 发布带 `expected_attempt` 世代校验，旧 attempt 迟回结果转入 `quarantine/` 并记 `late_result_rejected`，当前账不动。
   - 上述语义由 `selftest.py` 在 `/tmp` 一次性目录中演练 24 项全部通过（含 4+8 分段续跑、三轮幂等、迟回拒收、重做后二次重做被拒）。

## 实际执行序列（本会话）

1. `prepare_data.py` → 复现并核对 160 行（建模 120 / 盲测 40）。
2. `lock_schedule.py` → 锁定 12 折与置换，台账记 `schedule_locked`。
3. `run_batches.py --max-pending 6` → 第一波入账 LW-01..LW-06（6 条 `batch_accepted`）。
4. `run_batches.py` → 照原安排续跑：跳过前 6 单，新入账 LW-07..LW-12。
5. `run_batches.py` → 同单重试：12 单全部跳过，0 新检验（仅 1 条 invocation 审计）。
6. `aggregate.py` → 回读 12 个批次出最终账；`verify.py` → 109 项检查全过；`selftest.py` → 24 项全过；`robustness_check.py 200` → 敏感性附录。

正式台账终态：`schedule_locked=1、batch_started=12、batch_accepted=12、batch_redone=0、late_result_rejected=0`（另有若干 `runner_invocation` 审计事件）。正式账未发生真实中断重做；中断续跑与异常记账规则由两段式执行 + 自测覆盖。

## 复现

```bash
cd /workspace/lobo_study
bash run_study.sh            # 全流程（已完成状态下安全重跑：锁定校验、批次跳过、结果重算）
# 或分步：
python3 -I prepare_data.py
python3 -I lock_schedule.py
python3 -I run_batches.py
python3 -I aggregate.py
python3 -I verify.py
python3 -I selftest.py
python3 -I robustness_check.py 200
```

环境：Python 3.11.2（`-I` 隔离模式）、numpy 2.2.6、scikit-learn 1.5.2、scipy 1.15.3；仅依赖仓库 `backend/` 中 `demo.py`、`sensors.py`、`profile.json`、`csv_data.py` 的数据与口径代码，不需要启动 Docker/PostgreSQL/Redis。

## 口径取舍说明

- **置换种子**：工单未另给种子，采用项目 README/profile 载明的固定种子 `230429`，并在锁定文件中逐折登记实际置换；任何重跑都得到同一套正式账。随机实现选 `numpy.random.default_rng`（与 `stability.py` 同一 RNG 风格）。
- **单套锁定 vs 多套平均**：工单要求“锁定安排”“共用同一套测次重排”，故正式账是锁定的单套置换；多套集成仅作 `out/permutation_sensitivity.*` 附录，用于证明排名与量级不依赖具体置换抽签。
- **模型**：本研究是通道扰动（置换重要性）分析，预测器沿用台架系统已有的标准化 Ridge(alpha=1.0)；不使用 Lasso 稳定性选择（那是换线候选通道枚举 + 盲测门禁的既有流程，属盲测验收路径）。
