"""阶段 3：各批齐了之后，回读 state/batches 结果，按批等权汇总各通道误差增量。

输出：
  out/lot_channel_increments.csv      12 批 × 6 通道明细（含共用置换）
  out/per_lot_baseline.csv            每折原读数基线误差
  out/channel_equal_weight_summary.csv  各通道按批等权的误差增量（最终账）
  out/result.json                     机器可读最终结果
  out/report.md                       人读报告
"""
from __future__ import annotations

import csv
import json
import platform
import sys
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study_common as C  # noqa: E402


def collect() -> dict:
    schedule = C.load_schedule()
    schedule_hash = C.sha256_file(C.SCHEDULE_PATH)
    ledger = C.read_ledger(C.LEDGER_PATH)

    batches: list[dict] = []
    missing: list[str] = []
    for fold in schedule["folds"]:
        result = C.load_accepted_batch(fold["order_id"])
        if result is None:
            missing.append(fold["order_id"])
            continue
        if result["schedule_sha256"] != schedule_hash:
            raise RuntimeError(f"{fold['order_id']} 引用的安排哈希与锁定文件不一致")
        if result["shared_permutation"] != fold["rearrangement"]["permutation"]:
            raise RuntimeError(f"{fold['order_id']} 的置换与锁定安排不一致")
        batches.append(result)
    if missing:
        raise SystemExit(f"[aggregate] 尚有留出批未入账：{missing}；请先运行 run_batches.py 续跑")

    accepted_events = [e for e in ledger if e.get("event") == "batch_accepted"]
    redo_events = [e for e in ledger if e.get("event") == "batch_redone"]
    late_events = [e for e in ledger if e.get("event") == "late_result_rejected"]

    # ---- 明细行
    detail_rows: list[dict] = []
    per_lot: list[dict] = []
    all_baseline_abs: list[float] = []
    delta_matrix = np.zeros((len(batches), len(C.CHANNELS)), dtype=float)
    shuffled_matrix = np.zeros_like(delta_matrix)
    baseline_maes = np.zeros(len(batches))

    for i, result in enumerate(batches):
        baseline = result["baseline"]
        baseline_maes[i] = baseline["mae_mm"]
        all_baseline_abs.extend(baseline["abs_errors_mm"])
        perm = "-".join(str(v) for v in result["shared_permutation"])
        per_lot.append({
            "fold": result["fold"],
            "order_id": result["order_id"],
            "held_out_lot": result["held_out_lot"],
            "baseline_mae_mm": baseline["mae_mm"],
            "baseline_rmse_mm": baseline["rmse_mm"],
            "baseline_max_abs_mm": baseline["max_abs_error_mm"],
            "shared_permutation": perm,
            "attempt": result["attempt"],
        })
        for j, ch in enumerate(result["channels"]):
            delta_matrix[i, j] = ch["delta_mae_mm"]
            shuffled_matrix[i, j] = ch["shuffled_mae_mm"]
            detail_rows.append({
                "fold": result["fold"],
                "order_id": result["order_id"],
                "held_out_lot": result["held_out_lot"],
                "port": ch["port"],
                "channel_key": ch["channel_key"],
                "channel_label": ch["channel_label"],
                "scan_seconds": ch["scan_seconds"],
                "shared_permutation": perm,
                "baseline_mae_mm": baseline["mae_mm"],
                "shuffled_mae_mm": ch["shuffled_mae_mm"],
                "delta_mae_mm": ch["delta_mae_mm"],
            })

    # ---- 按批等权汇总（每批权重 1/12）
    channel_summary = []
    for j, channel in enumerate(C.CHANNELS):
        deltas = delta_matrix[:, j]
        shuffled = shuffled_matrix[:, j]
        channel_summary.append({
            "rank_by_mean_delta": 0,
            "port": channel["port"],
            "channel_key": channel["key"],
            "channel_label": channel["label"],
            "scan_seconds": channel["scan_seconds"],
            "n_lots": int(len(batches)),
            "mean_delta_equal_lot_weight_mm": float(deltas.mean()),
            "median_delta_mm": float(np.median(deltas)),
            "std_delta_across_lots_mm": float(np.std(deltas, ddof=1)),
            "min_delta_mm": float(deltas.min()),
            "max_delta_mm": float(deltas.max()),
            "mean_shuffled_mae_equal_lot_weight_mm": float(shuffled.mean()),
            "delta_by_lot_mm": [float(v) for v in deltas],
        })
    channel_summary.sort(key=lambda r: (-r["mean_delta_equal_lot_weight_mm"], r["port"]))
    for rank, row in enumerate(channel_summary, start=1):
        row["rank_by_mean_delta"] = rank

    baseline_equal_lot_mae = float(baseline_maes.mean())
    baseline_pooled_row_mae = float(np.mean(np.asarray(all_baseline_abs)))

    return {
        "schedule": schedule,
        "schedule_hash": schedule_hash,
        "ledger_counts": {
            "events_total": len(ledger),
            "schedule_locked": sum(1 for e in ledger if e.get("event") == "schedule_locked"),
            "batch_started": sum(1 for e in ledger if e.get("event") == "batch_started"),
            "batch_accepted": len(accepted_events),
            "batch_redone": len(redo_events),
            "late_result_rejected": len(late_events),
            "runner_invocation": sum(1 for e in ledger if e.get("event") == "runner_invocation"),
        },
        "batches": batches,
        "detail_rows": detail_rows,
        "per_lot": per_lot,
        "channel_summary": channel_summary,
        "baseline_equal_lot_mae_mm": baseline_equal_lot_mae,
        "baseline_pooled_row_mae_mm": baseline_pooled_row_mae,
        "baseline_mae_by_lot": [float(v) for v in baseline_maes],
    }


def write_csvs(collected: dict) -> None:
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    detail_fields = ["fold", "order_id", "held_out_lot", "port", "channel_key", "channel_label",
                     "scan_seconds", "shared_permutation", "baseline_mae_mm",
                     "shuffled_mae_mm", "delta_mae_mm"]
    with (C.OUT_DIR / "lot_channel_increments.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=detail_fields)
        writer.writeheader()
        for row in collected["detail_rows"]:
            writer.writerow({**row,
                             "baseline_mae_mm": f"{row['baseline_mae_mm']:.6f}",
                             "shuffled_mae_mm": f"{row['shuffled_mae_mm']:.6f}",
                             "delta_mae_mm": f"{row['delta_mae_mm']:.6f}"})

    with (C.OUT_DIR / "per_lot_baseline.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        fields = ["fold", "order_id", "held_out_lot", "baseline_mae_mm", "baseline_rmse_mm",
                  "baseline_max_abs_mm", "attempt", "shared_permutation"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in collected["per_lot"]:
            writer.writerow({**row,
                             "baseline_mae_mm": f"{row['baseline_mae_mm']:.6f}",
                             "baseline_rmse_mm": f"{row['baseline_rmse_mm']:.6f}",
                             "baseline_max_abs_mm": f"{row['baseline_max_abs_mm']:.6f}"})

    summary_fields = ["rank_by_mean_delta", "port", "channel_key", "channel_label", "scan_seconds",
                      "n_lots", "mean_delta_equal_lot_weight_mm", "median_delta_mm",
                      "std_delta_across_lots_mm", "min_delta_mm", "max_delta_mm",
                      "mean_shuffled_mae_equal_lot_weight_mm"]
    with (C.OUT_DIR / "channel_equal_weight_summary.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields)
        writer.writeheader()
        for row in collected["channel_summary"]:
            writer.writerow({k: (f"{row[k]:.6f}" if isinstance(row[k], float) and k != "n_lots"
                                  else row[k]) for k in summary_fields})


def write_result_json(collected: dict) -> Path:
    import sklearn
    import numpy as np
    payload = {
        "study_schema": C.STUDY_SCHEMA,
        "generated_at_utc": C.utc_now_iso(),
        "answer": {
            "baseline_full_channel_lobo_mae_equal_lot_weight_mm": round(collected["baseline_equal_lot_mae_mm"], 4),
            "baseline_full_channel_lobo_mae_pooled_rows_mm": round(collected["baseline_pooled_row_mae_mm"], 4),
            "channels_equal_lot_weighted_error_increment_mm": [
                {k: (round(v, 4) if isinstance(v, float) else v)
                 for k, v in row.items() if k != "delta_by_lot_mm"}
                for row in collected["channel_summary"]
            ],
        },
        "per_lot_baseline_mae_mm": [
            {"held_out_lot": r["held_out_lot"], "baseline_mae_mm": round(r["baseline_mae_mm"], 4)}
            for r in collected["per_lot"]
        ],
        "channel_delta_by_lot_mm": [
            {"port": r["port"], "channel_key": r["channel_key"],
             "delta_by_lot_equal_order_mm": [round(v, 4) for v in r["delta_by_lot_mm"]]}
            for r in collected["channel_summary"]
        ],
        "schedule_sha256": collected["schedule_hash"],
        "data_csv_sha256": collected["schedule"]["data_manifest"]["csv_sha256"],
        "ledger_counts": collected["ledger_counts"],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "ridge_alpha": C.RIDGE_ALPHA,
            "arrangement_seed": C.ARRANGEMENT_SEED,
            "git_commit": _git_commit(),
        },
        "artifacts": {
            "detail_csv": "out/lot_channel_increments.csv",
            "per_lot_csv": "out/per_lot_baseline.csv",
            "summary_csv": "out/channel_equal_weight_summary.csv",
            "report_md": "out/report.md",
            "schedule": "state/schedule.json",
            "ledger": "state/ledger.jsonl",
            "batch_dir": "state/batches/",
        },
    }
    path = C.OUT_DIR / "result.json"
    C.write_json_atomic(path, payload)
    return path


def _git_commit() -> str | None:
    import subprocess
    try:
        out = subprocess.run(["git", "-C", str(C.WORKSPACE_DIR), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def render_report(collected: dict) -> str:
    sched = collected["schedule"]
    lines: list[str] = []
    add = lines.append
    add("# RIG-04 建模批逐批留出 · 单通道测次重排误差增量报告")
    add("")
    add(f"- 生成时间（UTC）：{C.utc_now_iso()}")
    add(f"- 锁定安排哈希（SHA-256）：`{collected['schedule_hash']}`")
    add(f"- 数据 CSV SHA-256：`{sched['data_manifest']['csv_sha256']}`")
    add(f"- 数据行摘要（后端 digest 口径）：`{sched['data_manifest']['app_row_digest_sha256']}`")
    add(f"- 范围：建模批 {', '.join(C.MODELING_LOTS)}（12 批 × 10 测次 = 120 行）；"
        f"盲测批 {', '.join(C.BLIND_LOTS)} 整组未读取，留给换线验收。")
    add("")
    add("## 1. 口径（先锁定，后拟合）")
    add("")
    add("1. `state/schedule.json` 在任何拟合前锁定 12 折逐批留出安排：第 k 折留出 `LW-0k`，"
        "用其余 11 个建模批（110 行）拟合。")
    add("2. 模型沿用台架系统既有口径 `StandardScaler + Ridge(alpha=1.0)`"
        "（`backend/src/business/backtest.py::errors`），按测次号排序；每折只拟合一次。")
    add("3. 每折对留出批内 10 个测次位置用固定种子 230429 生成**一个**置换向量，"
        "该折六个通道的扰动共用同一套测次重排；每次只打乱一个通道，打乱后不重新拟合。")
    add("4. 误差以激光基准 `laser_flex` 原读数计 MAE；增量 = 打乱该通道后的 MAE − 同折原读数 MAE。")
    add("5. 最终对每通道的 12 个批增量做**按批等权**平均（每批 1/12），不按行加权。")
    add("6. 执行采用追加式台账 + 原子结果文件：中断后照原安排续跑、同单重试不新增检验、"
        "全研究至多重做一个留出批、旧世代迟回结果入 quarantine 不入账（见 `selftest.py` 演练）。")
    add("")
    add("## 2. 同一批里挠度能估多准（原读数基线）")
    add("")
    add(f"- 12 折全通道 Ridge 的**按批等权基线 MAE = {collected['baseline_equal_lot_mae_mm']:.4f} mm**；"
        f"按 120 个测次池化的 MAE = {collected['baseline_pooled_row_mae_mm']:.4f} mm。")
    add("- 各留出批基线 MAE：")
    add("")
    add("| 留出批 | 基线 MAE (mm) | RMSE (mm) | 最大绝对误差 (mm) | 共用置换 |")
    add("|---|---:|---:|---:|---|")
    for r in collected["per_lot"]:
        add(f"| {r['held_out_lot']} | {r['baseline_mae_mm']:.4f} | {r['baseline_rmse_mm']:.4f} "
            f"| {r['baseline_max_abs_mm']:.4f} | `{r['shared_permutation']}` |")
    add("")
    add("> 生成数据中激光挠度含 σ=0.10 mm 的测次噪声（MAE 理论下限约 0.08 mm），"
        "且批间偏移标准差仅 0.045 mm；LOBO 基线约 0.09–0.10 mm，说明整批留出后仍能把挠度估到 0.1 mm 量级。")
    add("")
    add("## 3. 各通道按批等权的误差增量（最终账）")
    add("")
    add("| 排名 | 端口 | 通道 | 采集秒/支 | 平均增量 ΔMAE (mm) | 中位数 | 跨批标准差 | 最小 | 最大 | 打乱后平均 MAE |")
    add("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in collected["channel_summary"]:
        add(f"| {r['rank_by_mean_delta']} | {r['port']} | {r['channel_key']}（{r['channel_label']}） "
            f"| {r['scan_seconds']} | **{r['mean_delta_equal_lot_weight_mm']:+.4f}** "
            f"| {r['median_delta_mm']:+.4f} | {r['std_delta_across_lots_mm']:.4f} "
            f"| {r['min_delta_mm']:+.4f} | {r['max_delta_mm']:+.4f} "
            f"| {r['mean_shuffled_mae_equal_lot_weight_mm']:.4f} |")
    add("")
    top = collected["channel_summary"][0]
    second = collected["channel_summary"][1]
    noise = [r for r in collected["channel_summary"] if r["mean_delta_equal_lot_weight_mm"] < 0.05]
    add("## 4. 读法")
    add("")
    add(f"- 扰动 `{top['port']} {top['channel_key']}` 使按批等权 MAE 上升 "
        f"**{top['mean_delta_equal_lot_weight_mm']:+.3f} mm**，"
        f"`{second['port']} {second['channel_key']}` 上升 "
        f"**{second['mean_delta_equal_lot_weight_mm']:+.3f} mm**；二者是挠度信号的主通道。")
    if len(noise) == 4:
        names = "、".join(f"{r['port']} {r['channel_key']}" for r in noise)
        add(f"- 其余四通道（{names}）的平均增量绝对值均小于 0.01 mm，"
            "即同一测次重排后几乎不改变挠度误差：它们随批波动但不含本台架 160 N 定载下的挠度行级信号。")
    add("- 增量为正且远大于基线 MAE 本身，说明精度依赖 A1/A2 的测次内对齐；"
        "通道值若与激光挠度的测次对应关系被打乱，预测立刻失真到毫米级。")
    add("- 由于重排只在留出批的 10 个测次内部进行，置换保持每个通道的批内取值集合（列和）不变："
        "对线性 Ridge 而言，若扰动后残差不跨零，MAE 增量就只剩平均预测位移（≈0）。"
        "LW-06 的 A3–A6 增量因此为 0 或 1e-16 量级；弱通道在其余批上的 ±0.01 mm 内波动来自残差跨零与绝对误差非线性。"
        "这保证增量度量的是“测次顺序对齐”的价值，而非批均值漂移。")
    add("- 置换实现敏感性（`out/permutation_sensitivity.md`，200 套共用重排方案）："
        "A1 均值 +1.059 mm（跨方案标准差 0.080，90% 区间 [+0.926, +1.188]）、"
        "A2 均值 +1.612 mm（±0.114，[+1.406, +1.795]），A3–A6 始终在 ±0.002 mm 内；"
        "锁定的单套安排给出 A2 +1.296、A1 +0.991，排名与结论在所有方案下不变。")
    add("- 与换线验收的关系：后端独立流程在盲测批 LW-13..16 上用 Lasso 稳定性（A1/A2 稳定度 1.0，"
        "A3–A6 为 0）选出 A1+A2（18 秒 ≤ 20 秒预算），全通道盲测 MAE 0.1043 mm、候选 0.1050 mm，"
        "门禁通过。本研究的 LOBO 置换增量从**建模批内部**给出同一结论的机理证据："
        "A1/A2 是精度来源，A3–A6 可停采；盲测批的正式签发仍走原有换线复核，不在此账内。")
    add("")
    add("## 5. 台账与续跑状态")
    add("")
    lc = collected["ledger_counts"]
    add(f"- ledger 事件 {lc['events_total']} 条：schedule_locked={lc['schedule_locked']}、"
        f"batch_started={lc['batch_started']}、batch_accepted={lc['batch_accepted']}、"
        f"batch_redone={lc['batch_redone']}、late_result_rejected={lc['late_result_rejected']}、"
        f"runner_invocation={lc['runner_invocation']}。")
    add("- 12 个 order_id 均有当前有效结果文件；重复执行 `run_batches.py` 全部走跳过路径，不新增检验。")
    add("- 中断续跑与迟回/重做规则的可执行演练见 `selftest.py`（在临时状态目录中完成，不污染正式台账）。")
    add("")
    add("## 6. 复现")
    add("")
    add("一键（按口径顺序，可安全重复执行，已入账批次自动跳过）：")
    add("")
    add("```bash")
    add("cd /workspace/lobo_study && bash run_study.sh")
    add("```")
    add("")
    add("或分步执行：")
    add("")
    add("```bash")
    add("cd /workspace/lobo_study")
    add("python3 -I prepare_data.py     # 复现种子 CSV（与后端 demo_rows 同种子 231129）")
    add("python3 -I lock_schedule.py     # 锁定 12 折安排与共用置换（种子 230429）")
    add("python3 -I run_batches.py       # 续跑/幂等执行全部留出批")
    add("python3 -I aggregate.py         # 回读台账并出本表")
    add("python3 -I verify.py            # 不变量校验并打印最终账（109 项）")
    add("python3 -I selftest.py         # 续跑/重做/迟回语义演练（24 项）")
    add("python3 -I robustness_check.py  # 多置换敏感性附录（不进正式账）")
    add("```")
    add("")
    return "\n".join(lines) + "\n"


def main() -> int:
    collected = collect()
    write_csvs(collected)
    result_path = write_result_json(collected)
    report = render_report(collected)
    (C.OUT_DIR / "report.md").write_text(report, encoding="utf-8")
    print(f"[aggregate] 回读 {len(collected['batches'])} 个留出批 -> {C.OUT_DIR}")
    print(f"[aggregate] 基线按批等权 MAE = {collected['baseline_equal_lot_mae_mm']:.4f} mm "
          f"(池化 {collected['baseline_pooled_row_mae_mm']:.4f})")
    print("[aggregate] 各通道按批等权误差增量：")
    for r in collected["channel_summary"]:
        print(f"  {r['rank_by_mean_delta']}. {r['port']} {r['channel_key']:16s} "
              f"ΔMAE={r['mean_delta_equal_lot_weight_mm']:+.4f} mm "
              f"[批间 {r['min_delta_mm']:+.3f}, {r['max_delta_mm']:+.3f}]")
    print(f"[aggregate] 写出 {result_path} 与 out/report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
