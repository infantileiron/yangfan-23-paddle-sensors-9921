"""只读校验：核对最终产物满足任务口径的全部不变量，并打印最终账。

用法：python3 -I verify.py
退出码 0 表示全部通过。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study_common as C  # noqa: E402
import aggregate as A  # noqa: E402

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" —— {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


def main() -> int:
    collected = A.collect()  # 回读并做摘要校验（缺批会直接报错）
    result_json = json.loads((C.OUT_DIR / "result.json").read_text(encoding="utf-8"))

    # 1. 安排与批次覆盖
    schedule = C.load_schedule()
    check("锁定安排含 12 折", len(schedule["folds"]) == 12)
    check("留出批恰为 LW-01..LW-12",
          [f["held_out_lot"] for f in schedule["folds"]] == C.MODELING_LOTS)
    check("盲测批未进入安排",
          all(f["held_out_lot"] not in C.BLIND_LOTS for f in schedule["folds"]))
    accepted = [e for e in C.read_ledger() if e.get("event") == "batch_accepted"]
    check("台账 batch_accepted 恰为 12 条", len(accepted) == 12, f"actual={len(accepted)}")

    # 2. 每批结果文件、摘要、安排哈希
    data = C.ModelingData.load()
    for fold in schedule["folds"]:
        r = C.load_accepted_batch(fold["order_id"])
        check(f"{fold['order_id']} 结果可读且摘要有效", r is not None)
        if r is None:
            continue
        check(f"{fold['order_id']} 安排哈希一致",
              r["schedule_sha256"] == C.sha256_file(C.SCHEDULE_PATH))
        check(f"{fold['order_id']} 每折恰 6 个通道", len(r["channels"]) == 6)
        check(f"{fold['order_id']} 六通道共用同一置换且与锁定安排一致",
              r["shared_permutation"] == fold["rearrangement"]["permutation"]
              and sorted(r["shared_permutation"]) == list(range(10)))
        # 独立复算该批，防止计算与入账不一致
        recomputed = C.compute_batch_result(schedule, fold, data, attempt=r["attempt"])
        for j, key in enumerate(C.CHANNEL_KEYS):
            a = r["channels"][j]["delta_mae_mm"]
            b = recomputed["channels"][j]["delta_mae_mm"]
            if abs(a - b) > 1e-12:
                check(f"{fold['order_id']} {key} 增量可复算", False, f"{a!r} != {b!r}")
                break
        else:
            check(f"{fold['order_id']} 全部通道增量可独立复算", True)

    # 3. 明细 CSV 的共用置换与等权聚合
    with (C.OUT_DIR / "lot_channel_increments.csv").open(encoding="utf-8-sig") as fh:
        detail = list(csv.DictReader(fh))
    check("明细行数 = 12×6 = 72", len(detail) == 72, f"actual={len(detail)}")
    for lot in C.MODELING_LOTS:
        rows = [r for r in detail if r["held_out_lot"] == lot]
        perms = {r["shared_permutation"] for r in rows}
        check(f"{lot} 六行共用置换", len(rows) == 6 and len(perms) == 1)

    with (C.OUT_DIR / "channel_equal_weight_summary.csv").open(encoding="utf-8-sig") as fh:
        summary_rows = list(csv.DictReader(fh))
    check("汇总含 6 通道", len(summary_rows) == 6)
    full_precision = {r["channel_key"]: r for r in collected["channel_summary"]}
    for row in summary_rows:
        key = row["channel_key"]
        lot_deltas = np.array([float(r["delta_mae_mm"]) for r in detail
                               if r["channel_key"] == key])
        equal_mean_from_detail_csv = lot_deltas.mean()
        # 明细与汇总均按 6 位小数写出，双重舍入后均值差不超过约 1.5e-6
        check(f"{key} 汇总值=12 批等权均值（CSV 舍入容差）",
              abs(float(row["mean_delta_equal_lot_weight_mm"]) - equal_mean_from_detail_csv) < 2e-6,
              f"csv={row['mean_delta_equal_lot_weight_mm']} recomputed_from_detail={equal_mean_from_detail_csv:.6f}")
        check(f"{key} 汇总值与回读全精度账一致",
              abs(float(row["mean_delta_equal_lot_weight_mm"])
                  - full_precision[key]["mean_delta_equal_lot_weight_mm"]) < 6e-7)
        check(f"{key} 批数=12", int(row["n_lots"]) == 12)

    # 4. result.json 与汇总一致
    json_channels = {c["channel_key"]: c for c in result_json["answer"]["channels_equal_lot_weighted_error_increment_mm"]}
    for row in summary_rows:
        key = row["channel_key"]
        check(f"result.json 含 {key} 且数值一致(4位)",
              key in json_channels
              and abs(json_channels[key]["mean_delta_equal_lot_weight_mm"]
                      - round(float(row["mean_delta_equal_lot_weight_mm"]), 4)) < 1e-9)
    check("result.json 基线 MAE 与回读一致(4位)",
          abs(result_json["answer"]["baseline_full_channel_lobo_mae_equal_lot_weight_mm"]
              - round(collected["baseline_equal_lot_mae_mm"], 4)) < 1e-9)

    # 5. 业务结论稳健性（锁定单置换下的量级关系）
    by_key = {r["channel_key"]: r for r in collected["channel_summary"]}
    check("A2 neck_travel 增量为正且 > 0.3 mm",
          by_key["neck_travel"]["mean_delta_equal_lot_weight_mm"] > 0.3,
          f"{by_key['neck_travel']['mean_delta_equal_lot_weight_mm']:+.4f}")
    check("A1 root_strain 增量为正且 > 0.3 mm",
          by_key["root_strain"]["mean_delta_equal_lot_weight_mm"] > 0.3,
          f"{by_key['root_strain']['mean_delta_equal_lot_weight_mm']:+.4f}")
    noise_ok = all(abs(by_key[k]["mean_delta_equal_lot_weight_mm"]) < 0.05
                   for k in ("tip_accel", "clamp_pressure", "shop_temp", "return_current"))
    check("A3–A6 平均增量绝对值均 < 0.05 mm", noise_ok)
    check("基线按批等权 MAE 在 0.05–0.20 mm 合理区间",
          0.05 < collected["baseline_equal_lot_mae_mm"] < 0.20,
          f"{collected['baseline_equal_lot_mae_mm']:.4f}")

    # 6. 数据边界：入账批次只涉及建模批
    check("所有入账批次均为建模批",
          {r["held_out_lot"] for r in collected["per_lot"]} == set(C.MODELING_LOTS))
    check("数据清单含 4 个盲测批但研究未使用",
          result_json["data_csv_sha256"] == schedule["data_manifest"]["csv_sha256"]
          and len(schedule["scope"]["excluded_blind_lots"]) == 4)

    print("\n================ 最终账（按批等权 ΔMAE，mm） ================")
    print(f"基线全通道 LOBO MAE（批等权）: {collected['baseline_equal_lot_mae_mm']:.4f}")
    for r in collected["channel_summary"]:
        print(f"  {r['rank_by_mean_delta']}. {r['port']} {r['channel_key']:16s} "
              f"{r['mean_delta_equal_lot_weight_mm']:+.4f}")

    if FAILURES:
        print(f"\nVERIFY FAILED: {len(FAILURES)} 项 -> {FAILURES}")
        return 1
    print("\nALL VERIFY CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
