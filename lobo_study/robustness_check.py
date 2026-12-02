"""附录：锁定的单套置换之外，用多套“每折共用置换”估计增量的置换实现波动。

正式账以 state/schedule.json 锁定的那一套为准（见 aggregate.py）。
本脚本只做敏感性诊断，不写台账、不改变正式结果：
  对每个留出折拟合一次模型；抽取 K 套完整测次重排方案（每套方案内 12 折各有一个
  置换，且同一折六个通道共用），逐套计算 6 通道的按批等权增量，给出均值/标准差/分位。

用法：python3 -I robustness_check.py [K=200]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study_common as C  # noqa: E402

ROBUST_SEED = 20261202
K_DEFAULT = 200


def main(argv: list[str] | None = None) -> int:
    k = int((argv or sys.argv[1:])[0]) if (argv or sys.argv[1:]) else K_DEFAULT
    schedule = C.load_schedule()
    data = C.ModelingData.load()

    # 每折一个独立 RNG，生成 K 个共用置换；rep r 拼成第 r 套完整方案
    fold_perms: list[np.ndarray] = []
    models = []
    held = []
    for fold in schedule["folds"]:
        rng = np.random.default_rng(ROBUST_SEED + fold["fold"])
        perms = np.stack([rng.permutation(10) for _ in range(k)])  # (K,10)
        fold_perms.append(perms)
        model = C.fit_fold_model(data, fold["train_lots"])
        idx = data.lot_positions[fold["held_out_lot"]]
        models.append(model)
        held.append((data.x[idx].copy(), data.y[idx]))

    # study_delta[rep, fold, channel]
    study_delta = np.zeros((k, 12, len(C.CHANNELS)))
    for f in range(12):
        x_held, y_held = held[f]
        base_mae = float(np.abs(models[f].predict(x_held) - y_held).mean())
        for r in range(k):
            perm = fold_perms[f][r]
            for j in range(len(C.CHANNELS)):
                x_shuf = x_held.copy()
                x_shuf[:, j] = x_held[perm, j]
                mae = float(np.abs(models[f].predict(x_shuf) - y_held).mean())
                study_delta[r, f, j] = mae - base_mae

    equal_lot_by_rep = study_delta.mean(axis=1)          # (K,6) 每套方案的按批等权增量
    locked = json.loads((C.OUT_DIR / "result.json").read_text(encoding="utf-8"))
    locked_map = {c["channel_key"]: c["mean_delta_equal_lot_weight_mm"]
                  for c in locked["answer"]["channels_equal_lot_weighted_error_increment_mm"]}

    rows = []
    for j, ch in enumerate(C.CHANNELS):
        samples = equal_lot_by_rep[:, j]
        rows.append({
            "port": ch["port"],
            "channel_key": ch["key"],
            "locked_single_schedule_delta_mm": locked_map[ch["key"]],
            "ensemble_mean_delta_mm": float(samples.mean()),
            "ensemble_std_across_schedules_mm": float(samples.std(ddof=1)),
            "p05_delta_mm": float(np.quantile(samples, 0.05)),
            "p95_delta_mm": float(np.quantile(samples, 0.95)),
        })

    out_json = C.OUT_DIR / "permutation_sensitivity.json"
    C.write_json_atomic(out_json, {
        "schema": "lobo-permutation-sensitivity/v1",
        "note": "敏感性附录，非正式账；正式账为 schedule.json 锁定的单套共用置换",
        "robust_seed": ROBUST_SEED,
        "schedules_k": k,
        "design": "每套方案中每折一个置换且六通道共用；最终对 12 折按批等权",
        "channels": rows,
        "generated_at_utc": C.utc_now_iso(),
    })

    import csv
    out_csv = C.OUT_DIR / "permutation_sensitivity.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        fields = list(rows[0].keys())
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in row.items()})

    md = C.OUT_DIR / "permutation_sensitivity.md"
    lines = ["# 测次重排实现敏感性（附录，不入正式账）", "",
             f"- 独立种子 {ROBUST_SEED}，{k} 套完整共用重排方案；每套方案内每折一个置换、六通道共用。",
             "- 表中为每套方案下 12 批等权 ΔMAE 的分布；`locked_single_schedule` 是正式锁定安排的结果。", "",
             "| 端口 | 通道 | 锁定方案 Δ | 多方案均值 | 跨方案标准差 | 5% 分位 | 95% 分位 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['port']} | {r['channel_key']} | {r['locked_single_schedule_delta_mm']:+.4f} "
                     f"| {r['ensemble_mean_delta_mm']:+.4f} | {r['ensemble_std_across_schedules_mm']:.4f} "
                     f"| {r['p05_delta_mm']:+.4f} | {r['p95_delta_mm']:+.4f} |")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[robust] K={k} -> {out_csv} / {out_json} / {md}")
    for r in rows:
        print(f"  {r['port']} {r['channel_key']:16s} locked={r['locked_single_schedule_delta_mm']:+.4f} "
              f"ensemble={r['ensemble_mean_delta_mm']:+.4f} ± {r['ensemble_std_across_schedules_mm']:.4f} "
              f"[{r['p05_delta_mm']:+.3f},{r['p95_delta_mm']:+.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
