"""阶段 1b：锁定建模批逐批留出安排（含每折各通道共用的测次重排）。

必须在任何拟合/计算之前运行；安排文件一旦写入即不可变，后续批次只引用其哈希。
重复运行只会校验既有锁定文件，不会重新抽签。

用法：python3 -I lock_schedule.py
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study_common as C  # noqa: E402


def write_schedule_csv(schedule: dict) -> None:
    with C.SCHEDULE_CSV_PATH.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["fold", "order_id", "held_out_lot", "train_lots",
                         "n_train_rows", "n_held_rows", "shared_permutation_of_positions_0_9"])
        for fold in schedule["folds"]:
            writer.writerow([
                fold["fold"], fold["order_id"], fold["held_out_lot"],
                "|".join(fold["train_lots"]), fold["n_train_rows"], fold["n_held_rows"],
                "-".join(str(v) for v in fold["rearrangement"]["permutation"]),
            ])


def main() -> int:
    manifest = json.loads(C.MANIFEST_PATH.read_text(encoding="utf-8")) if C.MANIFEST_PATH.exists() \
        else C.ensure_data_files()

    if C.SCHEDULE_PATH.exists():
        locked = json.loads(C.SCHEDULE_PATH.read_text(encoding="utf-8"))
        rebuilt = C.build_schedule(manifest)
        # 数学内容（除锁定时刻外）必须逐字段一致：证明安排没有被事后改动
        for key in ("schema", "data_manifest", "scope", "model", "protocol", "resume_rules", "folds"):
            if locked.get(key) != rebuilt[key]:
                raise SystemExit(f"[lock] 既有安排与当前口径在 {key} 上不一致；"
                                 f"如需重新锁定请先归档 state/schedule.json（本流程不覆盖锁定安排）")
        print(f"[lock] 安排已锁定且内容一致：{C.SCHEDULE_PATH}")
        print(f"[lock] schedule_sha256={C.sha256_file(C.SCHEDULE_PATH)}")
        return 0

    schedule = C.build_schedule(manifest)
    C.write_json_atomic(C.SCHEDULE_PATH, schedule)
    write_schedule_csv(schedule)
    C.append_ledger({
        "event": "schedule_locked",
        "schema": schedule["schema"],
        "schedule_sha256": C.sha256_file(C.SCHEDULE_PATH),
        "data_csv_sha256": manifest["csv_sha256"],
        "n_folds": len(schedule["folds"]),
        "seed": C.ARRANGEMENT_SEED,
    })
    C.log_run(f"schedule locked: {C.SCHEDULE_PATH.name} sha256={C.sha256_file(C.SCHEDULE_PATH)[:16]}")
    print(f"[lock] 已锁定 {len(schedule['folds'])} 个留出批安排 -> {C.SCHEDULE_PATH}")
    for fold in schedule["folds"]:
        perm = "-".join(str(v) for v in fold["rearrangement"]["permutation"])
        print(f"[lock]   fold {fold['fold']:2d} hold-out {fold['held_out_lot']} "
              f"shared perm=[{perm}]")
    print(f"[lock] schedule_sha256={C.sha256_file(C.SCHEDULE_PATH)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
