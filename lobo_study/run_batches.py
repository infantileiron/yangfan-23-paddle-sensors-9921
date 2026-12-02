"""阶段 2：按锁定安排逐批执行 LOBO 通道扰动计算（可中断、可续跑、幂等）。

运行方式：
  python3 -I run_batches.py                     # 续跑：跳过已入账批次，补齐其余
  python3 -I run_batches.py --max-pending 6     # 本轮最多新做 6 个留出批（班次分段）
  python3 -I run_batches.py --only LW-01,LW-02  # 只处理指定批（仍跳过已有效入账者）
  python3 -I run_batches.py --redo LW-03 --reason "..."  # 最多重做一个留出批

台账规则（与任务口径一一对应）：
  * 每个留出批是一个固定 order_id=LOBO-<lot> 的“单”，同单重试不新增检验；
  * 结果原子发布到 state/batches/<order_id>.json，并在 append-only ledger 记 batch_accepted；
  * 续跑只认当前有效结果文件（摘要校验通过），中断留下的 .tmp 直接清理；
  * 全研究最多重做一个留出批；旧结果归档到 batches/history/；
  * 旧 attempt 迟回的结果由 publish_batch_result 转入 quarantine 并记 late_result_rejected。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study_common as C  # noqa: E402


def normalize_order(token: str) -> str:
    token = token.strip()
    if token.startswith("LOBO-"):
        return token
    if token.startswith("LW-"):
        return f"LOBO-{token}"
    raise ValueError(f"无法识别的留出批：{token}")


def cleanup_tmp_files(batch_dir: Path) -> list[str]:
    removed = []
    for tmp in batch_dir.glob(".*.tmp-*"):
        tmp.unlink(missing_ok=True)
        removed.append(str(tmp.name))
    return removed


def attempt_for_order(ledger: list[dict[str, Any]], order_id: str) -> int:
    highest = 0
    for event in ledger:
        if event.get("order_id") != order_id:
            continue
        for key in ("attempt", "new_attempt"):
            try:
                highest = max(highest, int(event.get(key, 0) or 0))
            except (TypeError, ValueError):
                pass
    return highest + 1


def run_wave(*, max_pending: int | None = None, only: set[str] | None = None,
             schedule: dict[str, Any] | None = None, data: C.ModelingData | None = None,
             batch_dir: Path = C.BATCH_DIR, ledger_path: Path = C.LEDGER_PATH,
             schedule_path: Path = C.SCHEDULE_PATH, log: bool = True) -> dict[str, Any]:
    schedule = schedule or C.load_schedule()
    data = data or C.ModelingData.load()
    ledger = C.read_ledger(ledger_path)
    removed_temps = cleanup_tmp_files(batch_dir)
    if removed_temps and log:
        C.log_run(f"cleanup stale temp files: {removed_temps}", C.RUNNER_LOG_PATH)

    schedule_hash = C.sha256_file(schedule_path) if schedule_path.exists() else None
    processed: list[str] = []
    skipped: list[str] = []
    pending_count = 0

    for fold in schedule["folds"]:
        order_id = fold["order_id"]
        if only is not None and order_id not in only:
            continue

        existing = C.load_accepted_batch(order_id, batch_dir)
        if existing is not None:
            if schedule_hash is not None and existing.get("schedule_sha256") != schedule_hash:
                raise RuntimeError(
                    f"{order_id} 的结果基于旧安排哈希 {existing.get('schedule_sha256')}，"
                    f"当前安排哈希 {schedule_hash}；安排锁定后不得变更")
            skipped.append(order_id)
            continue

        if max_pending is not None and pending_count >= max_pending:
            break

        attempt = attempt_for_order(C.read_ledger(ledger_path), order_id)
        C.append_ledger({
            "event": "batch_started", "order_id": order_id, "fold": fold["fold"],
            "held_out_lot": fold["held_out_lot"], "attempt": attempt,
        }, ledger_path)
        if log:
            C.log_run(f"start {order_id} attempt={attempt} (fold {fold['fold']})")

        result = C.compute_batch_result(schedule, fold, data, attempt=attempt,
                                        schedule_path=schedule_path)
        C.publish_batch_result(result, batch_dir=batch_dir, ledger_path=ledger_path)
        processed.append(order_id)
        pending_count += 1
        if log:
            C.log_run(
                f"accepted {order_id} attempt={attempt} baseline_mae="
                f"{result['baseline']['mae_mm']:.4f} "
                f"deltas=" + ",".join(f"{ch['port']}:{ch['delta_mae_mm']:+.4f}"
                                      for ch in result["channels"]))

    tick = C.append_ledger({
        "event": "runner_invocation",
        "processed": processed,
        "skipped_already_accepted": skipped,
        "max_pending": max_pending,
        "only": sorted(only) if only else None,
    }, ledger_path)
    if log:
        C.log_run(f"wave done processed={processed} skipped={len(skipped)} tick_seq={tick['seq']}")
    return {"processed": processed, "skipped": skipped}


def redo_batch(order_token: str, reason: str, *,
               schedule: dict[str, Any] | None = None,
               data: C.ModelingData | None = None,
               batch_dir: Path = C.BATCH_DIR, ledger_path: Path = C.LEDGER_PATH,
               history_dir: Path = C.HISTORY_DIR,
               schedule_path: Path = C.SCHEDULE_PATH,
               log_path: Path = C.RUNNER_LOG_PATH) -> dict[str, Any]:
    order_id = normalize_order(order_token)
    ledger = C.read_ledger(ledger_path)
    if C.count_redos(ledger) >= C.MAX_REDONE_BATCHES:
        raise RuntimeError(f"按口径全研究最多重做 {C.MAX_REDONE_BATCHES} 个留出批，已用掉额度")

    old = C.load_accepted_batch(order_id, batch_dir)
    if old is None:
        raise FileNotFoundError(f"{order_id} 尚无已入账结果，无需重做；请直接续跑")
    if not reason or not reason.strip():
        raise ValueError("重做必须填写原因（--reason）")

    history_dir.mkdir(parents=True, exist_ok=True)
    old_attempt = int(old["attempt"])
    archive = history_dir / f"{order_id}.attempt{old_attempt}.json"
    if archive.exists():
        archive = history_dir / f"{order_id}.attempt{old_attempt}.{C.utc_now_iso().replace(':', '')}.json"
    shutil.move(str(C.batch_artifact_path(order_id, batch_dir)), str(archive))

    new_attempt = old_attempt + 1
    C.append_ledger({
        "event": "batch_redone",
        "order_id": order_id,
        "old_attempt": old_attempt,
        "new_attempt": new_attempt,
        "reason": reason,
        "archived_artifact": str(archive),
    }, ledger_path)
    C.log_run(f"REDO {order_id} {old_attempt}->{new_attempt} reason={reason} archived={archive.name}",
              log_path)

    schedule = schedule or C.load_schedule()
    data = data or C.ModelingData.load()
    fold = next(f for f in schedule["folds"] if f["order_id"] == order_id)
    C.append_ledger({
        "event": "batch_started", "order_id": order_id, "fold": fold["fold"],
        "held_out_lot": fold["held_out_lot"], "attempt": new_attempt, "redo": True,
    }, ledger_path)
    result = C.compute_batch_result(schedule, fold, data, attempt=new_attempt,
                                    schedule_path=schedule_path)
    C.publish_batch_result(result, batch_dir=batch_dir, ledger_path=ledger_path)
    C.log_run(f"redo accepted {order_id} attempt={new_attempt} digest={result['result_digest'][:16]}",
              log_path)
    return {"order_id": order_id, "old_attempt": old_attempt, "new_attempt": new_attempt,
            "archive": str(archive), "result": result}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LOBO 通道扰动逐批执行器（可续跑/幂等）")
    parser.add_argument("--max-pending", type=int, default=None,
                        help="本轮最多新完成多少个未入账留出批")
    parser.add_argument("--only", type=str, default=None,
                        help="逗号分隔的批号或 order_id，例如 LW-01,LW-02")
    parser.add_argument("--redo", type=str, default=None, help="重做指定留出批（全研究至多一次）")
    parser.add_argument("--reason", type=str, default="", help="重做原因")
    args = parser.parse_args(argv)

    if args.redo:
        out = redo_batch(args.redo, args.reason)
        print(f"[run] 重做完成 {out['order_id']} attempt {out['old_attempt']} -> {out['new_attempt']}")
        return 0

    only = None
    if args.only:
        only = {normalize_order(t) for t in args.only.split(",") if t.strip()}
        schedule = C.load_schedule()
        known = {f["order_id"] for f in schedule["folds"]}
        unknown = only - known
        if unknown:
            raise SystemExit(f"[run] --only 中存在锁定安排之外的批次：{sorted(unknown)}")

    summary = run_wave(max_pending=args.max_pending, only=only)
    print(f"[run] 本次新入账 {len(summary['processed'])} 批：{summary['processed']}")
    print(f"[run] 已有有效结果、同单跳过 {len(summary['skipped'])} 批：{summary['skipped']}")
    remaining = [f["order_id"] for f in C.load_schedule()["folds"]
                 if C.load_accepted_batch(f["order_id"]) is None]
    print(f"[run] 尚未入账 {len(remaining)} 批：{remaining}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
