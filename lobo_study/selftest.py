"""台账语义自测：在一次性临时状态目录里演练续跑、同单幂等、重做额度、迟回拒收。

不触碰正式 state/ 台账；运行：python3 -I selftest.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study_common as C  # noqa: E402
import run_batches as RB  # noqa: E402

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" —— {detail}" if detail else ""))


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="lobo-selftest-"))
    batch_dir = tmp / "batches"
    history_dir = batch_dir / "history"
    quarantine_dir = tmp / "quarantine"
    ledger_path = tmp / "ledger.jsonl"
    schedule_path = tmp / "schedule.json"
    batch_dir.mkdir(parents=True)
    history_dir.mkdir(parents=True)

    manifest = C.build_data_manifest()
    schedule = C.build_schedule(manifest)
    C.write_json_atomic(schedule_path, schedule)
    data = C.ModelingData.load()

    # 1) 第一段班次只做 4 批（模拟中断点）
    w1 = RB.run_wave(max_pending=4, schedule=schedule, data=data,
                     batch_dir=batch_dir, ledger_path=ledger_path,
                     schedule_path=schedule_path, log=False)
    check("第一波新做 4 批", len(w1["processed"]) == 4, str(w1["processed"]))
    check("第一波无跳过", len(w1["skipped"]) == 0)
    check("4 个结果文件落盘", len(list(batch_dir.glob("LOBO-*.json"))) == 4)

    # 2) 照原安排续跑：补齐其余 8 批，已完成的不重做
    w2 = RB.run_wave(schedule=schedule, data=data, batch_dir=batch_dir,
                     ledger_path=ledger_path, schedule_path=schedule_path, log=False)
    check("续跑新做 8 批", len(w2["processed"]) == 8, str(w2["processed"]))
    check("续跑跳过第一波 4 批", sorted(w2["skipped"]) == sorted(w1["processed"]),
          str(w2["skipped"]))
    check("12 个当前结果齐全", len(list(batch_dir.glob("LOBO-*.json"))) == 12)

    # 3) 同单重试：再跑一轮，不新增任何检验
    ledger_before = C.read_ledger(ledger_path)
    accepts_before = sum(1 for e in ledger_before if e["event"] == "batch_accepted")
    w3 = RB.run_wave(schedule=schedule, data=data, batch_dir=batch_dir,
                     ledger_path=ledger_path, schedule_path=schedule_path, log=False)
    ledger_after = C.read_ledger(ledger_path)
    accepts_after = sum(1 for e in ledger_after if e["event"] == "batch_accepted")
    check("同单重试 processed 为空", w3["processed"] == [])
    check("同单重试跳过 12 批", len(w3["skipped"]) == 12)
    check("同单重试不新增 batch_accepted", accepts_after == accepts_before == 12,
          f"{accepts_before} -> {accepts_after}")

    # 4) 台账行可解析、seq 单调
    seqs = [e["seq"] for e in ledger_after]
    check("ledger seq 单调递增", seqs == sorted(seqs) and len(set(seqs)) == len(seqs))

    # 5) 独立复算 LW-01 与入账一致，且六通道共用置换
    r01 = C.load_accepted_batch("LOBO-LW-01", batch_dir)
    fold01 = schedule["folds"][0]
    direct = C.compute_batch_result(schedule, fold01, data, attempt=1,
                                    schedule_path=schedule_path)
    ok_math = all(abs(a["delta_mae_mm"] - b["delta_mae_mm"]) < 1e-12
                  for a, b in zip(r01["channels"], direct["channels"]))
    check("LW-01 入账数值可独立复算", ok_math)
    check("LW-01 置换与锁定安排一致",
          r01["shared_permutation"] == fold01["rearrangement"]["permutation"])

    # 6) 旧世代迟回结果：拒收并隔离，当前账不变
    live_sha = C.sha256_file(C.batch_artifact_path("LOBO-LW-01", batch_dir))
    stale = json.loads(json.dumps(r01))
    stale["attempt"] = 99
    stale["computed_at_utc"] = C.utc_now_iso()
    stale["result_digest"] = C.result_digest_of(stale)
    ev = C.publish_batch_result(stale, batch_dir=batch_dir, ledger_path=ledger_path,
                                quarantine_dir=quarantine_dir, expected_attempt=1)
    check("迟回结果触发 late_result_rejected", ev["event"] == "late_result_rejected")
    check("迟回结果进入 quarantine", (quarantine_dir / "LOBO-LW-01.attempt99.late.json").exists())
    live_sha_after = C.sha256_file(C.batch_artifact_path("LOBO-LW-01", batch_dir))
    check("迟回结果未改动当前入账文件", live_sha == live_sha_after)
    r01_now = C.load_accepted_batch("LOBO-LW-01", batch_dir)
    check("当前账仍是 attempt=1", r01_now["attempt"] == 1)

    # 7) 摘要损坏的结果不得发布
    bad = json.loads(json.dumps(r01))
    bad["result_digest"] = "0" * 64
    raised = False
    try:
        C.publish_batch_result(bad, batch_dir=batch_dir, ledger_path=ledger_path)
    except ValueError:
        raised = True
    check("摘要校验失败拒绝发布", raised)

    # 8) 最多重做一个留出批：重做 LW-02 成功并归档旧结果
    selftest_log = tmp / "selftest-runner.log"
    redo = RB.redo_batch("LW-02", "selftest：模拟中断后续跑发现该批需重做",
                         schedule=schedule, data=data, batch_dir=batch_dir,
                         ledger_path=ledger_path, history_dir=history_dir,
                         schedule_path=schedule_path, log_path=selftest_log)
    r02 = C.load_accepted_batch("LOBO-LW-02", batch_dir)
    check("重做后当前结果 attempt=2", r02["attempt"] == 2)
    check("旧结果已归档", Path(redo["archive"]).exists())
    check("重做台账记 1 条 batch_redone",
          sum(1 for e in C.read_ledger(ledger_path) if e["event"] == "batch_redone") == 1)

    # 9) 第二次重做必须被额度拒绝
    blocked = False
    try:
        RB.redo_batch("LW-03", "selftest：第二次重做应被拒绝",
                       schedule=schedule, data=data, batch_dir=batch_dir,
                       ledger_path=ledger_path, history_dir=history_dir,
                       schedule_path=schedule_path)
    except RuntimeError as exc:
        blocked = "最多重做" in str(exc)
    check("全研究至多重做一个留出批", blocked)
    check("LW-03 未被重做（仍 attempt=1）",
          C.load_accepted_batch("LOBO-LW-03", batch_dir)["attempt"] == 1)

    # 10) 重做后再续跑仍幂等，且 12 个当前账齐全、等权聚合可回读
    w4 = RB.run_wave(schedule=schedule, data=data, batch_dir=batch_dir,
                     ledger_path=ledger_path, schedule_path=schedule_path, log=False)
    check("重做后续跑无新检验", w4["processed"] == [] and len(w4["skipped"]) == 12)
    deltas = []
    for fold in schedule["folds"]:
        r = C.load_accepted_batch(fold["order_id"], batch_dir)
        a1 = next(ch for ch in r["channels"] if ch["channel_key"] == "root_strain")
        deltas.append(a1["delta_mae_mm"])
    check("临时账可回读且 A1 12 批等权均值为有限数",
          np.isfinite(np.mean(deltas)) and len(deltas) == 12)

    print(f"\n[selftest] 临时状态目录：{tmp}")
    failed = [name for name, ok, _ in CHECKS if not ok]
    if failed:
        print(f"SELFTEST FAILED: {failed}")
        return 1
    print(f"ALL SELFTEST CHECKS PASSED ({len(CHECKS)} 项)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
