"""RIG-04 建模批逐批留出（LOBO）× 单通道测次重排扰动研究 —— 公共口径。

本模块只承载已锁定的业务口径，不做任何“读后改口径”的事：

* 数据：直接复用仓库种子生成器 ``backend/src/business/demo.py``（随机种子 231129），
  CSV 列顺序/渲染/摘要口径与后端 ``src.utils.csv_data`` 完全一致；
* 范围：仅使用 split=建模 的 LW-01..LW-12 共 12 个整批；LW-13..LW-16 盲测批
  留给换线验收（后端既有 bootstrap + Ridge 盲测流程），本研究不读取其数值；
* 模型：与 ``backend/src/business/backtest.py:errors`` 相同的
  ``StandardScaler + Ridge(alpha=1.0)``，每折只用其余 11 个建模批拟合一次；
* 重排：每折对留出批内按测次号排序的 10 个测次位置生成一个置换，
  该折六个通道的扰动共用同一置换向量；
* 增量：delta_j,f = MAE(留出批，通道 j 按共用置换打乱) - MAE(留出批，原读数)，
  最后对 12 个批做等权平均。

台账语义见 ``run_batches.py`` 与 ``selftest.py``。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# ---------------------------------------------------------------- 路径与仓库复用

STUDY_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = STUDY_DIR.parent
BACKEND_DIR = WORKSPACE_DIR / "backend"
DATA_DIR = STUDY_DIR / "data"
STATE_DIR = STUDY_DIR / "state"
BATCH_DIR = STATE_DIR / "batches"
HISTORY_DIR = BATCH_DIR / "history"
QUARANTINE_DIR = STATE_DIR / "quarantine"
OUT_DIR = STUDY_DIR / "out"

CSV_NAME = "栎湾_RIG04_160N_换线评估_2026-11-29.csv"
CSV_PATH = DATA_DIR / CSV_NAME
MANIFEST_PATH = DATA_DIR / "data_manifest.json"
SCHEDULE_PATH = STATE_DIR / "schedule.json"
SCHEDULE_CSV_PATH = STATE_DIR / "schedule.csv"
LEDGER_PATH = STATE_DIR / "ledger.jsonl"
RUNNER_LOG_PATH = STATE_DIR / "runner.log"

for _p in (DATA_DIR, STATE_DIR, BATCH_DIR, HISTORY_DIR, QUARANTINE_DIR, OUT_DIR):
    _p.mkdir(parents=True, exist_ok=True)

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.business.demo import demo_rows  # noqa: E402
from src.business.profile import PROFILE  # noqa: E402
from src.business.sensors import SENSORS  # noqa: E402
from src.utils.csv_data import digest as app_row_digest  # noqa: E402
from src.utils.csv_data import parse_csv, render_csv  # noqa: E402

# ---------------------------------------------------------------- 锁定口径常量

STUDY_SCHEMA = "lobo-channel-permutation/v1"
ARRANGEMENT_SEED = 230429          # 项目唯一固定种子（README/profile 载明 230429）
DATA_GENERATOR_SEED = 231129       # backend/src/business/demo.py 内的种子
RIDGE_ALPHA = 1.0                  # 与 backtest.py 一致
N_PIECES_PER_LOT = 10

MODELING_LOTS: list[str] = [f"LW-{i:02d}" for i in range(1, 13)]
BLIND_LOTS: list[str] = [f"LW-{i:02d}" for i in range(13, 17)]

CHANNELS: list[dict[str, Any]] = [
    {"port": s.port, "key": s.key, "label": s.label, "scan_seconds": s.seconds}
    for s in SENSORS
]
CHANNEL_KEYS = [c["key"] for c in CHANNELS]

MAX_REDONE_BATCHES = 1


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_json(payload: Any) -> str:
    """稳定序列化：排序键、无空格、不允许 NaN。"""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def digest_payload(payload: Any) -> str:
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def write_json_atomic(path: Path, payload: Any) -> None:
    """先写同目录临时文件再 os.replace，保证读者要么看到旧文件要么看到完整新文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- 数据准备与核验

def canonical_csv_text() -> str:
    """与后端 seed_demo 相同的渲染：demo_rows → PROFILE 列序 → CSV 文本。"""
    keys = [column["key"] for column in PROFILE["columns"]]
    return render_csv(demo_rows(), keys)


def build_data_manifest(csv_text: str | None = None) -> dict[str, Any]:
    """生成数据清单：文件 SHA-256、应用口径行摘要、分组/批号核对。"""
    if csv_text is None:
        csv_text = canonical_csv_text()
    csv_bytes = csv_text.encode("utf-8")
    columns = PROFILE["columns"]
    parsed = parse_csv(csv_text, columns)
    generator_rows = demo_rows()

    model_rows = [r for r in parsed if r["split"] == "建模"]
    blind_rows = [r for r in parsed if r["split"] == "盲测"]
    model_lots = sorted({r["lot"] for r in model_rows})
    blind_lots = sorted({r["lot"] for r in blind_rows})

    if model_lots != MODELING_LOTS:
        raise ValueError(f"建模批安排与预期不符：{model_lots}")
    if blind_lots != BLIND_LOTS:
        raise ValueError(f"盲测批与预期不符：{blind_lots}")
    if len(parsed) != 160 or len(model_rows) != 120 or len(blind_rows) != 40:
        raise ValueError("数据行数核对失败：应为 160（建模 120 / 盲测 40）")
    for lot in MODELING_LOTS + BLIND_LOTS:
        n = sum(1 for r in parsed if r["lot"] == lot)
        if n != N_PIECES_PER_LOT:
            raise ValueError(f"批号 {lot} 测次数为 {n}，应为 {N_PIECES_PER_LOT}")

    gen_digest = app_row_digest(generator_rows)
    parsed_digest = app_row_digest(parsed)
    if gen_digest != parsed_digest:
        raise ValueError("CSV 往返后行摘要与种子生成器不一致")

    return {
        "csv_name": CSV_NAME,
        "csv_sha256": sha256_bytes(csv_bytes),
        "app_row_digest_sha256": parsed_digest,
        "generator": "backend/src/business/demo.py:demo_rows",
        "generator_seed": DATA_GENERATOR_SEED,
        "csv_columns": [c["key"] for c in columns],
        "total_rows": len(parsed),
        "modeling_rows": len(model_rows),
        "blind_rows": len(blind_rows),
        "modeling_lots": model_lots,
        "blind_lots": blind_lots,
        "blind_handling": "本研究仅登记不使用；LW-13..LW-16 留给换线验收流程",
        "recorded_at_utc": utc_now_iso(),
    }


def ensure_data_files() -> dict[str, Any]:
    """写出（或核对）规范 CSV 与清单，返回清单内容。重复执行内容必须一致。

    注意按字节核对：csv 渲染使用 CRLF 行终止，而 Path.read_text 默认通用换行
    会把 CRLF 译成 LF，文本比较会误判；清单哈希本来也是按 CSV 字节计算的。
    """
    csv_text = canonical_csv_text()
    csv_bytes = csv_text.encode("utf-8")
    if not CSV_PATH.exists():
        CSV_PATH.write_bytes(csv_bytes)
    elif CSV_PATH.read_bytes() != csv_bytes:
        raise ValueError("已存在的种子 CSV 与仓库生成器输出不一致，拒绝覆盖")
    manifest = build_data_manifest(csv_text)
    if MANIFEST_PATH.exists():
        old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for key in ("csv_sha256", "app_row_digest_sha256", "total_rows",
                    "modeling_rows", "blind_rows", "modeling_lots", "blind_lots"):
            if old.get(key) != manifest[key]:
                raise ValueError(f"数据清单关键字段 {key} 发生变化，数据版本被改动")
        manifest = old
    else:
        write_json_atomic(MANIFEST_PATH, manifest)
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 锁定安排

def build_schedule(manifest: dict[str, Any]) -> dict[str, Any]:
    """构造逐批留出安排（含每折各通道共用的测次置换）。此函数不拟合任何模型。"""
    rng = np.random.default_rng(ARRANGEMENT_SEED)
    folds: list[dict[str, Any]] = []
    for fold_index, lot in enumerate(MODELING_LOTS, start=1):
        permutation = [int(v) for v in rng.permutation(N_PIECES_PER_LOT)]
        held_samples = [f"{lot}-{piece:02d}" for piece in range(1, N_PIECES_PER_LOT + 1)]
        folds.append({
            "fold": fold_index,
            "order_id": f"LOBO-{lot}",
            "held_out_lot": lot,
            "held_out_samples_in_order": held_samples,
            "train_lots": [l for l in MODELING_LOTS if l != lot],
            "n_train_rows": (len(MODELING_LOTS) - 1) * N_PIECES_PER_LOT,
            "n_held_rows": N_PIECES_PER_LOT,
            "rearrangement": {
                "kind": "within_held_lot_measurement_order_permutation",
                "seed": ARRANGEMENT_SEED,
                "generator": "numpy.random.default_rng",
                "rng_draw_index": fold_index,
                "positions": list(range(N_PIECES_PER_LOT)),
                "permutation": permutation,
                "mapping": "shuffled_channel_values[i] = original_channel_values[permutation[i]]",
                "shared_across_channels": True,
                "note": "同一折内六个通道的扰动使用完全相同的置换向量",
            },
        })

    return {
        "schema": STUDY_SCHEMA,
        "title": "RIG-04 建模批逐批留出 × 单通道测次重排误差增量",
        "locked_at_utc": utc_now_iso(),
        "data_manifest": {
            "csv_name": manifest["csv_name"],
            "csv_sha256": manifest["csv_sha256"],
            "app_row_digest_sha256": manifest["app_row_digest_sha256"],
            "modeling_rows": manifest["modeling_rows"],
            "blind_rows": manifest["blind_rows"],
        },
        "scope": {
            "modeling_lots": MODELING_LOTS,
            "held_out_schedule": "LW-01..LW-12 顺序逐批留出，每折恰好一个留出批",
            "excluded_blind_lots": BLIND_LOTS,
            "blind_lots_used_in_study": False,
            "blind_usage": "盲测批保留给换线验收（后端 Lasso 稳定性选择 + Ridge 整批盲测）",
        },
        "model": {
            "estimator": "sklearn.pipeline.make_pipeline(StandardScaler(), Ridge(alpha=1.0))",
            "reference_implementation": "backend/src/business/backtest.py::errors",
            "fit_scope": "每折仅在该折 train_lots 的 110 行上拟合一次",
            "fit_timing": "锁定安排之后、扰动之前；通道打乱后不重新拟合",
            "feature_order": CHANNEL_KEYS,
            "feature_ports": [c["port"] for c in CHANNELS],
            "target": "laser_flex",
            "row_order": "按 sample_id（测次号）升序",
            "randomness": "Ridge/StandardScaler 无随机成分；唯一随机量是锁定的测次置换",
        },
        "protocol": {
            "jobs_per_fold": len(CHANNELS),
            "rule": "每个留出批每次只打乱一个通道；与未打乱原读数的同折预测比 MAE",
            "shared_rearrangement": "同一折六个通道共用同一套测次重排（同一 permutation）",
            "error_metric": "MAE = mean(|pred - laser_flex|)，单位 mm",
            "increment_formula": "delta[order,channel] = MAE_shuffled - MAE_original",
            "final_aggregation": "每通道对 12 个留出批的 delta 取算术平均（按批等权）",
            "equal_weight_note": "每批权重 1/12，不按测次行数加权（各批均为 10 行）",
        },
        "resume_rules": {
            "order_key": "order_id=LOBO-<lot>，同一单重试沿用同一 order_id，不新增检验",
            "ledger": str(LEDGER_PATH.relative_to(STUDY_DIR)),
            "batch_artifact_dir": str(BATCH_DIR.relative_to(STUDY_DIR)),
            "publish": "结果先写临时文件再原子替换 batches/<order_id>.json，随后追加 ledger 事件",
            "resume": "续跑时按 schedule 顺序跳过已有有效结果的留出批，只补未完成单",
            "max_redone_batches": MAX_REDONE_BATCHES,
            "redo_archive": "重做前旧结果移入 batches/history/，当前账以新发布结果为准",
            "stale_late_result": "旧 attempt/旧世代迟回的结果写入 quarantine/ 并记 late_result_rejected，不入账",
        },
        "folds": folds,
    }


def load_schedule() -> dict[str, Any]:
    if not SCHEDULE_PATH.exists():
        raise FileNotFoundError(f"安排尚未锁定：{SCHEDULE_PATH}，请先运行 lock_schedule.py")
    return json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 数据矩阵

@dataclass(frozen=True)
class ModelingData:
    rows: list[dict[str, Any]]
    x: np.ndarray          # (120, 6)，列序 = CHANNEL_KEYS，行序 = sample_id 升序
    y: np.ndarray          # (120,) laser_flex
    lot: np.ndarray        # (120,) lot 文本
    lot_positions: dict[str, np.ndarray]

    @classmethod
    def load(cls, csv_path: Path = CSV_PATH) -> "ModelingData":
        columns = PROFILE["columns"]
        text = csv_path.read_text(encoding="utf-8")
        rows = parse_csv(text, columns)
        model_rows = [r for r in rows if r["split"] == "建模"]
        model_rows.sort(key=lambda r: r["sample_id"])
        if len(model_rows) != 120:
            raise ValueError(f"建模行数量异常：{len(model_rows)}")
        x = np.asarray([[float(r[k]) for k in CHANNEL_KEYS] for r in model_rows], dtype=float)
        y = np.asarray([float(r["laser_flex"]) for r in model_rows], dtype=float)
        lot = np.asarray([r["lot"] for r in model_rows], dtype=str)
        lot_positions = {lot_name: np.flatnonzero(lot == lot_name) for lot_name in MODELING_LOTS}
        missing = [l for l in MODELING_LOTS if l not in lot_positions or len(lot_positions[l]) != 10]
        if missing:
            raise ValueError(f"建模批位置/测次数异常：{missing}")
        return cls(rows=model_rows, x=x, y=y, lot=lot, lot_positions=lot_positions)


# ---------------------------------------------------------------- 折内计算

def fit_fold_model(data: ModelingData, train_lots: list[str]) -> Any:
    train_mask = np.isin(data.lot, np.asarray(train_lots))
    if train_mask.sum() != 110:
        raise ValueError(f"训练行数量应为 110，实际 {int(train_mask.sum())}")
    model = make_ridge_pipeline()
    model.fit(data.x[train_mask], data.y[train_mask])
    return model


def make_ridge_pipeline() -> Any:
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))


def compute_batch_result(schedule: dict[str, Any], fold: dict[str, Any],
                         data: ModelingData, attempt: int = 1,
                         schedule_path: Path = SCHEDULE_PATH) -> dict[str, Any]:
    """计算一个留出批的原读数误差与六个单通道共用置换扰动误差。

    模型在其余 11 个建模批上拟合一次；扰动只发生在留出批的特征列上，不重新拟合。
    """
    held_lot = fold["held_out_lot"]
    held_idx = data.lot_positions[held_lot]
    perm = np.asarray(fold["rearrangement"]["permutation"], dtype=int)
    if sorted(perm.tolist()) != list(range(N_PIECES_PER_LOT)):
        raise ValueError(f"{held_lot} 的测次重排不是 10 个位置的完整排列")

    model = fit_fold_model(data, fold["train_lots"])
    x_held = data.x[held_idx].copy()
    y_held = data.y[held_idx]
    sample_ids = [data.rows[i]["sample_id"] for i in held_idx]

    baseline_pred = model.predict(x_held)
    baseline_abs = np.abs(baseline_pred - y_held)
    baseline_mae = float(baseline_abs.mean())
    baseline_rmse = float(np.sqrt(np.mean((baseline_pred - y_held) ** 2)))
    baseline_max = float(baseline_abs.max())

    channel_results: list[dict[str, Any]] = []
    channel_abs_errors: dict[str, list[float]] = {}
    for j, channel in enumerate(CHANNELS):
        x_shuffled = x_held.copy()
        # 共用同一 permutation：该折所有通道都按同一个测次重排错位
        x_shuffled[:, j] = x_held[perm, j]
        shuffled_pred = model.predict(x_shuffled)
        shuffled_abs = np.abs(shuffled_pred - y_held)
        shuffled_mae = float(shuffled_abs.mean())
        channel_abs_errors[channel["key"]] = [float(v) for v in shuffled_abs]
        channel_results.append({
            "port": channel["port"],
            "channel_key": channel["key"],
            "channel_label": channel["label"],
            "scan_seconds": channel["scan_seconds"],
            "shuffled_mae_mm": shuffled_mae,
            "delta_mae_mm": shuffled_mae - baseline_mae,
            "shuffled_abs_errors_mm": [float(v) for v in shuffled_abs],
        })

    result = {
        "schema": STUDY_SCHEMA,
        "order_id": fold["order_id"],
        "fold": fold["fold"],
        "held_out_lot": held_lot,
        "attempt": attempt,
        "computed_at_utc": utc_now_iso(),
        "schedule_sha256": sha256_file(schedule_path),
        "data_csv_sha256": schedule["data_manifest"]["csv_sha256"],
        "model": schedule["model"]["estimator"],
        "ridge_alpha": RIDGE_ALPHA,
        "n_train_rows": int(np.isin(data.lot, np.asarray(fold["train_lots"])).sum()),
        "n_held_rows": int(len(held_idx)),
        "held_out_samples": sample_ids,
        "shared_permutation": [int(v) for v in perm],
        "baseline": {
            "mae_mm": baseline_mae,
            "rmse_mm": baseline_rmse,
            "max_abs_error_mm": baseline_max,
            "abs_errors_mm": [float(v) for v in baseline_abs],
        },
        "channels": channel_results,
    }
    result["result_digest"] = digest_payload({k: v for k, v in result.items() if k != "result_digest"})
    return result


def result_digest_of(result: dict[str, Any]) -> str:
    return digest_payload({k: v for k, v in result.items() if k != "result_digest"})


# ---------------------------------------------------------------- 台账

def append_ledger(event: dict[str, Any], ledger_path: Path = LEDGER_PATH) -> dict[str, Any]:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    existing = ledger_path.read_text(encoding="utf-8") if ledger_path.exists() else ""
    seq = sum(1 for line in existing.splitlines() if line.strip()) + 1
    event = {"seq": seq, "ts_utc": utc_now_iso(), **event}
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(canonical_json(event) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return event


def read_ledger(ledger_path: Path = LEDGER_PATH) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    events = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            events.append(json.loads(line))
    return events


def log_run(message: str, log_path: Path = RUNNER_LOG_PATH) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{utc_now_iso()}] {message}\n"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line)


def batch_artifact_path(order_id: str, batch_dir: Path = BATCH_DIR) -> Path:
    return batch_dir / f"{order_id}.json"


def publish_batch_result(result: dict[str, Any], *, batch_dir: Path = BATCH_DIR,
                         ledger_path: Path = LEDGER_PATH,
                         quarantine_dir: Path = QUARANTINE_DIR,
                         expected_attempt: int | None = None) -> dict[str, Any]:
    """原子发布一个留出批结果并登记 batch_accepted。

    迟回/旧世代防护：若调用方给出 expected_attempt，而结果 attempt 与之不符
    （例如同一单已重做、旧 worker 才迟回），结果转入 quarantine 并记
    late_result_rejected，当前账不动。
    """
    order_id = result["order_id"]
    target = batch_artifact_path(order_id, batch_dir)
    if expected_attempt is not None and int(result.get("attempt", 1)) != int(expected_attempt):
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        qpath = quarantine_dir / f"{order_id}.attempt{result.get('attempt')}.late.json"
        write_json_atomic(qpath, result)
        return append_ledger({
            "event": "late_result_rejected",
            "order_id": order_id,
            "attempt": result.get("attempt"),
            "expected_attempt": expected_attempt,
            "quarantined_to": str(qpath),
            "reason": "旧尝试/旧世代迟回结果，不入账",
        }, ledger_path)

    if result.get("result_digest") != result_digest_of(result):
        raise ValueError(f"{order_id} 结果摘要校验失败，拒绝发布")
    write_json_atomic(target, result)
    artifact_sha = sha256_file(target)
    return append_ledger({
        "event": "batch_accepted",
        "order_id": order_id,
        "fold": result["fold"],
        "held_out_lot": result["held_out_lot"],
        "attempt": result["attempt"],
        "artifact": str(target.relative_to(STUDY_DIR)) if _is_relative_to(target, STUDY_DIR) else str(target),
        "artifact_sha256": artifact_sha,
        "result_digest": result["result_digest"],
    }, ledger_path)


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


def load_accepted_batch(order_id: str, batch_dir: Path = BATCH_DIR) -> dict[str, Any] | None:
    path = batch_artifact_path(order_id, batch_dir)
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("result_digest") != result_digest_of(result):
        raise ValueError(f"已发布结果 {path} 摘要不一致")
    return result


def count_redos(ledger: list[dict[str, Any]]) -> int:
    return sum(1 for e in ledger if e.get("event") == "batch_redone")
