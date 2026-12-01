"""Translate model evidence into an RIG-04 channel scan recipe."""
from itertools import combinations

from .sensors import BASELINE_SECONDS, SENSORS
from .stability import MIN_STABILITY

GLOBAL_MAE_LIMIT_MM = 0.40
GLOBAL_DELTA_LIMIT_MM = 0.20
LOT_MAE_LIMIT_MM = 0.55
LOT_DELTA_LIMIT_MM = 0.35


def candidate_ports(seconds, frequency, magnitude):
    if int(seconds) != seconds:
        raise ValueError("采集节拍预算须为整数秒。")
    eligible = [index for index in range(len(SENSORS)) if frequency[index] >= MIN_STABILITY]
    candidates = (
        subset
        for size in range(1, len(eligible) + 1)
        for subset in combinations(eligible, size)
        if scan_cost(subset) <= seconds
    )
    chosen = min(
        candidates,
        key=lambda subset: (
            -sum(frequency[index] for index in subset),
            -sum(magnitude[index] for index in subset),
            scan_cost(subset),
            subset,
        ),
        default=None,
    )
    if chosen is None:
        raise ValueError("当前预算与数据无法选出稳定通道。请补充试制批或提高节拍预算。")
    return list(chosen)


def scan_cost(indices):
    return sum(SENSORS[index].seconds for index in indices)


def build_recipe(chosen, frequency, report):
    proposed_seconds = scan_cost(chosen)
    global_delta = report.reduced_mae - report.full_mae
    gates = {
        "global_mae": (report.reduced_mae, GLOBAL_MAE_LIMIT_MM),
        "global_delta": (global_delta, GLOBAL_DELTA_LIMIT_MM),
        "max_lot_mae": (report.worst_lot_mae, LOT_MAE_LIMIT_MM),
        "max_lot_delta": (report.worst_lot_delta, LOT_DELTA_LIMIT_MM),
    }
    failed_gates = [name for name, (actual, limit) in gates.items() if actual > limit]
    admissible = not failed_gates
    rows = []
    for index, sensor in enumerate(SENSORS):
        is_candidate = index in chosen
        if not admissible:
            decision = "保留全通道"
        elif is_candidate:
            decision = "保留采集"
        else:
            decision = "停采待复核"
        rows.append({
            "sample_id": sensor.port,
            "channel": sensor.label,
            "scan_seconds": sensor.seconds,
            "stability": round(float(frequency[index]), 4),
            "candidate": is_candidate,
            "decision": decision,
        })
    return {
        "bench": "RIG-04",
        "recipe": "可提交换线复核" if admissible else "误差超线，维持全采",
        "admissible": admissible,
        "original_seconds": BASELINE_SECONDS,
        "proposed_seconds": proposed_seconds,
        "savings_seconds": BASELINE_SECONDS - proposed_seconds if admissible else 0,
        "thresholds_mm": {name: limit for name, (_, limit) in gates.items()},
        "failed_gates": failed_gates,
        "metrics_mm": {
            "full_mae": round(report.full_mae, 4),
            "reduced_mae": round(report.reduced_mae, 4),
            "global_delta": round(global_delta, 4),
            "max_lot_mae": round(report.worst_lot_mae, 4),
            "max_lot_delta": round(report.worst_lot_delta, 4),
        },
        "lot_backtest": report.lots,
        "rows": rows,
    }
