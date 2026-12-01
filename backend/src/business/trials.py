"""Create isolated model inputs and reject accidental batch leakage."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .sensors import SENSORS


@dataclass(frozen=True)
class Trials:
    x: np.ndarray
    y: np.ndarray
    lot: np.ndarray


def build_trials(rows):
    partition = defaultdict(list)
    lot_splits = {}
    for row in sorted(rows, key=lambda item: item["sample_id"]):
        lot = row["lot"]
        split = row["split"]
        if lot_splits.setdefault(lot, split) != split:
            raise ValueError(f"试制批 {lot} 同时进入建模与盲测，请将整批归入同一组。")
        partition[split].append(row)

    result = []
    for split, minimum_rows, minimum_lots in (("建模", 48, 8), ("盲测", 18, 3)):
        group = partition[split]
        if len(group) < minimum_rows or len({row["lot"] for row in group}) < minimum_lots:
            raise ValueError(f"{split}至少需要 {minimum_lots} 个独立试制批、{minimum_rows} 条测次。")
        response = np.asarray([row["laser_flex"] for row in group], dtype=float)
        if split == "建模" and np.std(response) < 1e-8:
            raise ValueError("建模组的激光挠度读数恒定，请检查量程或校准记录。")
        result.append(Trials(
            x=np.asarray([[row[sensor.key] for sensor in SENSORS] for row in group], dtype=float),
            y=response,
            lot=np.asarray([row["lot"] for row in group]),
        ))
    return tuple(result)
