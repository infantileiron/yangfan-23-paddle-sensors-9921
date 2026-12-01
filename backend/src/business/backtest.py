"""Compare chosen and full channel sets on untouched manufacturing lots."""
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class Backtest:
    full_mae: float
    reduced_mae: float
    worst_lot_mae: float
    worst_lot_delta: float
    lots: list


def errors(train, blind, columns):
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(train.x[:, columns], train.y)
    return np.abs(model.predict(blind.x[:, columns]) - blind.y)


def holdout_backtest(train, blind, reduced):
    full_error = errors(train, blind, list(range(train.x.shape[1])))
    reduced_error = errors(train, blind, reduced)
    lot_deltas = []
    lot_maes = []
    lots = []
    for lot in np.unique(blind.lot):
        mask = blind.lot == lot
        full_mean = float(full_error[mask].mean())
        reduced_mean = float(reduced_error[mask].mean())
        lot_deltas.append(reduced_mean - full_mean)
        lot_maes.append(reduced_mean)
        lots.append({
            "lot": str(lot),
            "measurements": int(mask.sum()),
            "full_mae_mm": round(full_mean, 4),
            "reduced_mae_mm": round(reduced_mean, 4),
            "mae_delta_mm": round(reduced_mean - full_mean, 4),
        })
    return Backtest(
        float(full_error.mean()), float(reduced_error.mean()), max(lot_maes), max(lot_deltas), lots,
    )
