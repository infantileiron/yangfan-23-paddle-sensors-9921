"""Use whole manufacturing lots as bootstrap units."""
import numpy as np
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

REPETITIONS = 80
RANDOM_SEED = 230429
MIN_STABILITY = 0.75


def stability_scores(trials):
    rng = np.random.default_rng(RANDOM_SEED)
    lots = tuple(np.unique(trials.lot))
    members = {lot: np.flatnonzero(trials.lot == lot) for lot in lots}
    counts = np.zeros(trials.x.shape[1])
    magnitudes = np.zeros(trials.x.shape[1])
    for _ in range(REPETITIONS):
        chosen_lots = rng.choice(lots, size=len(lots), replace=True)
        selected = np.concatenate([members[lot] for lot in chosen_lots])
        x = StandardScaler().fit_transform(trials.x[selected])
        y = trials.y[selected]
        if np.std(y) < 1e-8:
            continue
        response = (y - y.mean()) / y.std()
        coefficients = np.abs(Lasso(alpha=0.14, max_iter=5000).fit(x, response).coef_)
        counts += coefficients > 1e-7
        magnitudes += coefficients
    return counts / REPETITIONS, magnitudes / REPETITIONS
