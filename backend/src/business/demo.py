"""Reproducible trial batches from the simulated paddle shop."""
from random import Random


def demo_rows():
    random = Random(231129)
    rows = []
    for lot in range(1, 17):
        split = "建模" if lot <= 12 else "盲测"
        lot_bias = random.gauss(0, 0.045)
        for piece in range(1, 11):
            strain = random.uniform(125, 710)
            neck = random.uniform(0.3, 2.6)
            flex = 4.5 + 0.0072 * strain + 2.5 * neck + lot_bias + random.gauss(0, 0.10)
            rows.append({
                "sample_id": f"LW-{lot:02}-{piece:02}", "lot": f"LW-{lot:02}", "split": split,
                "root_strain": round(strain, 3), "neck_travel": round(neck, 3),
                "tip_accel": round(random.uniform(0.4, 3.8), 3),
                "clamp_pressure": round(random.uniform(115, 160), 3),
                "shop_temp": round(random.uniform(18, 26), 3),
                "return_current": round(random.uniform(0.8, 2.5), 3),
                "laser_flex": round(flex, 3),
            })
    return rows
