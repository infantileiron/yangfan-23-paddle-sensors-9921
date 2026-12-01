from .backtest import holdout_backtest
from .refit import build_recipe, candidate_ports
from .stability import REPETITIONS, stability_scores
from .trials import build_trials


def analyze(rows, parameter):
    train, blind = build_trials(rows)
    frequency, magnitude = stability_scores(train)
    proposal = candidate_ports(parameter, frequency, magnitude)
    report = holdout_backtest(train, blind, proposal)
    plan = build_recipe(proposal, frequency, report)
    evidence = plan["metrics_mm"]
    return {
        "summary": f"RIG-04 {plan['recipe']}，候选通道 {len(proposal)} 个，每支可节省 {plan['savings_seconds']} 秒。",
        "rows": plan["rows"],
        "metrics": [
            {"label": "整批重采样次数", "value": REPETITIONS},
            {"label": "全通道盲测 MAE（mm）", "value": evidence["full_mae"]},
            {"label": "候选通道盲测 MAE（mm）", "value": evidence["reduced_mae"]},
            {"label": "单批最大 MAE 增量（mm）", "value": evidence["max_lot_delta"]},
            {"label": "每支可节省的采集时间（秒）", "value": plan["savings_seconds"]},
        ],
        "notes": [
            "读数来自同一台架的模拟试验。激光挠度是参考值，始终保留校验能力。",
            "停采仅指采集列表，不涉及物理拆件。整张换线单需要复核。",
        ],
        "recipe": plan,
    }
