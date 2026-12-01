from fastapi import APIRouter, HTTPException

from src.config.settings import Session
from src.constants.workflow import Decision, Stage
from src.services.reviews import lookup
from src.services.runs import require

router = APIRouter()


@router.get("/domain/rig-refit/{run_id}", summary="读取台架换线单、盲测证据和签发状态")
def read_recipe(run_id: str):
    with Session() as db:
        run = require(db, run_id)
        if run.status != Stage.SUCCEEDED.value or run.result is None:
            raise HTTPException(409, "计算成功后才能读取台架换线单。")
        plan = run.result["recipe"]
        review = lookup(db, run_id)
        reviewed = review.samples if review and review.decision == Decision.APPROVE.value else []
        all_channels = {row["sample_id"] for row in plan["rows"]}
        if not plan["admissible"]:
            release = "维持全采"
        elif review is None:
            release = "待签"
        elif review.decision != Decision.APPROVE.value:
            release = "复核退回"
        elif set(reviewed) != all_channels:
            release = "签发未覆盖全通道"
        else:
            release = "签发完整"
        return {
            "run_id": run.id, "release": release, "budget_seconds": run.parameter,
            **plan, "reviewed_channels": reviewed,
        }
