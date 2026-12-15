"""FastAPI service.

    uvicorn finguard.api.app:app --reload
    # docs at http://localhost:8000/docs

The fraud model is loaded once at startup from FINGUARD_MODEL_PATH
(default artifacts/fraud_model.joblib). If it's missing, the tax endpoints still
work and /fraud/score returns 503.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi import Path as PathParam

from finguard.fraud.predict import FraudScorer
from finguard.tax.calculator import Profile, compare, load_rules
from finguard.tax.optimizer import Preferences, optimize

from .schemas import (
    FY_PATTERN,
    ComputeRequest,
    ComputeResponse,
    PlanRequest,
    PlanResponse,
    ScoreRequest,
    ScoreResponse,
)

log = logging.getLogger("finguard.api")
DEFAULT_MODEL_PATH = "artifacts/fraud_model.joblib"


def _rules_or_404(fy: str) -> dict:
    try:
        return load_rules(fy)
    except FileNotFoundError:
        raise HTTPException(404, f"No tax rules for FY {fy}") from None


def create_app(model_path: str | Path | None = None) -> FastAPI:
    path = Path(model_path or os.environ.get("FINGUARD_MODEL_PATH", DEFAULT_MODEL_PATH))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.scorer = None
        if path.exists():
            app.state.scorer = FraudScorer(path)
            log.info("Loaded fraud model %s from %s", app.state.scorer.candidate, path)
        else:
            log.warning("No fraud model at %s; /fraud/score will return 503", path)
        yield

    app = FastAPI(
        title="FinGuard",
        version="0.1.0",
        description="Fraud scoring with reason codes, and Indian income-tax planning.",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request) -> dict:
        scorer = request.app.state.scorer
        return {
            "status": "ok",
            "fraud_model_loaded": scorer is not None,
            "fraud_model": scorer.candidate if scorer else None,
        }

    @app.post("/fraud/score", response_model=ScoreResponse)
    def score(req: ScoreRequest, request: Request) -> ScoreResponse:
        scorer: FraudScorer | None = request.app.state.scorer
        if scorer is None:
            raise HTTPException(503, "Fraud model not loaded. Run finguard.fraud.train first.")
        start = time.perf_counter()
        raw = pd.DataFrame([t.model_dump() for t in req.transactions])
        out = scorer.score(raw, explain=req.explain != "none", top_k=req.top_k_reasons)
        results = [
            {
                "index": i,
                "fraud_probability": float(row.fraud_probability),
                "expected_loss": float(row.expected_loss),
                "flagged": bool(row.flagged),
                "reasons": row.reasons if req.explain == "all"
                or (req.explain == "flagged" and row.flagged) else None,
            }
            for i, row in enumerate(out.itertuples(index=False))
        ]
        return ScoreResponse(
            model=scorer.candidate,
            decision_rule=scorer.rule,
            threshold=scorer.threshold,
            review_cost=scorer.review_cost,
            flagged_count=int(out["flagged"].sum()),
            results=results,
            latency_ms=round(1000 * (time.perf_counter() - start), 2),
        )

    @app.post("/tax/compute", response_model=ComputeResponse)
    def tax_compute(req: ComputeRequest) -> ComputeResponse:
        _rules_or_404(req.fy)
        res = compare(Profile(**req.profile.model_dump()), req.fy)
        new, old = res["new"].total_tax, res["old"].total_tax
        return ComputeResponse(
            fy=req.fy,
            new=res["new"].to_dict(),
            old=res["old"].to_dict(),
            cheaper="new" if new <= old else "old",
            difference=round(abs(new - old), 2),
        )

    @app.post("/tax/plan", response_model=PlanResponse)
    def tax_plan(req: PlanRequest) -> PlanResponse:
        _rules_or_404(req.fy)
        plan = optimize(
            Profile(**req.profile.model_dump()),
            Preferences(**req.preferences.model_dump()),
            req.fy,
        )
        return PlanResponse(
            fy=plan.fy,
            recommended_regime=plan.recommended_regime,
            tax_now=plan.tax_now,
            tax_after=plan.tax_after,
            net_saving=round(plan.tax_saved, 2),
            invested=plan.invested,
            actions=[asdict(a) for a in plan.actions],
            break_even_extra_deductions=plan.break_even_extra_deductions,
            current={k: v.to_dict() for k, v in plan.current.items()},
            planned={k: v.to_dict() for k, v in plan.planned.items()},
            notes=plan.notes,
        )

    @app.get("/tax/rules/{fy}")
    def tax_rules(fy: str = PathParam(pattern=FY_PATTERN)) -> dict:
        return _rules_or_404(fy)

    return app


app = create_app()
