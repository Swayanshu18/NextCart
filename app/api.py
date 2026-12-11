"""REST API for the multi-stage recommender.

    uvicorn app.api:app --port 8000
    GET  /recommend/{user_idx}?k=10&model=ranker
    POST /recommend   {"asins": ["B0...", ...], "k": 10}
    GET  /similar/{asin}?k=10
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from nextcart.serving import RecService

app = FastAPI(title="NextCart recommender", version="0.1.0")
svc: RecService | None = None
MODELS = ("ranker", "sas_text", "sas", "tt", "pop30", "itemknn", "new", "text")


def service() -> RecService:
    global svc
    if svc is None:
        svc = RecService()
    return svc


class HistoryRequest(BaseModel):
    asins: list[str]
    k: int = 10
    model: str = "ranker"


@app.get("/health")
def health() -> dict:
    s = service()
    return {"status": "ok", "items": len(s.items), "users_with_history": len(s.history)}


@app.get("/recommend/{user_idx}")
def recommend_user(user_idx: int, k: int = 10, model: str = "ranker") -> dict:
    s = service()
    if model not in MODELS:
        raise HTTPException(400, f"model must be one of {MODELS}")
    if user_idx not in s.history:
        raise HTTPException(404, "user has no history before the model cut-off; use popularity for new users")
    return s.recommend(s.history[user_idx].tolist(), k=min(k, 100), model=model, user_idx=user_idx)


@app.post("/recommend")
def recommend_history(req: HistoryRequest) -> dict:
    s = service()
    idx = [s.asin_to_idx[a] for a in req.asins if a in s.asin_to_idx]
    if not idx:
        raise HTTPException(400, "none of the given ASINs are in the catalogue")
    if req.model not in MODELS:
        raise HTTPException(400, f"model must be one of {MODELS}")
    return s.recommend(idx, k=min(req.k, 100), model=req.model)


@app.get("/similar/{asin}")
def similar(asin: str, k: int = 10) -> dict:
    s = service()
    if asin not in s.asin_to_idx:
        raise HTTPException(404, "unknown ASIN")
    return {"query": s.item_info(s.asin_to_idx[asin]), "similar": s.similar_items(s.asin_to_idx[asin], min(k, 50))}
