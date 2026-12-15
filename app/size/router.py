"""Router FastAPI untuk rekomendasi ukuran.

Cara memasang di app/main.py (2 baris):
    from app.size.router import router as size_router
    app.include_router(size_router)
"""
from fastapi import APIRouter, HTTPException

from . import service
from .schemas import SizeRequest, SizeResponse

router = APIRouter(prefix="/size", tags=["rekomendasi-ukuran"])


@router.post("/recommend", response_model=SizeResponse, response_model_exclude_none=True)
def rekomendasi_ukuran(req: SizeRequest):
    """Rekomendasi ukuran S/M/L/XL dari lebar dan panjang kemeja acuan (tinggi dan berat opsional)."""
    try:
        return service.recommend(req.lebar_dada_cm, req.panjang_baju_cm, req.tinggi_cm, req.berat_kg, req.fit_preference)
    except service.SizeInputError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except service.ModelNotReady as e:
        raise HTTPException(status_code=503, detail=str(e))
