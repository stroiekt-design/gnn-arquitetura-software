"""API HTTP (FastAPI) do estudo. Rodar: `uvicorn gnnarq.api:app`.

Só analisa bibliotecas Python já instaladas e presentes em ALLOWED_LIBS (variável GNNARQ_LIBS, separada por vírgula).
"""

from __future__ import annotations

import os
import time
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .analysis import structural_report
from .experiment import label_matrix, run_seed, tfidf_features
from .extract import ModuleGraph, build_graph
from .log import get_logger
from .ops import install as install_ops  # noqa: E402

app = FastAPI(title="GNN para recuperação de arquitetura", version="0.3.0")
install_ops(app)
log = get_logger()


def allowed_libs() -> set[str]:
    return set(os.getenv("GNNARQ_LIBS", "networkx,sklearn,pandas,scipy,numpy").split(","))


class CompareRequest(BaseModel):
    library: str = Field(min_length=1, max_length=40)
    label_rate: float = Field(default=0.2, gt=0.0, lt=1.0)
    seed: int = Field(default=0, ge=0, le=1000)


@lru_cache(maxsize=8)
def prepared(lib: str) -> tuple[ModuleGraph, np.ndarray, np.ndarray, list[str]]:
    g = build_graph(lib)
    y, classes = label_matrix(g)
    return g, tfidf_features(g.documents), y, classes


def _check(lib: str) -> None:
    if lib not in allowed_libs():
        raise HTTPException(status_code=404, detail=f"biblioteca não permitida: {lib!r}; use {sorted(allowed_libs())}")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "libraries": sorted(allowed_libs())}


@app.get("/graph/{library}")
def graph(library: str) -> dict:
    _check(library)
    g, _, y, classes = prepared(library)
    rep = structural_report(g)
    rep.update(biblioteca=library, versao=g.version, classes=len(classes), nos_rotulados=int((y >= 0).sum()))
    return rep


@app.post("/compare")
def compare(req: CompareRequest) -> dict:
    """Uma divisão estratificada: acurácia de MLP, GCN, label spreading e regra de diretório (rótulo = subpacote)."""
    _check(req.library)
    g, x, y, classes = prepared(req.library)
    t0 = time.perf_counter()
    res = run_seed(g, x, y, len(classes), req.label_rate, req.seed,
                   methods=["regra_diretorio", "mlp", "sgc", "gcn", "label_spreading"])
    out = {m: round(v["acc"], 4) for m, v in res.items()}
    log.info("compare", extra={"library": req.library, "rate": req.label_rate, "seconds": round(time.perf_counter() - t0, 2)})
    return {"biblioteca": req.library, "taxa_de_rotulos": req.label_rate, "seed": req.seed, "acuracia": out,
            "aviso": "rótulo = subpacote de 1º nível (derivado do caminho); a regra de diretório é trivialmente forte aqui. "
                     "Veja resultados/RESULTADOS_COCHANGE.md para o rótulo independente do caminho."}
