"""Placebo before the fire (exploratory): was the land that burns in t already losing forest?

Population: forest formation (level 1) in t - 5, fire years 2017-2021. Outcome: not forest
formation in t - 2 and in t - 1. Groups, estimator, strata (resolution-6 cell with its ring x slope
band x fire year), minimum control, resolution-4 blocks, replicates and seed are those of H1.

Symmetric mask: the thematic filter of MapBiomas Fire removes from the burned area, over the whole
series, every pixel holding codes 24, 33, 29, 23, 61, 34 or 25; such a pixel could only stay in the
control. Pixels with one of those codes in t - 2 or in t - 1 leave both groups, and the area that
leaves each group is reported.

Comparison: H1 restricted to fire years 2017-2021, from the k3 table, with the same replicates as
the placebo (blocks of the domain common to both tables). Reading rule, applied in order, with
P the placebo effect, (lo, hi) its 95 % interval and U a quarter of the point effect of H1
2017-2021:

1. hi < 0: negative placebo.
2. lo > 0 and P >= U: material threat.
3. lo <= 0 or hi < U: no threat.
4. otherwise: partial threat.

The analysis stops when the lower bound of H1 2017-2021 is not above zero or when either estimate
has fewer than 30 blocks with burned area. The placebo is never subtracted from H1.
"""

import gc
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow.parquet as pq

from nadir.errors import SourceError
from nadir.estudio import categorias as cat
from nadir.estudio.categorias import BOSQUE, CATEGORIA, CATEGORIA_A_NIVEL1, Tabla
from nadir.estudio.estimador import (
    MIN_BLOQUES,
    REPLICAS,
    SEMILLA,
    Estimador,
    bootstrap_conjunto,
    resumen,
)

TABLA = "p5"
ANIOS = (2017, 2021)
CODIGOS_FILTRO = (24, 33, 29, 23, 61, 34, 25)
GRUPOS = {0: "control", 1: "quemado"}
SIN_AMENAZA = "sin amenaza"
PARCIAL = "amenaza parcial"
MATERIAL = "amenaza material"
NEGATIVO = "placebo negativo"
NOTA = (
    "exploratorio, fuera de Holm; población: Formación boscosa en t - 5; resultado: no Formación "
    "boscosa en t - 2 y en t - 1; años de fuego 2017 a 2021; máscara simétrica de los códigos "
    "24, 33, 29, 23, 61, 34 y 25 en t - 2 o t - 1"
)

_FILTRO = np.zeros(256, dtype=bool)
_FILTRO[list(CODIGOS_FILTRO)] = True


def cargar_placebo(ruta: Path) -> tuple[Tabla, dict[str, float]]:
    """The p5 table with the previous class, the outcome and the mask applied.

    Returns the table (keys celda, anio, grupo, tramo, l0, y) and the area, in hectares summed over
    fire years, that the mask takes out of each group among pixels of forest formation in t - 5.
    """
    archivo = pq.ParquetFile(ruta)
    metadatos = archivo.schema_arrow.metadata or {}
    if metadatos.get(b"tabla") != TABLA.encode():
        raise SourceError(f"{ruta} is not the {TABLA} table")
    columnas = ["celda", "anio", "grupo", "tramo", "c0", "c1", "c2", "area_m2", "n_px"]
    llaves = ["celda", "anio", "grupo", "tramo", "l0", "y"]
    fuera = dict.fromkeys(GRUPOS.values(), 0.0)
    partes = []
    for lote in archivo.iter_batches(batch_size=4_000_000, columns=columnas):
        d = lote.to_pandas()
        d = d[d.grupo.isin(list(GRUPOS))]
        d["l0"] = CATEGORIA_A_NIVEL1[CATEGORIA[d.c0.to_numpy()]]
        enmascarado = _FILTRO[d.c1.to_numpy()] | _FILTRO[d.c2.to_numpy()]
        bosque = d.l0.to_numpy() == BOSQUE
        for g, nombre in GRUPOS.items():
            sel = enmascarado & bosque & (d.grupo.to_numpy() == g)
            fuera[nombre] += float(d.area_m2.to_numpy()[sel].sum())
        d = d[~enmascarado]
        l1 = CATEGORIA_A_NIVEL1[CATEGORIA[d.c1.to_numpy()]]
        l2 = CATEGORIA_A_NIVEL1[CATEGORIA[d.c2.to_numpy()]]
        d["y"] = ((l1 != BOSQUE) & (l2 != BOSQUE)).astype(np.uint8)
        partes.append(d.groupby(llaves, sort=False)[["area_m2", "n_px"]].sum().reset_index())
        del d
    t = pd.concat(partes, ignore_index=True)
    t = t.groupby(llaves, sort=False)[["area_m2", "n_px"]].sum().reset_index()
    for res in (7, 6, 5, 4, 3):
        t[f"r{res}"] = cat.padre(t["celda"].to_numpy(), res)
    return t, {k: round(v / 1e4, 1) for k, v in fuera.items()}


def cargar_h1(ruta: Path) -> Tabla:
    """The k3 table restricted to fire years 2017-2021, with the outcome of H1 as `y`."""
    t = cat.preparar(cat.cargar(ruta, anio_max=ANIOS[1], anio_min=ANIOS[0]))
    t["y"] = ((t.l1.to_numpy() != BOSQUE) & (t.l2.to_numpy() != BOSQUE)).astype(np.uint8)
    return t


def lectura(efecto_pp: float, ic95_pp: tuple[float, float], h1_pp: float) -> str:
    """Reading of the placebo by the rule of the amendment (see the module docstring)."""
    lo, hi = ic95_pp
    umbral = h1_pp / 4
    if hi < 0:
        return NEGATIVO
    if lo > 0 and efecto_pp >= umbral:
        return MATERIAL
    if lo <= 0 or hi < umbral:
        return SIN_AMENAZA
    return PARCIAL


def _estimador(t: Tabla, bloques: npt.NDArray[np.int64]) -> Estimador:
    previa = t.l0.to_numpy() == BOSQUE
    return Estimador(t, previa, t.y.to_numpy(dtype=float), 1, 6, 4, bloques)


def _fila(e: Estimador, rep: npt.NDArray[np.float64]) -> dict[str, Any]:
    efecto, pq_, pc = e.efecto(np.ones(e.nb))
    salida = resumen(efecto, rep)
    salida.update(
        {
            "p_quemado": round(100 * pq_, 3),
            "p_control_estandarizado": round(100 * pc, 3),
            "area_quemada_ha": round(e.area_q_total / 1e4, 1),
            "area_quemada_fuera_ha": round(e.area_q_fuera / 1e4, 1),
            "estratos": e.estratos,
            "bloques_con_quemado": e.bloques_con_quemado,
        }
    )
    return salida


def contrastar(placebo: Tabla, h1: Tabla, replicas: int = REPLICAS) -> dict[str, Any]:
    """Placebo and H1 2017-2021 on loaded tables, with common replicates and the reading."""
    bloques = np.union1d(placebo.r4.to_numpy(), h1.r4.to_numpy()).astype(np.int64)
    ep = _estimador(placebo, bloques)
    eh = _estimador(h1, bloques)
    for nombre, e in (("placebo", ep), ("H1 2017-2021", eh)):
        if e.bloques_con_quemado < MIN_BLOQUES:
            raise SourceError(
                f"{nombre}: {e.bloques_con_quemado} blocks with burned area, fewer than "
                f"{MIN_BLOQUES}; stopped by the rule of the amendment"
            )
    rep = bootstrap_conjunto(
        [lambda w: ep.efecto(w)[0], lambda w: eh.efecto(w)[0]], len(bloques), replicas=replicas
    )
    fp, fh = _fila(ep, rep[:, 0]), _fila(eh, rep[:, 1])
    if fh["ic95_pp"][0] <= 0:
        raise SourceError(
            "the lower bound of H1 2017-2021 is not above zero; the threshold of the reading "
            "rule has no meaning, stopped by the rule of the amendment"
        )
    umbral = round(fh["efecto_pp"] / 4, 3)
    fp["umbral_pp"] = umbral
    fp["lectura"] = lectura(fp["efecto_pp"], (fp["ic95_pp"][0], fp["ic95_pp"][1]), fh["efecto_pp"])
    return {"placebo": fp, "H1_2017_2021": fh, "bloques_r4_universo": int(bloques.size)}


def analizar(tablas: Path, tablas_placebo: Path, replicas: int = REPLICAS) -> dict[str, Any]:
    """Placebo from `tablas_placebo`/p5.parquet against H1 2017-2021 from `tablas`/k3.parquet."""
    placebo, fuera = cargar_placebo(tablas_placebo / f"{TABLA}.parquet")
    gc.collect()
    h1 = cargar_h1(tablas / "k3.parquet")
    resultados = contrastar(placebo, h1, replicas)
    resultados["placebo"]["mascara_fuera_ha_sumado_por_anio"] = fuera
    return {"semilla": SEMILLA, "replicas": replicas, "nota": NOTA, **resultados}
