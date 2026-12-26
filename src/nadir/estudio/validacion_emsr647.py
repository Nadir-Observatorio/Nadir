"""Accuracy of MapBiomas Fire against the Copernicus EMS delineation EMSR647 (second event).

Reference: the burnt-area layer (`observedEventA`) of the last monitoring product of each area
of interest of EMSR647 (Forest Fires in Chile, February 2023), independent of Fire. AOI03 has
only a first estimate and stays out.

Domain: the union of the six areas of interest, minus what the image footprint marks
"Not Analysed", inside Fire's mapping mask (value other than 255). Fire burned = the 2023 monthly
product with February as burn month. Everything is read on Fire's native grid, by pixel centre.

Design of the 2024 check (8.3): strata burned and unburned by Fire, 300 points per stratum, seed
20240202, a minimum distance of 200 m between points by row and by column (Chebyshev), estimates
weighted by stratum area (Olofsson et al. 2014). A secondary reading drops the pixels whose 2023
land cover is one of the codes Fire's thematic filter removes from the burned area.
"""

import hashlib
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from nadir import exportacion
from nadir.capas import cobertura, fuego
from nadir.errors import SourceError
from nadir.estudio.validacion import MUESTRA_POR_ESTRATO, SEMILLA, Z95

ANIO = 2023
FEBRERO = 2
DISTANCIA_MINIMA_M = 200.0
CODIGOS_FILTRO = (24, 33, 29, 23, 61, 34, 25)
NO_ANALIZADO = "Not Analysed"
PRODUCTOS: dict[str, tuple[str, str]] = {
    "AOI01": (
        "EMSR647_AOI01_DEL_MONIT06_r1_RTP01_v1_vector.zip",
        "d092e22d20153066fa665007e14280677a617652f610758f045f3c1bac44d675",
    ),
    "AOI02": (
        "EMSR647_AOI02_DEL_MONIT04_r1_RTP01_v1_vector.zip",
        "d3bed143b999b5e233eec4a65e301b33f433f6966725d29ee7248b7d20a0511f",
    ),
    "AOI04": (
        "EMSR647_AOI04_DEL_MONIT04_r1_RTP01_v1_vector.zip",
        "a7d49dc39b0664eb7aecb928046a4b5cca120cafd58ecff0b7c60b707f8342d3",
    ),
    "AOI05": (
        "EMSR647_AOI05_DEL_MONIT02_r1_RTP01_v1_vector.zip",
        "2600b28723fd9bf1a4786dd9b850a44145e587770e124a34d1a72b723a66914f",
    ),
    "AOI06": (
        "EMSR647_AOI06_DEL_MONIT05_r1_RTP01_v1_vector.zip",
        "dd32249d7edf9ddba47c6d4cec5177b008d8935836a84826a12767a1c4ccc6a1",
    ),
    "AOI07": (
        "EMSR647_AOI07_DEL_MONIT04_r1_RTP01_v1_vector.zip",
        "e0a0c4bc3013cb0b112b049a9e6f1b0596cbc98421fde56cc16b393c08c2ba85",
    ),
}
RADIO_TIERRA_M = 6371008.8


@dataclass(frozen=True)
class Delineacion:
    """Polygons (EPSG:4326) of one product: area of interest, burnt area and not analysed."""

    aoi: list[Any]
    quemado: list[Any]
    no_analizado: list[Any]


def _sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        while bloque := f.read(1 << 20):
            h.update(bloque)
    return h.hexdigest()


def _capa(z: zipfile.ZipFile, producto: str, capa: str) -> list[dict[str, Any]]:
    nombres = [
        n for n in z.namelist() if n.startswith(f"{producto}_{capa}_") and n.endswith(".json")
    ]
    if len(nombres) != 1:
        raise SourceError(f"{producto}: expected one {capa} GeoJSON, found {len(nombres)}")
    datos = json.loads(z.read(nombres[0]))
    crs = str(datos.get("crs", {}).get("properties", {}).get("name", "CRS84"))
    if not crs.endswith("CRS84") and not crs.endswith("4326"):
        raise SourceError(f"{nombres[0]}: CRS {crs}, expected CRS84")
    feats: list[dict[str, Any]] = datos["features"]
    return feats


def leer_producto(ruta: Path, sha256: str) -> Delineacion:
    """The three layers of one product, after checking its sha256."""
    from shapely.geometry import shape

    if not ruta.is_file():
        raise SourceError(f"{ruta} not found")
    if _sha256(ruta) != sha256:
        raise SourceError(f"{ruta.name}: sha256 does not match the amendment")
    producto = "_".join(ruta.name.split("_")[:4])
    with zipfile.ZipFile(ruta) as z:
        aoi = [shape(f["geometry"]) for f in _capa(z, producto, "areaOfInterestA")]
        quemado = [shape(f["geometry"]) for f in _capa(z, producto, "observedEventA")]
        huella = _capa(z, producto, "imageFootprintA")
    no_analizado = [
        shape(f["geometry"]) for f in huella if f["properties"].get("obj_type") == NO_ANALIZADO
    ]
    if not aoi or not quemado:
        raise SourceError(f"{ruta.name}: no area of interest or no burnt area")
    return Delineacion(aoi, quemado, no_analizado)


@dataclass(frozen=True)
class Ventana:
    """A window of Fire's grid: first row and column and its shape."""

    fila: int
    columna: int
    alto: int
    ancho: int


def ventana_de(g: exportacion.Grilla, limites: tuple[float, float, float, float]) -> Ventana:
    oeste, sur, este, norte = limites
    f0 = max(0, math.floor((g.norte - norte) / g.paso))
    f1 = min(g.alto, math.ceil((g.norte - sur) / g.paso))
    c0 = max(0, math.floor((oeste - g.oeste) / g.paso))
    c1 = min(g.ancho, math.ceil((este - g.oeste) / g.paso))
    if f1 <= f0 or c1 <= c0:
        raise SourceError("the areas of interest fall outside Fire's grid")
    return Ventana(f0, c0, f1 - f0, c1 - c0)


def rasterizar(formas: list[Any], g: exportacion.Grilla, v: Ventana) -> npt.NDArray[np.bool_]:
    """Pixels of the window whose centre falls in any of the shapes."""
    from affine import Affine
    from rasterio.features import rasterize

    if not formas:
        return np.zeros((v.alto, v.ancho), dtype=bool)
    t = Affine(g.paso, 0.0, g.oeste + v.columna * g.paso, 0.0, -g.paso, g.norte - v.fila * g.paso)
    m: npt.NDArray[np.bool_] = rasterize(
        [(f, 1) for f in formas], out_shape=(v.alto, v.ancho), transform=t, fill=0, dtype="uint8"
    ).astype(bool)
    return m


def distancia_px(g: exportacion.Grilla, v: Ventana, metros: float) -> tuple[int, int]:
    """(rows, columns) spanning `metros` at the window's mean latitude, rounded up."""
    lat = g.norte - (v.fila + v.alto / 2) * g.paso
    dy = math.radians(g.paso) * RADIO_TIERRA_M
    dx = dy * math.cos(math.radians(lat))
    return math.ceil(metros / dy), math.ceil(metros / dx)


def muestrear(
    prediccion: npt.NDArray[np.bool_],
    dominio: npt.NDArray[np.bool_],
    n: int,
    semilla: int,
    dist: tuple[int, int],
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Flat indices of the (burned, unburned) samples: one generator, burned stratum first; a
    candidate is rejected when a kept point is closer than `dist` rows and `dist` columns."""
    rng = np.random.default_rng(semilla)
    ancho = prediccion.shape[1]
    salida = []
    for nombre, estrato in (("burned", prediccion & dominio), ("unburned", ~prediccion & dominio)):
        candidatos = np.flatnonzero(estrato)
        elegidos: list[int] = []
        filas: list[int] = []
        cols: list[int] = []
        for i in rng.permutation(candidatos):
            r, c = divmod(int(i), ancho)
            if filas:
                fr, fc = np.asarray(filas), np.asarray(cols)
                if ((np.abs(fr - r) < dist[0]) & (np.abs(fc - c) < dist[1])).any():
                    continue
            elegidos.append(int(i))
            filas.append(r)
            cols.append(c)
            if len(elegidos) == n:
                break
        if len(elegidos) < n:
            raise SourceError(f"{nombre} stratum: {len(elegidos)} of {n} points")
        salida.append(np.asarray(elegidos, dtype=np.intp))
    return salida[0], salida[1]


def olofsson(
    ref_q: npt.NDArray[np.bool_],
    ref_n: npt.NDArray[np.bool_],
    area_q_ha: float,
    area_n_ha: float,
) -> dict[str, Any]:
    """Olofsson et al. (2014) estimates from the reference labels of each stratum's sample."""
    n = {"q": int(ref_q.size), "n": int(ref_n.size)}
    nij = {
        ("q", "q"): int(ref_q.sum()),
        ("q", "n"): int(n["q"] - ref_q.sum()),
        ("n", "q"): int(ref_n.sum()),
        ("n", "n"): int(n["n"] - ref_n.sum()),
    }
    if min(n.values()) < 2:
        raise SourceError("each stratum needs at least two points")
    area = {"q": area_q_ha, "n": area_n_ha}
    total = area["q"] + area["n"]
    peso = {k: v / total for k, v in area.items()}
    p = {(i, j): peso[i] * nij[(i, j)] / n[i] for i in "qn" for j in "qn"}
    oa = p[("q", "q")] + p[("n", "n")]
    u = {i: nij[(i, i)] / n[i] for i in "qn"}
    var_oa = sum(peso[i] ** 2 * u[i] * (1 - u[i]) / (n[i] - 1) for i in "qn")
    pj = p[("q", "q")] + p[("n", "q")]
    se_pj = math.sqrt(
        sum(
            peso[i] ** 2 * (nij[(i, "q")] / n[i]) * (1 - nij[(i, "q")] / n[i]) / (n[i] - 1)
            for i in "qn"
        )
    )
    prod = p[("q", "q")] / pj if pj > 0 else float("nan")
    nj = area["q"] * nij[("q", "q")] / n["q"] + area["n"] * nij[("n", "q")] / n["n"]
    var_prod = (
        (1 / nj**2)
        * (
            area["q"] ** 2 * (1 - prod) ** 2 * u["q"] * (1 - u["q"]) / (n["q"] - 1)
            + prod**2
            * area["n"] ** 2
            * (nij[("n", "q")] / n["n"])
            * (1 - nij[("n", "q")] / n["n"])
            / (n["n"] - 1)
        )
        if nj > 0
        else float("nan")
    )

    def ic(v: float, se: float) -> list[float]:
        return [round(100 * (v - Z95 * se), 1), round(100 * (v + Z95 * se), 1)]

    return {
        "puntos": n,
        "matriz_muestra": {
            "fuego_q_ref_q": nij[("q", "q")],
            "fuego_q_ref_n": nij[("q", "n")],
            "fuego_n_ref_q": nij[("n", "q")],
            "fuego_n_ref_n": nij[("n", "n")],
        },
        "dominio_ha": round(total, 1),
        "fuego_quemado_ha": round(area["q"], 1),
        "exactitud_global_pct": round(100 * oa, 1),
        "exactitud_global_ic95": ic(oa, math.sqrt(var_oa)),
        "comision_pct": round(100 * (1 - u["q"]), 1),
        "comision_ic95": ic(1 - u["q"], math.sqrt(u["q"] * (1 - u["q"]) / (n["q"] - 1))),
        "omision_pct": round(100 * (1 - prod), 1),
        "omision_ic95": ic(1 - prod, math.sqrt(var_prod)),
        "area_quemada_ajustada_ha": round(pj * total, 1),
        "area_quemada_ajustada_ic95_ha": [
            round((pj - Z95 * se_pj) * total, 1),
            round((pj + Z95 * se_pj) * total, 1),
        ],
    }


def _area_estrato(m: npt.NDArray[np.bool_], ha_fila: npt.NDArray[np.float64]) -> float:
    return float((m.sum(axis=1) * ha_fila).sum())


def evaluar(
    prediccion: npt.NDArray[np.bool_],
    referencia: npt.NDArray[np.bool_],
    dominio: npt.NDArray[np.bool_],
    filtro: npt.NDArray[np.bool_],
    ha_fila: npt.NDArray[np.float64],
    dist: tuple[int, int],
    n: int = MUESTRA_POR_ESTRATO,
    semilla: int = SEMILLA,
) -> dict[str, Any]:
    """Main reading and the secondary reading without the filtered land-cover codes."""
    bq, bn = muestrear(prediccion, dominio, n, semilla, dist)
    r, f = referencia.ravel(), filtro.ravel()
    salida: dict[str, Any] = {
        "principal": olofsson(
            r[bq],
            r[bn],
            _area_estrato(prediccion & dominio, ha_fila),
            _area_estrato(~prediccion & dominio, ha_fila),
        ),
        "referencia_quemado_en_dominio_ha": round(_area_estrato(referencia & dominio, ha_fila), 1),
    }
    kq, kn = bq[~f[bq]], bn[~f[bn]]
    dom2 = dominio & ~filtro
    secundaria = olofsson(
        r[kq],
        r[kn],
        _area_estrato(prediccion & dom2, ha_fila),
        _area_estrato(~prediccion & dom2, ha_fila),
    )
    secundaria["puntos_fuera_por_filtro"] = {
        "q": int(bq.size - kq.size),
        "n": int(bn.size - kn.size),
    }
    secundaria["dominio_fuera_por_filtro_ha"] = round(_area_estrato(dominio & filtro, ha_fila), 1)
    salida["sin_codigos_del_filtro"] = secundaria
    return salida


def validar(bruto: Path, carpeta: Path) -> dict[str, Any]:
    """Accuracy of Fire against EMSR647 with the design of the amendment."""
    from shapely.ops import unary_union

    productos = {a: leer_producto(carpeta / z, h) for a, (z, h) in PRODUCTOS.items()}
    aoi = unary_union([g for d in productos.values() for g in d.aoi])
    anual, mensual = fuego.abrir(bruto)
    anual.cerrar()
    cob = cobertura.abrir(bruto)
    try:
        g = mensual.grilla
        if not exportacion.misma_grilla(g, cob.grilla):
            raise SourceError("land cover and fire exports are not on the same grid")
        v = ventana_de(g, aoi.bounds)
        cols = slice(v.columna, v.columna + v.ancho)
        valor = mensual.leer(fuego.banda_mensual(ANIO), v.fila, v.alto)[:, cols]
        clase = cob.leer(cobertura.banda(ANIO), v.fila, v.alto)[:, cols]
    finally:
        mensual.cerrar()
        cob.cerrar()
    en_aoi = rasterizar(list(aoi.geoms) if hasattr(aoi, "geoms") else [aoi], g, v)
    no_analizado = rasterizar([x for d in productos.values() for x in d.no_analizado], g, v)
    referencia = rasterizar([x for d in productos.values() for x in d.quemado], g, v)
    dentro = valor != fuego.FUERA
    dominio = en_aoi & ~no_analizado & dentro
    prediccion = valor == FEBRERO
    filtro = np.isin(clase, CODIGOS_FILTRO)
    ha_fila = g.area_filas_m2(v.fila, v.alto) / 10_000.0
    dist = distancia_px(g, v, DISTANCIA_MINIMA_M)
    salida = evaluar(prediccion, referencia, dominio, filtro, ha_fila, dist)
    salida.update(
        {
            "productos": {a: z for a, (z, _) in PRODUCTOS.items()},
            "anio_fuego": ANIO,
            "mes_fuego": FEBRERO,
            "distancia_minima_px": {"filas": dist[0], "columnas": dist[1]},
            "aoi_fuera_de_fuego_ha": round(_area_estrato(en_aoi & ~dentro, ha_fila), 1),
            "no_analizado_ha": round(_area_estrato(en_aoi & no_analizado & dentro, ha_fila), 1),
            "semilla": SEMILLA,
        }
    )
    return salida
