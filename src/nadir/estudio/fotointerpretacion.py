"""Blind photointerpretation of the differential error of H1 (exploratory): sample and scoring.

Domain: the pixels of H1, read one by one: forest formation (level 1) in t - 1, fire years
2013-2021, burned once (group 1) and never burned (control), only eligible strata (at least 100
control pixels over the resolution-6 cell with its ring x slope band x fire year).

Sample in pairs: a burned pixel drawn at random over the whole domain, weighted by area (two
stages: a row of the k3 table by its area, then a pixel of that row at random), and for each one a
control pixel drawn at random, weighted by area, from the control pool of the same stratum (the
cells of the ring around its resolution-6 cell, same slope band and year). The share of converted
controls then estimates the standardised control of H1.

The sample is blind: both groups are mixed in random order under a 4-character ID that does not
reveal the group. The key (ID, group, map classes) stays apart and its sha256 is recorded before
the interpretation starts.

Scoring: reference outcome = not forest in t + 3 by the interpreter; map outcome = that of H1 (not
forest in t + 2 and in t + 3). Per group: error (map and reference disagree) and net bias (map
share minus reference share). Differential error D_e = net bias of the burned minus net bias of the
control. Pair bootstrap, 2000 replicates, seed 20240202. Reading against e* = 22.1 pp (lower bound
of H1), in order: robust if the upper bound of D_e is below e*; not robust if its lower bound is
e* or more; otherwise inconclusive. More than 20 % undeterminable in t + 3 in either group stops it.
"""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h3.api.numpy_int as h3n
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow.parquet as pq

from nadir import celdas, exportacion
from nadir.capas import cobertura, elevacion, fuego
from nadir.errors import SourceError
from nadir.estudio import tablas
from nadir.estudio.categorias import BOSQUE, CATEGORIA, CATEGORIA_A_NIVEL1
from nadir.estudio.estimador import MIN_CONTROL_PX, REPLICAS, SEMILLA

N_PARES = 200
DESFASES = tablas.TABLAS["k3"][0]
ANIOS = tablas.TABLAS["k3"][1]
E_ESTRELLA_PP = 22.1
MAX_NO_DETERMINABLE = 0.20
ALFABETO = "ACDEFHJKLMNPRTUVWXY3479"
BOSQUE_REF = "bosque"
NO_DETERMINABLE = "no determinable"
CLASES = (BOSQUE_REF, "natural no boscosa", "agro/silvicultura", "otra", NO_DETERMINABLE)
FUENTES = ("Google Earth Pro", "Sentinel-2", "Landsat")
ROBUSTA = "H1 robusta al error diferencial"
NO_ROBUSTA = "H1 no robusta"
NO_CONCLUYENTE = "no concluyente"


def _nivel1(codigos: npt.NDArray[np.uint8]) -> npt.NDArray[np.int64]:
    return np.asarray(CATEGORIA_A_NIVEL1[CATEGORIA[codigos]], dtype=np.int64)


def leer_dominio(ruta: Path) -> pd.DataFrame:
    """Rows of the k3 table with forest formation in t - 1 and group 0 or 1, with r6."""
    archivo = pq.ParquetFile(ruta)
    partes = []
    for lote in archivo.iter_batches(batch_size=4_000_000):
        d = lote.to_pandas()
        d = d[d.grupo.isin([0, 1]) & (_nivel1(d.c0.to_numpy()) == BOSQUE)]
        partes.append(d)
    t = pd.concat(partes, ignore_index=True)
    t["r6"] = np.fromiter(
        (h3n.cell_to_parent(int(c), 6) for c in t.celda.to_numpy()), dtype=np.int64, count=len(t)
    )
    return t


def _clave_estrato(
    r6: Iterable[int], tramo: Iterable[int], anio: Iterable[int]
) -> list[tuple[int, int, int]]:
    return [(int(a), int(b), int(c)) for a, b, c in zip(r6, tramo, anio, strict=True)]


def sortear(
    dominio: pd.DataFrame,
    n_pares: int = N_PARES,
    semilla: int = SEMILLA,
    min_control: int = MIN_CONTROL_PX,
) -> pd.DataFrame:
    """Rows of the pairs: `fila_q` and `fila_c` index `dominio`; one line per pair."""
    rng = np.random.default_rng(semilla)
    control = dominio[dominio.grupo == 0]
    quemado = dominio[dominio.grupo == 1]
    pool: dict[tuple[int, int, int], npt.NDArray[np.int64]] = {
        k: np.asarray(v, dtype=np.int64)
        for k, v in control.groupby(["r6", "tramo", "anio"], sort=False).indices.items()
    }
    indices_control = control.index.to_numpy()
    npx_control = control.n_px.to_numpy()
    area_control = control.area_m2.to_numpy()

    def candidatos(r6: int, tramo: int, anio: int) -> npt.NDArray[np.int64]:
        partes = [pool[k] for v in h3n.grid_disk(r6, 1) if (k := (int(v), tramo, anio)) in pool]
        return np.concatenate(partes) if partes else np.zeros(0, dtype=np.int64)

    estratos = sorted(set(_clave_estrato(quemado.r6, quemado.tramo, quemado.anio)))
    elegible = {k for k in estratos if npx_control[candidatos(*k)].sum() >= min_control}
    claves_q = _clave_estrato(quemado.r6, quemado.tramo, quemado.anio)
    q = quemado[np.array([k in elegible for k in claves_q], dtype=bool)]
    if q.empty:
        raise SourceError("no burned forest in eligible strata")
    # Pixels are drawn without replacement: each draw lowers the pixels left in its row, so a row
    # is drawn in proportion to the area of the pixels it still has.
    area_px_q = q.area_m2.to_numpy() / q.n_px.to_numpy()
    quedan_q = q.n_px.to_numpy().astype(np.float64)
    area_px_c = area_control / npx_control
    quedan_c = npx_control.astype(np.float64)
    r6q, trq, anq = (q[c].to_numpy(dtype=np.int64) for c in ("r6", "tramo", "anio"))
    filas = []
    for par in range(n_pares):
        peso = area_px_q * quedan_q
        if peso.sum() <= 0:
            raise SourceError("fewer burned pixels than pairs")
        i = int(rng.choice(len(q), p=peso / peso.sum()))
        quedan_q[i] -= 1
        cand = candidatos(int(r6q[i]), int(trq[i]), int(anq[i]))
        pc = area_px_c[cand] * quedan_c[cand]
        if pc.sum() <= 0:
            raise SourceError(f"pair {par}: no control pixel left in its stratum")
        j = cand[int(rng.choice(len(cand), p=pc / pc.sum()))]
        quedan_c[j] -= 1
        filas.append({"par": par, "fila_q": int(q.index[i]), "fila_c": int(indices_control[j])})
    return pd.DataFrame(filas)


def _clave_fila(fila: dict[str, Any], lista7: npt.NDArray[np.int64]) -> int:
    """The integer key of a k3 row, as the table builder packs it."""
    celda = int(fila["celda"])
    pos = int(np.searchsorted(lista7, celda))
    if pos >= lista7.size or int(lista7[pos]) != celda:
        raise SourceError(f"cell {celda} is not in the cell map")
    clave = (pos << 4) | (int(fila["anio"]) - 2010)
    clave = (clave << 2) | int(fila["grupo"])
    clave = (clave << 2) | int(fila["tramo"])
    clave = (clave << 1) | int(fila["banda"])
    for c in ("c0", "c1", "c2"):
        clave = (clave << 8) | int(fila[c])
    return clave


def _registro(t: pd.DataFrame, i: int) -> dict[str, Any]:
    """One row as a dict with each column in its own type (no upcast of int64 to float)."""
    return {c: t.at[i, c] for c in t.columns}


@dataclass(frozen=True)
class Pixel:
    fila: int
    columna: int


def localizar(
    bruto: Path, insumos: tablas.Insumos, filas_k3: pd.DataFrame
) -> dict[int, list[Pixel]]:
    """Pixels of each k3 row given (by its index), read with the rules of the table builder.

    Stops when a row does not get back exactly its number of pixels.
    """
    cob = cobertura.abrir(bruto)
    anual, mensual = fuego.abrir(bruto)
    mensual.cerrar()
    try:
        g = cob.grilla
        if not exportacion.misma_grilla(g, anual.grilla):
            raise SourceError("land cover and fire exports are not on the same grid")
        mapa = celdas.abrir(insumos.celdas, g)
        lista7, pos7 = mapa.padres(tablas.RESOLUCION)
        por_clave = {
            _clave_fila(_registro(filas_k3, int(i)), lista7): int(i) for i in filas_k3.index
        }
        claves = np.array(sorted(por_clave), dtype=np.int64)
        celdas_buscadas = np.unique(claves >> 33)
        anios_buscados = sorted({int(a) for a in filas_k3.anio})
        anios_cob = sorted({a + d for a in anios_buscados for d in DESFASES})
        hallados: dict[int, list[Pixel]] = {i: [] for i in por_clave.values()}
        for fila in range(0, g.alto, tablas.FRANJA):
            filas = min(tablas.FRANJA, g.alto - fila)
            idx8 = mapa.indices(fila, filas)
            base = idx8 != celdas.SIN_CELDA
            idx = np.zeros(idx8.shape, dtype=np.int64)
            idx[base] = pos7[idx8[base].astype(np.int64)]
            base &= np.isin(idx, celdas_buscadas)
            if not base.any():
                continue
            quemas = {a: anual.leer(fuego.banda_anual(a), fila, filas) for a in fuego.ANIOS}
            dentro = base & (quemas[fuego.ANIOS[0]] != fuego.FUERA)
            veces = np.zeros(idx.shape, dtype=np.uint8)
            for qa in quemas.values():
                veces += (qa == fuego.QUEMADO).astype(np.uint8)
            tram = elevacion.leer_tramos(insumos.pendiente, g, fila, filas)
            dentro &= tram != elevacion.SIN_TRAMO
            clases = {a: cob.leer(cobertura.banda(a), fila, filas) for a in anios_cob}
            for anio in anios_buscados:
                leidas = [clases[anio + d] for d in DESFASES]
                valido = dentro.copy()
                for c in leidas:
                    valido &= (
                        (c != cobertura.SIN_DATO)
                        & (c != cobertura.FUERA)
                        & (c != tablas.NO_OBSERVADO)
                    )
                grupo = np.full(idx.shape, -1, dtype=np.int8)
                quem = quemas[anio] == fuego.QUEMADO
                grupo[veces == 0] = 0
                grupo[quem & (veces == 1)] = 1
                usar = valido & (grupo >= 0)
                if not usar.any():
                    continue
                clave = idx[usar].astype(np.int64)
                clave = (clave << 4) | anio - 2010
                clave = (clave << 2) | grupo[usar].astype(np.int64)
                clave = (clave << 2) | tram[usar].astype(np.int64)
                clave = (clave << 1) | tablas._banda(insumos, g, anio - 1, fila, filas, usar)
                for c in leidas:
                    clave = (clave << 8) | c[usar].astype(np.int64)
                acierto = np.isin(clave, claves)
                if not acierto.any():
                    continue
                rr, cc = np.nonzero(usar)
                for k, r, c in zip(clave[acierto], rr[acierto], cc[acierto], strict=True):
                    hallados[por_clave[int(k)]].append(Pixel(fila + int(r), int(c)))
    finally:
        cob.cerrar()
        anual.cerrar()
    for i, pixeles in hallados.items():
        esperado = int(filas_k3.loc[i, "n_px"])
        if len(pixeles) != esperado:
            raise SourceError(f"row {i}: {len(pixeles)} pixels found, the table has {esperado}")
    return hallados


def _ids(n: int, rng: np.random.Generator) -> list[str]:
    vistos: set[str] = set()
    salida: list[str] = []
    while len(salida) < n:
        i = "".join(rng.choice(list(ALFABETO), size=4))
        if i not in vistos:
            vistos.add(i)
            salida.append(i)
    return salida


def armar_clave(
    dominio: pd.DataFrame,
    pares: pd.DataFrame,
    pixeles: dict[int, list[Pixel]],
    grilla: exportacion.Grilla,
    semilla: int = SEMILLA,
) -> pd.DataFrame:
    """One line per point with its ID, group, pixel, coordinates and map classes, in blind order."""
    rng = np.random.default_rng(semilla + 1)
    usados: dict[int, set[int]] = {}
    puntos = []
    for par in pares.itertuples(index=False):
        for col in ("fila_q", "fila_c"):
            i = int(getattr(par, col))
            libres = [k for k in range(len(pixeles[i])) if k not in usados.setdefault(i, set())]
            if not libres:
                raise SourceError(f"row {i} has no pixel left for another draw")
            k = libres[int(rng.integers(len(libres)))]
            usados[i].add(k)
            p = pixeles[i][k]
            f = _registro(dominio, i)
            puntos.append(
                {
                    "par": int(par.par),
                    "grupo": int(f["grupo"]),
                    "anio": int(f["anio"]),
                    "fila": p.fila,
                    "columna": p.columna,
                    "lat": grilla.norte - (p.fila + 0.5) * grilla.paso,
                    "lon": grilla.oeste + (p.columna + 0.5) * grilla.paso,
                    "celda_r7": int(f["celda"]),
                    "tramo": int(f["tramo"]),
                    "c_t_menos_1": int(f["c0"]),
                    "c_t_mas_2": int(f["c1"]),
                    "c_t_mas_3": int(f["c2"]),
                    "y_mapa": int(
                        _nivel1(np.array([f["c1"]], dtype=np.uint8))[0] != BOSQUE
                        and _nivel1(np.array([f["c2"]], dtype=np.uint8))[0] != BOSQUE
                    ),
                }
            )
    clave = pd.DataFrame(puntos)
    clave = clave.iloc[rng.permutation(len(clave))].reset_index(drop=True)
    clave.insert(0, "id", _ids(len(clave), rng))
    return clave


def huella(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


# ---------------------------------------------------------------- scoring


@dataclass(frozen=True)
class Medidas:
    error_q: float
    error_c: float
    sesgo_q: float
    sesgo_c: float
    d_e: float
    acuerdo_t1_q: float
    acuerdo_t1_c: float
    efecto_ref: float


def _media(x: npt.NDArray[np.float64]) -> float:
    x = x[~np.isnan(x)]
    return float(x.mean()) if x.size else float("nan")


def medidas(
    ymap_q: npt.NDArray[np.float64],
    yref_q: npt.NDArray[np.float64],
    ymap_c: npt.NDArray[np.float64],
    yref_c: npt.NDArray[np.float64],
    t1_q: npt.NDArray[np.float64],
    t1_c: npt.NDArray[np.float64],
) -> Medidas:
    """Measures in percent from arrays by pair; NaN marks an undeterminable reference."""
    vq = ~np.isnan(yref_q)
    vc = ~np.isnan(yref_c)
    eq = _media(np.where(vq, (ymap_q != yref_q).astype(float), np.nan))
    ec = _media(np.where(vc, (ymap_c != yref_c).astype(float), np.nan))
    sq = _media(np.where(vq, ymap_q, np.nan)) - _media(yref_q)
    sc = _media(np.where(vc, ymap_c, np.nan)) - _media(yref_c)
    return Medidas(
        100 * eq,
        100 * ec,
        100 * sq,
        100 * sc,
        100 * (sq - sc),
        100 * _media(t1_q),
        100 * _media(t1_c),
        100 * (_media(yref_q) - _media(yref_c)),
    )


def lectura(ic_d_e: tuple[float, float], e_estrella: float = E_ESTRELLA_PP) -> str:
    lo, hi = ic_d_e
    if hi < e_estrella:
        return ROBUSTA
    if lo >= e_estrella:
        return NO_ROBUSTA
    return NO_CONCLUYENTE


def _referencia(clase: pd.Series) -> npt.NDArray[np.float64]:
    """1 when not forest, 0 when forest, NaN when undeterminable."""
    c = clase.astype(str).str.strip().str.lower()
    desconocidas = sorted(set(c) - set(CLASES))
    if desconocidas:
        raise SourceError(f"classes outside the legend: {desconocidas}")
    return np.where(c == NO_DETERMINABLE, np.nan, (c != BOSQUE_REF).astype(float))


def puntuar(
    clave: pd.DataFrame, respuestas: pd.DataFrame, replicas: int = REPLICAS
) -> dict[str, Any]:
    """Join the answers to the key and apply the measures and the reading rule."""
    faltan = sorted(set(clave.id) - set(respuestas.id))
    if faltan:
        raise SourceError(f"{len(faltan)} points without an answer, e.g. {faltan[:5]}")
    con_t1 = "clase_t_menos_1" in respuestas.columns
    columnas = ["id", "clase_t_mas_3"] + (["clase_t_menos_1"] if con_t1 else [])
    d = clave.merge(respuestas[columnas], on="id")
    d["y_ref"] = _referencia(d.clase_t_mas_3)
    t1 = _referencia(d.clase_t_menos_1) if con_t1 else np.full(len(d), np.nan)
    d["t1_ok"] = np.where(np.isnan(t1), np.nan, (t1 == 0).astype(float))
    nd = {
        g: float(np.isnan(d.y_ref[d.grupo == k]).mean())
        for k, g in ((1, "quemado"), (0, "control"))
    }
    salida: dict[str, Any] = {
        "puntos": len(d),
        "no_determinable_t_mas_3": {
            g: int(np.isnan(d.y_ref[d.grupo == k]).sum())
            for k, g in ((1, "quemado"), (0, "control"))
        },
    }
    if con_t1:
        salida["no_determinable_t_menos_1"] = {
            g: int(np.isnan(t1[d.grupo.to_numpy() == k]).sum())
            for k, g in ((1, "quemado"), (0, "control"))
        }
    if max(nd.values()) > MAX_NO_DETERMINABLE:
        salida["detenido"] = (
            f"more than {int(MAX_NO_DETERMINABLE * 100)} % undeterminable in t + 3 in a group"
        )
        return salida
    q = d[d.grupo == 1].set_index("par").sort_index()
    c = d[d.grupo == 0].set_index("par").sort_index()
    if not q.index.equals(c.index):
        raise SourceError("every pair needs one burned and one control point")

    salida.update(_estimar(q, c, replicas, con_t1))
    ic = salida["d_e"]["ic95_pp"]
    salida["e_estrella_pp"] = E_ESTRELLA_PP
    salida["lectura"] = lectura((ic[0], ic[1]))
    vistos = sorted(set(PRECLASIFICADOS_E13) & set(d.id))
    if vistos:
        pares = set(d.par[d.id.isin(vistos)])
        resto = ~q.index.isin(list(pares))
        sens = _estimar(q[resto], c[resto], replicas, con_t1)
        sens["ids_excluidos"] = vistos
        sens["pares_excluidos"] = len(pares)
        sens["nota"] = "descriptive sensitivity (amendment E-13): no reading rule"
        salida["sin_preclasificados_e13"] = sens
    salida["replicas"] = replicas
    salida["semilla"] = SEMILLA
    return salida


def _estimar(q: pd.DataFrame, c: pd.DataFrame, replicas: int, con_t1: bool) -> dict[str, Any]:
    """Point measures and pair-bootstrap intervals for paired burned and control rows."""

    def calc(ix: npt.NDArray[np.int64]) -> Medidas:
        return medidas(
            q.y_mapa.to_numpy(float)[ix],
            q.y_ref.to_numpy(float)[ix],
            c.y_mapa.to_numpy(float)[ix],
            c.y_ref.to_numpy(float)[ix],
            q.t1_ok.to_numpy(float)[ix],
            c.t1_ok.to_numpy(float)[ix],
        )

    n = len(q)
    base = calc(np.arange(n))
    rng = np.random.default_rng(SEMILLA)
    rep = np.array([list(calc(rng.integers(0, n, n)).__dict__.values()) for _ in range(replicas)])
    salida: dict[str, Any] = {"pares": n}
    for j, nombre in enumerate(base.__dict__):
        if nombre.startswith("acuerdo_t1") and not con_t1:
            continue  # t - 1 was not interpreted (amendment E-12)
        valor = getattr(base, nombre)
        lo, hi = np.nanpercentile(rep[:, j], [2.5, 97.5])
        salida[nombre] = {
            "pp": round(valor, 3),
            "ic95_pp": [round(float(lo), 3), round(float(hi), 3)],
        }
    return salida


def escribir_json(datos: dict[str, Any], ruta: Path) -> None:
    if ruta.exists():
        raise SourceError(f"refusing to overwrite {ruta}")
    texto = json.dumps(datos, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ruta.write_bytes(texto.encode("utf-8"))


def _region_de_puntos(
    lat: npt.NDArray[np.float64], lon: npt.NDArray[np.float64], limites: Path, campo: str
) -> list[str]:
    from shapely import STRtree, points
    from shapely.geometry import shape

    datos = json.loads(limites.read_text(encoding="utf-8"))
    nombres = [str(f["properties"][campo]) for f in datos["features"]]
    geoms = [shape(f["geometry"]) for f in datos["features"]]
    arbol = STRtree(geoms)
    i_pt, i_reg = arbol.query(points(lon, lat), predicate="within")
    salida = ["sin_region"] * len(lat)
    for a, b in zip(i_pt, i_reg, strict=True):
        salida[int(a)] = nombres[int(b)]
    return salida


def preparar(
    bruto: Path,
    insumos: tablas.Insumos,
    carpeta_tablas: Path,
    limites: Path,
    salida: Path,
    carpeta_clave: Path,
    n_pares: int = N_PARES,
    campo: str = "nombre",
) -> dict[str, Any]:
    """Draw the sample and write the blind files to `salida` and the key to `carpeta_clave`.

    Returns the allocation by year and region and the sha256 of the key. Never overwrites.
    """
    from nadir.estudio import planilla

    rutas = [
        carpeta_clave / "clave.csv",
        salida / "puntos_ciegos.kml",
        salida / "planilla_fotointerpretacion.xlsx",
        salida / "vista_respaldo_gee.js",
        salida / "reparto.json",
    ]
    for r in rutas:
        if r.exists():
            raise SourceError(f"refusing to overwrite {r}")
    dominio = leer_dominio(carpeta_tablas / "k3.parquet")
    pares = sortear(dominio, n_pares)
    usadas = sorted({*pares.fila_q.tolist(), *pares.fila_c.tolist()})
    pixeles = localizar(bruto, insumos, dominio.loc[usadas])
    cob = cobertura.abrir(bruto)
    grilla = cob.grilla
    cob.cerrar()
    clave = armar_clave(dominio, pares, pixeles, grilla)
    clave["region"] = _region_de_puntos(clave.lat.to_numpy(), clave.lon.to_numpy(), limites, campo)
    carpeta_clave.mkdir(parents=True, exist_ok=True)
    salida.mkdir(parents=True, exist_ok=True)
    clave.to_csv(rutas[0], index=False, lineterminator="\n", float_format="%.7f")
    planilla.kml(clave, grilla, rutas[1])
    planilla.excel(clave, rutas[2])
    planilla.vista_gee(clave, grilla, rutas[3])
    q = clave[clave.grupo == 1]
    reparto: dict[str, Any] = {
        "pares": int(n_pares),
        "semilla": SEMILLA,
        "pares_por_anio": {str(k): int(v) for k, v in q.anio.value_counts().sort_index().items()},
        "pares_por_region_del_quemado": {
            str(k): int(v) for k, v in q.region.value_counts().items()
        },
        "puntos_por_region": {str(k): int(v) for k, v in clave.region.value_counts().items()},
        "sha256_clave": huella(rutas[0]),
    }
    escribir_json(reparto, rutas[4])
    return reparto


# Column labels of the simplified sheet (amendment E-12) and the field each one feeds.
ETIQUETAS_SIMPLES = {
    "ID": "id",
    "¿Qué hay en el cuadrado?": "clase_t_mas_3",
    "Fecha de la imagen": "fecha_imagen_t_mas_3",
    "Fuente de la imagen": "fuente_t_mas_3",
}


def leer_respuestas(ruta: Path) -> pd.DataFrame:
    """The 'puntos' sheet of the returned Excel file, in either sheet layout (the simplified one
    has a notice in its first row and the column labels in the second)."""
    crudo = pd.read_excel(ruta, sheet_name="puntos", dtype=str, header=None)
    filas_id = [i for i in range(min(5, len(crudo))) if "ID" in set(crudo.iloc[i].dropna())]
    cabecera = filas_id[0] if filas_id else 0
    hoja = pd.read_excel(ruta, sheet_name="puntos", dtype=str, header=cabecera)
    if "ID" in hoja.columns:
        faltan = [e for e in ETIQUETAS_SIMPLES if e not in hoja.columns]
        if faltan:
            raise SourceError(f"{ruta.name}: columns {faltan} are missing")
        hoja = hoja.rename(columns=ETIQUETAS_SIMPLES)
    hoja = hoja[hoja["id"].notna()].copy()
    hoja["id"] = hoja["id"].str.strip()
    hoja["clase_t_mas_3"] = hoja["clase_t_mas_3"].fillna("")
    return hoja


def reducir(clave: pd.DataFrame, n_pares: int, semilla: int = SEMILLA + 2) -> pd.DataFrame:
    """Both points of the first `n_pares` draws (pairs 0 to n_pares - 1), in a new random order
    numbered from 1. The draws are random, so the first ones are a random sample of pairs."""
    sub = clave[clave.par < n_pares]
    if sub.par.nunique() != n_pares or len(sub) != 2 * n_pares:
        raise SourceError(f"the key does not hold {n_pares} complete pairs")
    rng = np.random.default_rng(semilla)
    sub = sub.iloc[rng.permutation(len(sub))].reset_index(drop=True)
    sub.insert(0, "n", np.arange(1, len(sub) + 1))
    return sub


def leer_clave(ruta: Path) -> pd.DataFrame:
    """The key written by `preparar`."""
    return pd.read_csv(ruta, dtype={"id": str})


# Amendment E-13: points whose suggested class the interpreter saw before classifying them.
PRECLASIFICADOS_E13 = ("TDJN", "CEWT", "9NNK", "AVTR")

SHA256_CLAVE_E10 = "249d835ce7178fc308470bf173c6407808ff55d57cc17be44a74ae4acffb5eef"


def preparar_reducida(
    bruto: Path, ruta_clave: Path, n_pares: int, salida: Path, carpeta_clave: Path
) -> dict[str, Any]:
    """Amendment E-12: the first `n_pares` pairs of the E-10 key, only t + 3, simplified files.

    The key is read only by this code, to filter by pair; nothing about groups is printed."""
    from nadir.estudio import planilla

    if huella(ruta_clave) != SHA256_CLAVE_E10:
        raise SourceError(f"{ruta_clave.name} is not the key sealed in amendment E-10")
    rutas = [
        carpeta_clave / "clave_t3.csv",
        salida / "planilla_t3.xlsx",
        salida / "puntos_t3.kml",
        salida / "vista_respaldo_gee_t3.js",
    ]
    for r in rutas:
        if r.exists():
            raise SourceError(f"refusing to overwrite {r}")
    sub = reducir(leer_clave(ruta_clave), n_pares)
    cob = cobertura.abrir(bruto)
    grilla = cob.grilla
    cob.cerrar()
    carpeta_clave.mkdir(parents=True, exist_ok=True)
    salida.mkdir(parents=True, exist_ok=True)
    sub.to_csv(rutas[0], index=False, lineterminator="\n", float_format="%.7f")
    planilla.excel_simple(sub, rutas[1])
    planilla.kml_simple(sub, grilla, rutas[2])
    planilla.vista_gee(sub.sort_values("n"), grilla, rutas[3])
    return {"puntos": len(sub), "pares": n_pares, "sha256_clave_t3": huella(rutas[0])}
