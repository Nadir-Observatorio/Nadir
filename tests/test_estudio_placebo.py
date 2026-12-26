import json

import h3.api.numpy_int as h3n
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nadir.__main__ import main
from nadir.errors import SourceError
from nadir.estudio import placebo

BOSQUE, NO_BOSQUE = 3, 12


def _celdas(n):
    """Resolution-7 cells far apart, so each falls in its own resolution-4 block."""
    lat = np.linspace(-38.0, -30.0, n)
    lon = np.where(np.arange(n) % 2 == 0, -72.5, -70.5)
    return [int(h3n.latlng_to_cell(a, b, 7)) for a, b in zip(lat, lon, strict=True)]


def _tabla(filas, nombre):
    columnas = {k: [f[k] for f in filas] for k in filas[0]}
    t = pa.table({
        "anio": np.array(columnas["anio"], dtype=np.int16),
        "area_m2": np.array(columnas["area_m2"], dtype=float),
        "banda": np.zeros(len(filas), dtype=np.uint8),
        "c0": np.array(columnas["c0"], dtype=np.uint8),
        "c1": np.array(columnas["c1"], dtype=np.uint8),
        "c2": np.array(columnas["c2"], dtype=np.uint8),
        "celda": np.array(columnas["celda"], dtype=np.int64),
        "grupo": np.array(columnas["grupo"], dtype=np.uint8),
        "n_px": np.full(len(filas), 200, dtype=np.int64),
        "tramo": np.zeros(len(filas), dtype=np.uint8),
    })
    return t.replace_schema_metadata({"tabla": nombre})


def _fila(celda, anio, grupo, c0, c1, c2, area):
    return {"celda": celda, "anio": anio, "grupo": grupo, "c0": c0, "c1": c1, "c2": c2,
            "area_m2": area}


def _escribir(carpeta, n=40, efecto_p=(40.0, 10.0), efecto_h=(80.0, 10.0)):
    """Placebo: burned 40 % lose forest, control 10 %; 7 m2 burned and 5 m2 control masked.

    H1 2017-2021: burned 80 %, control 10 %. A 2015 row (outside the years) has no change.
    """
    carpeta.mkdir()
    p, k = [], []
    for celda in _celdas(n):
        for grupo, cambia in ((1, efecto_p[0]), (0, efecto_p[1])):
            p.append(_fila(celda, 2017, grupo, BOSQUE, NO_BOSQUE, NO_BOSQUE, cambia))
            p.append(_fila(celda, 2017, grupo, BOSQUE, BOSQUE, BOSQUE, 100.0 - cambia))
        p.append(_fila(celda, 2017, 1, BOSQUE, 24, NO_BOSQUE, 7.0))
        p.append(_fila(celda, 2017, 0, BOSQUE, BOSQUE, 33, 5.0))
        p.append(_fila(celda, 2017, 2, BOSQUE, NO_BOSQUE, NO_BOSQUE, 50.0))
        for grupo, cambia in ((1, efecto_h[0]), (0, efecto_h[1])):
            k.append(_fila(celda, 2018, grupo, BOSQUE, NO_BOSQUE, NO_BOSQUE, cambia))
            k.append(_fila(celda, 2018, grupo, BOSQUE, BOSQUE, BOSQUE, 100.0 - cambia))
        k.append(_fila(celda, 2015, 1, BOSQUE, BOSQUE, BOSQUE, 900.0))
        k.append(_fila(celda, 2015, 0, BOSQUE, BOSQUE, BOSQUE, 900.0))
    pq.write_table(_tabla(p, "p5"), carpeta / "p5.parquet")
    pq.write_table(_tabla(k, "k3"), carpeta / "k3.parquet")


@pytest.mark.parametrize(
    ("efecto", "ic", "esperada"),
    [
        (-2.0, (-3.0, -1.0), placebo.NEGATIVO),
        (6.0, (5.0, 7.0), placebo.MATERIAL),
        (5.0, (4.0, 6.0), placebo.MATERIAL),  # P equal to U is material
        (6.0, (-1.0, 9.0), placebo.SIN_AMENAZA),  # the interval holds zero
        (2.0, (1.0, 3.0), placebo.SIN_AMENAZA),  # above zero, upper bound below U
        (4.0, (1.0, 6.0), placebo.PARCIAL),
        (0.0, (-1.0, 0.0), placebo.SIN_AMENAZA),
    ],
)
def test_reading_rule_in_its_order(efecto, ic, esperada):
    assert placebo.lectura(efecto, ic, 20.0) == esperada  # U = 5


def test_placebo_masks_both_groups_and_compares_with_h1_in_its_years(tmp_path):
    _escribir(tmp_path / "t")
    r = placebo.analizar(tmp_path / "t", tmp_path / "t", replicas=20)
    assert r["placebo"]["efecto_pp"] == pytest.approx(30.0)
    assert r["placebo"]["p_quemado"] == pytest.approx(40.0)
    assert r["H1_2017_2021"]["efecto_pp"] == pytest.approx(70.0)
    assert r["placebo"]["umbral_pp"] == pytest.approx(17.5)
    assert r["placebo"]["lectura"] == placebo.MATERIAL
    assert r["placebo"]["mascara_fuera_ha_sumado_por_anio"] == {
        "control": pytest.approx(round(40 * 5.0 / 1e4, 1)),
        "quemado": pytest.approx(round(40 * 7.0 / 1e4, 1)),
    }
    assert r["placebo"]["area_quemada_ha"] == pytest.approx(round(40 * 100.0 / 1e4, 1))
    assert r["bloques_r4_universo"] == 40
    assert r["semilla"] == 20240202


def test_stops_when_h1_lower_bound_is_not_above_zero(tmp_path):
    _escribir(tmp_path / "t", efecto_h=(10.0, 10.0))
    with pytest.raises(SourceError, match="lower bound of H1"):
        placebo.analizar(tmp_path / "t", tmp_path / "t", replicas=10)


def test_stops_with_fewer_than_30_blocks(tmp_path):
    _escribir(tmp_path / "t", n=10)
    with pytest.raises(SourceError, match="fewer than 30"):
        placebo.analizar(tmp_path / "t", tmp_path / "t", replicas=10)


def test_refuses_a_table_that_is_not_p5(tmp_path):
    _escribir(tmp_path / "t")
    with pytest.raises(SourceError, match="not the p5 table"):
        placebo.cargar_placebo(tmp_path / "t" / "k3.parquet")


def test_command_line_writes_the_results_once(tmp_path, capsys):
    _escribir(tmp_path / "t")
    salida = tmp_path / "placebo.json"
    argv = ["estudio", "placebo", "--tablas", str(tmp_path / "t"), "--placebo",
            str(tmp_path / "t"), "--salida", str(salida), "--replicas", "10"]
    assert main(argv) == 0
    datos = json.loads(salida.read_text(encoding="utf-8"))
    assert datos["placebo"]["lectura"] == placebo.MATERIAL
    assert "reading: amenaza material" in capsys.readouterr().out
    assert main(argv) == 1  # never overwritten
