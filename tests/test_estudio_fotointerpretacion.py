import h3.api.numpy_int as h3n
import numpy as np
import pandas as pd
import pytest

from nadir.errors import SourceError
from nadir.estudio import fotointerpretacion as foto


def _dominio():
    """Two burned strata: one with 15,000 control pixels in its ring, one with 50."""
    centro = int(h3n.latlng_to_cell(-36.0, -72.0, 6))
    vecino = next(int(v) for v in h3n.grid_disk(centro, 1) if int(v) != centro)
    lejos = int(h3n.latlng_to_cell(-38.0, -71.0, 6))

    def hijo(r6):
        return int(h3n.cell_to_center_child(r6, 7))

    filas = [
        # burned, eligible stratum (centro, tramo 1, 2017)
        dict(celda=hijo(centro), anio=2017, grupo=1, tramo=1, area_m2=900.0 * 1000, n_px=1000),
        # its control pool: in the ring (vecino) and in the cell itself
        dict(celda=hijo(vecino), anio=2017, grupo=0, tramo=1, area_m2=900.0 * 10_000, n_px=10_000),
        dict(celda=hijo(centro), anio=2017, grupo=0, tramo=1, area_m2=900.0 * 5000, n_px=5000),
        # same cell, other slope band: not in the pool
        dict(celda=hijo(centro), anio=2017, grupo=0, tramo=2, area_m2=900.0 * 500, n_px=500),
        # burned, stratum with only 50 control pixels: not eligible
        dict(celda=hijo(lejos), anio=2017, grupo=1, tramo=1, area_m2=900.0 * 1000, n_px=1000),
        dict(celda=hijo(lejos), anio=2017, grupo=0, tramo=1, area_m2=900.0 * 50, n_px=50),
    ]
    d = pd.DataFrame(filas)
    d["r6"] = [h3n.cell_to_parent(int(c), 6) for c in d.celda]
    return d, hijo(centro)


def test_sample_keeps_eligible_strata_and_draws_controls_from_the_ring():
    d, _ = _dominio()
    pares = foto.sortear(d, n_pares=300)
    assert set(pares.fila_q) == {0}  # the non-eligible stratum is never drawn
    controles = pares.fila_c.value_counts()
    assert set(controles.index) <= {1, 2}
    # weighted by area: about 2/3 from the ring cell, 1/3 from the cell itself
    assert controles[1] / 300 == pytest.approx(2 / 3, abs=0.08)
    assert foto.sortear(d, n_pares=300).equals(pares)  # same seed, same sample


def test_sample_stops_without_eligible_strata():
    d, _ = _dominio()
    with pytest.raises(SourceError, match="eligible"):
        foto.sortear(d, n_pares=5, min_control=100_000)


@pytest.mark.parametrize(
    ("ic", "esperada"),
    [
        ((-5.0, 21.0), foto.ROBUSTA),
        ((-30.0, -10.0), foto.ROBUSTA),
        ((22.1, 40.0), foto.NO_ROBUSTA),
        ((10.0, 22.1), foto.NO_CONCLUYENTE),
    ],
)
def test_reading_rule(ic, esperada):
    assert foto.lectura(ic) == esperada


def _clave_y_respuestas(n=50, nd_q=0):
    """Map converts every burned point and no control; reference: half the burned convert."""
    filas, resp = [], []
    for par in range(n):
        for grupo in (1, 0):
            i = f"{grupo}{par:03d}"
            filas.append(dict(id=i, par=par, grupo=grupo, y_mapa=int(grupo == 1)))
            if grupo == 1:
                t3 = "no determinable" if par < nd_q else ("otra" if par % 2 else "bosque")
            else:
                t3 = "bosque"
            resp.append(dict(id=i, clase_t_menos_1="bosque", clase_t_mas_3=t3))
    return pd.DataFrame(filas), pd.DataFrame(resp)


def test_scoring_gives_errors_bias_and_differential_error():
    clave, resp = _clave_y_respuestas()
    r = foto.puntuar(clave, resp, replicas=200)
    assert r["error_q"]["pp"] == pytest.approx(50.0)
    assert r["error_c"]["pp"] == pytest.approx(0.0)
    assert r["sesgo_q"]["pp"] == pytest.approx(50.0)
    assert r["d_e"]["pp"] == pytest.approx(50.0)
    assert r["efecto_ref"]["pp"] == pytest.approx(50.0)
    assert r["acuerdo_t1_q"]["pp"] == pytest.approx(100.0)
    assert r["lectura"] == foto.NO_ROBUSTA
    assert r["d_e"]["ic95_pp"][0] <= 50.0 <= r["d_e"]["ic95_pp"][1]


def test_scoring_stops_with_too_many_undeterminable():
    clave, resp = _clave_y_respuestas(nd_q=11)  # 22 % of the burned points
    r = foto.puntuar(clave, resp, replicas=10)
    assert "detenido" in r and "lectura" not in r
    assert r["no_determinable_t_mas_3"] == {"quemado": 11, "control": 0}


def test_scoring_refuses_classes_outside_the_legend_and_missing_points():
    clave, resp = _clave_y_respuestas()
    malo = resp.copy()
    malo.loc[0, "clase_t_mas_3"] = "pino"
    with pytest.raises(SourceError, match="outside the legend"):
        foto.puntuar(clave, malo, replicas=10)
    with pytest.raises(SourceError, match="without an answer"):
        foto.puntuar(clave, resp.iloc[1:], replicas=10)


def test_measures_ignore_undeterminable_references():
    m = foto.medidas(
        np.array([1.0, 1.0]), np.array([np.nan, 1.0]),
        np.array([0.0, 0.0]), np.array([0.0, 0.0]),
        np.array([1.0, 1.0]), np.array([1.0, 1.0]),
    )
    assert m.error_q == pytest.approx(0.0)
    assert m.d_e == pytest.approx(0.0)


def _clave_completa(n=10):
    filas = []
    for par in range(n):
        for grupo in (1, 0):
            filas.append(dict(id=f"{grupo}{par:03d}", par=par, grupo=grupo, anio=2017,
                              lat=-36.0 - par / 100, lon=-72.0, y_mapa=int(grupo == 1)))
    return pd.DataFrame(filas)


def test_subset_keeps_whole_first_pairs_in_a_new_order():
    sub = foto.reducir(_clave_completa(), 4)
    assert sorted(sub.par.unique()) == [0, 1, 2, 3] and len(sub) == 8
    assert list(sub.n) == list(range(1, 9))
    assert foto.reducir(_clave_completa(), 4).equals(sub)
    with pytest.raises(SourceError, match="complete pairs"):
        foto.reducir(_clave_completa(3), 4)


def test_simple_sheet_round_trip_scores_without_t_minus_1(tmp_path):
    from openpyxl import load_workbook

    from nadir import exportacion
    from nadir.estudio import planilla

    sub = foto.reducir(_clave_completa(40), 40)
    ruta = tmp_path / "simple.xlsx"
    planilla.excel_simple(sub, ruta)
    libro = load_workbook(ruta)
    hoja = libro["puntos"]
    assert hoja["B2"].value == "ID" and hoja["F2"].value == "¿Qué hay en el cuadrado?"
    assert hoja["C3"].hyperlink.target.startswith("https://earth.google.com/web/@")
    assert hoja["D3"].value == 2020
    for fila in range(3, hoja.max_row + 1):
        i = hoja.cell(row=fila, column=2).value
        grupo, par = int(i[0]), int(i[1:])
        hoja.cell(row=fila, column=6).value = (
            "agro/silvicultura" if grupo == 1 and par % 2 else "bosque"
        )
    libro.save(ruta)
    resp = foto.leer_respuestas(ruta)
    r = foto.puntuar(sub, resp, replicas=50)
    assert r["d_e"]["pp"] == pytest.approx(50.0)
    assert "acuerdo_t1_q" not in r and "no_determinable_t_menos_1" not in r
    g = exportacion.Grilla(oeste=-73.0, norte=-35.0, paso=0.00027, ancho=10, alto=10)
    planilla.kml_simple(sub, g, tmp_path / "s.kml")
    texto = (tmp_path / "s.kml").read_text(encoding="utf-8")
    assert texto.index("<name>001 ") < texto.index("<name>002 ")


def test_scoring_adds_the_e13_sensitivity_without_the_pairs_of_the_seen_points():
    clave, resp = _clave_y_respuestas()
    # pairs 1 and 3 (burned points that the reference calls converted) hold two seen points
    nuevos = {"1001": "TDJN", "0003": "CEWT"}
    clave["id"] = clave.id.replace(nuevos)
    resp["id"] = resp.id.replace(nuevos)
    r = foto.puntuar(clave, resp, replicas=100)
    s = r["sin_preclasificados_e13"]
    assert s["ids_excluidos"] == ["CEWT", "TDJN"]
    assert s["pares_excluidos"] == 2 and s["pares"] == 48
    assert "lectura" not in s
    assert s["sesgo_q"]["pp"] == pytest.approx(100 * (1 - 23 / 48), abs=1e-3)
    assert r["d_e"]["pp"] == pytest.approx(50.0)


def test_scoring_without_seen_points_has_no_e13_sensitivity():
    clave, resp = _clave_y_respuestas()
    assert "sin_preclasificados_e13" not in foto.puntuar(clave, resp, replicas=10)
