import io
import json
import zipfile

import numpy as np
import pytest

from nadir import exportacion
from nadir.errors import SourceError
from nadir.estudio import validacion
from nadir.estudio import validacion_emsr647 as v647


def _escena(seed=3, alto=500, ancho=600):
    rng = np.random.default_rng(seed)
    pred = np.zeros((alto, ancho), dtype=bool)
    pred[50:300, 50:500] = True
    ref = pred.copy()
    ref[50:90, 50:500] = False  # commission of Fire
    ref[300:340, 50:500] = True  # omission of Fire
    dominio = np.ones((alto, ancho), dtype=bool)
    dominio[:, :5] = False
    filtro = rng.random((alto, ancho)) < 0.05
    return pred, ref, dominio, filtro


def test_estimates_and_sample_match_the_2024_check():
    """Same sample and estimates as validacion._exactitud with a 10-pixel Chebyshev distance."""
    pred, ref, dominio, filtro = _escena()
    ha_px = 0.04
    esperado = validacion._exactitud(pred, ref, dominio, ha_px)
    ha_fila = np.full(pred.shape[0], ha_px)
    obtenido = v647.evaluar(pred, ref, dominio, filtro, ha_fila, (10, 10))["principal"]
    for k in ("exactitud_global_pct", "exactitud_global_ic95", "comision_pct", "comision_ic95",
              "omision_pct", "omision_ic95", "area_quemada_ajustada_ha",
              "area_quemada_ajustada_ic95_ha", "matriz_muestra"):
        assert obtenido[k] == esperado[k], k


def test_secondary_reading_drops_filtered_pixels_and_points():
    pred, ref, dominio, filtro = _escena()
    r = v647.evaluar(pred, ref, dominio, filtro, np.full(pred.shape[0], 0.09), (3, 3), n=50)
    s = r["sin_codigos_del_filtro"]
    fuera = s["puntos_fuera_por_filtro"]
    assert s["puntos"] == {"q": 50 - fuera["q"], "n": 50 - fuera["n"]}
    assert s["dominio_ha"] + s["dominio_fuera_por_filtro_ha"] == pytest.approx(
        r["principal"]["dominio_ha"], abs=0.2
    )


def test_stops_when_a_stratum_cannot_reach_its_points():
    pred, ref, dominio, filtro = _escena()
    with pytest.raises(SourceError, match="burned stratum"):
        v647.evaluar(pred, ref, dominio, filtro, np.ones(pred.shape[0]), (60, 60), n=300)


def test_distance_in_pixels_follows_latitude():
    g = exportacion.Grilla(oeste=-73.0, norte=-36.0, paso=0.00026949458523585647, ancho=10, alto=10)
    filas, columnas = v647.distancia_px(g, v647.Ventana(0, 0, 10, 10), 200.0)
    assert filas == 7  # about 30 m per row
    assert columnas == 9  # about 24 m per column at 36 S


def _producto(tmp_path, nombre, no_analizado=True):
    prod = "_".join(nombre.split("_")[:4])

    def fc(geoms, props):
        return json.dumps({
            "type": "FeatureCollection",
            "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
            "features": [{"type": "Feature", "properties": p, "geometry": g}
                         for g, p in zip(geoms, props, strict=True)],
        })

    def caja(o, s, e, n):
        return {"type": "Polygon", "coordinates": [[[o, s], [e, s], [e, n], [o, n], [o, s]]]}

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"{prod}_areaOfInterestA_r1_v1.json", fc([caja(0, 0, 1, 1)], [{}]))
        z.writestr(f"{prod}_observedEventA_r1_v1.json",
                   fc([caja(0, 0, 0.5, 0.5)], [{"notation": "Burnt area"}]))
        huellas = [caja(0, 0, 1, 1)]
        props = [{"obj_type": "Image Footprint", "or_src_id": 3}]
        if no_analizado:
            huellas.append(caja(0.9, 0.9, 1, 1))
            props.append({"obj_type": "Not Analysed", "or_src_id": 8})
        z.writestr(f"{prod}_imageFootprintA_r1_v1.json", fc(huellas, props))
    ruta = tmp_path / nombre
    ruta.write_bytes(buf.getvalue())
    return ruta


def test_product_reader_checks_hash_and_keeps_not_analysed(tmp_path):
    import hashlib

    ruta = _producto(tmp_path, "EMSR647_AOI09_DEL_MONIT01_r1_RTP01_v1_vector.zip")
    h = hashlib.sha256(ruta.read_bytes()).hexdigest()
    d = v647.leer_producto(ruta, h)
    assert len(d.aoi) == 1 and len(d.quemado) == 1 and len(d.no_analizado) == 1
    assert d.quemado[0].area == pytest.approx(0.25)
    with pytest.raises(SourceError, match="sha256"):
        v647.leer_producto(ruta, "0" * 64)


def test_rasterize_by_pixel_centre():
    from shapely.geometry import box

    g = exportacion.Grilla(oeste=0.0, norte=1.0, paso=0.1, ancho=10, alto=10)
    m = v647.rasterizar([box(0.0, 0.5, 0.26, 1.0)], g, v647.Ventana(0, 0, 10, 10))
    assert m.sum() == 5 * 3  # centres 0.05, 0.15 and 0.25 fall inside
    m2 = v647.rasterizar([box(0.0, 0.5, 0.24, 1.0)], g, v647.Ventana(0, 0, 10, 10))
    assert m2.sum() == 5 * 2  # the centre 0.25 falls outside
