"""Files for the blind photointerpretation: KML of the pixels, Excel sheet and Earth Engine view.

None of them carries the group or the map classes: each point has its ID, its coordinates, the two
years to interpret and their image windows. The windows are those of the amendment: for t - 1, from
January of t - 2 to December of t - 1 (always before a fire of year t); for t + 3, from January of
t + 2 to December of t + 4.
"""

import json
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

from nadir import exportacion
from nadir.errors import SourceError
from nadir.estudio.fotointerpretacion import CLASES, FUENTES

COLUMNAS = [
    "id",
    "lat",
    "lon",
    "anio_t_menos_1",
    "ventana_t_menos_1",
    "clase_t_menos_1",
    "fecha_imagen_t_menos_1",
    "fuente_t_menos_1",
    "anio_t_mas_3",
    "ventana_t_mas_3",
    "clase_t_mas_3",
    "fecha_imagen_t_mas_3",
    "fuente_t_mas_3",
    "nota",
]
INSTRUCCIONES = [
    (
        "Unidad",
        "El cuadrado de 30 m del KML. Se clasifica por la clase que ocupa la mayor parte; "
        "si hay empate, no determinable.",
    ),
    ("bosque", "Bosque nativo, incluido el renoval. No incluye plantaciones."),
    (
        "natural no boscosa",
        "Matorral, pradera, estepa, humedal y otra vegetación natural sin dosel de bosque.",
    ),
    (
        "agro/silvicultura",
        "Cultivos, praderas de uso agrícola y plantaciones forestales (pino, "
        "eucalipto), incluidas las recién cosechadas o replantadas.",
    ),
    ("otra", "Suelo desnudo, roca, construcción, camino, agua, nieve."),
    ("no determinable", "Sin imagen en la ventana, imagen que no permite decidir o empate."),
    (
        "Imagen",
        "Primero Google Earth Pro (imágenes históricas, la más cercana dentro de la "
        "ventana). Si no hay alta resolución en la ventana, Sentinel-2 o Landsat del año "
        "exacto en la vista de Earth Engine. Anotar la fecha (aaaa-mm-dd o aaaa-mm) y la fuente.",
    ),
    ("Orden", "Interpretar t - 1 y t + 3 de cada punto. El orden de las filas ya es aleatorio."),
]


def _ventanas(clave: pd.DataFrame) -> pd.DataFrame:
    t = clave.anio.astype(int)
    return pd.DataFrame(
        {
            "id": clave.id,
            "lat": clave.lat.round(6),
            "lon": clave.lon.round(6),
            "anio_t_menos_1": t - 1,
            "ventana_t_menos_1": [f"{a - 2}-01 a {a - 1}-12" for a in t],
            "anio_t_mas_3": t + 3,
            "ventana_t_mas_3": [f"{a + 2}-01 a {a + 4}-12" for a in t],
        }
    )


def kml(clave: pd.DataFrame, grilla: exportacion.Grilla, ruta: Path) -> None:
    """One 30 m square per point, named by its ID."""
    if ruta.exists():
        raise SourceError(f"refusing to overwrite {ruta}")
    v = _ventanas(clave)
    m = grilla.paso / 2
    marcas = []
    for (_, p), (_, w) in zip(clave.iterrows(), v.iterrows(), strict=True):
        o, e, s, n = p.lon - m, p.lon + m, p.lat - m, p.lat + m
        anillo = " ".join(f"{x:.7f},{y:.7f},0" for x, y in [(o, n), (e, n), (e, s), (o, s), (o, n)])
        descripcion = (
            f"t-1: {w.anio_t_menos_1} (ventana {w.ventana_t_menos_1}); "
            f"t+3: {w.anio_t_mas_3} (ventana {w.ventana_t_mas_3})"
        )
        marcas.append(
            f"<Placemark><name>{escape(str(p.id))}</name>"
            f"<description>{escape(descripcion)}</description><styleUrl>#px</styleUrl>"
            f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{anillo}</coordinates>"
            f"</LinearRing></outerBoundaryIs></Polygon></Placemark>"
        )
    texto = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Puntos ciegos</name>'
        '<Style id="px"><LineStyle><color>ff00ffff</color><width>2</width></LineStyle>'
        "<PolyStyle><fill>0</fill></PolyStyle></Style>\n"
        + "\n".join(marcas)
        + "\n</Document></kml>\n"
    )
    ruta.write_bytes(texto.encode("utf-8"))


def excel(clave: pd.DataFrame, ruta: Path) -> None:
    """Sheet with one row per ID, drop-down lists for classes and sources, and instructions."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    if ruta.exists():
        raise SourceError(f"refusing to overwrite {ruta}")
    v = _ventanas(clave)
    libro = Workbook()
    for vacia in list(libro.worksheets):
        libro.remove(vacia)
    hoja = libro.create_sheet("puntos")
    hoja.append(COLUMNAS)
    for _, w in v.iterrows():
        hoja.append([w.get(c, None) for c in COLUMNAS])
    n = len(v) + 1
    listas = libro.create_sheet("listas")
    for i, c in enumerate(CLASES, start=1):
        listas.cell(row=i, column=1, value=c)
    for i, f in enumerate(FUENTES, start=1):
        listas.cell(row=i, column=2, value=f)
    listas.sheet_state = "hidden"
    for col, rango in (
        ("F", f"listas!$A$1:$A${len(CLASES)}"),
        ("K", f"listas!$A$1:$A${len(CLASES)}"),
        ("H", f"listas!$B$1:$B${len(FUENTES)}"),
        ("M", f"listas!$B$1:$B${len(FUENTES)}"),
    ):
        dv = DataValidation(type="list", formula1=f"={rango}", allow_blank=True)
        dv.error = "Elige un valor de la lista"
        dv.showErrorMessage = True
        hoja.add_data_validation(dv)
        dv.add(f"{col}2:{col}{n}")
    destacado = PatternFill("solid", fgColor="FFF4D6")
    for col in ("F", "G", "H", "K", "L", "M", "N"):
        for fila in range(2, n + 1):
            hoja[f"{col}{fila}"].fill = destacado
    for celda in hoja[1]:
        celda.font = Font(bold=True)
    anchos = {
        "A": 8,
        "B": 11,
        "C": 11,
        "D": 9,
        "E": 18,
        "F": 20,
        "G": 14,
        "H": 18,
        "I": 9,
        "J": 18,
        "K": 20,
        "L": 14,
        "M": 18,
        "N": 30,
    }
    for col, ancho in anchos.items():
        hoja.column_dimensions[col].width = ancho
    hoja.freeze_panes = "B2"
    ins = libro.create_sheet("instrucciones", 0)
    ins.append(["Tema", "Regla"])
    for regla in INSTRUCCIONES:
        ins.append(list(regla))
    ins.column_dimensions["A"].width = 20
    ins.column_dimensions["B"].width = 110
    for fila in ins.iter_rows(min_row=2):
        fila[1].alignment = Alignment(wrap_text=True, vertical="top")
    ins["A1"].font = Font(bold=True)
    ins["B1"].font = Font(bold=True)
    libro.active = 1
    libro.save(ruta)


def vista_gee(clave: pd.DataFrame, grilla: exportacion.Grilla, ruta: Path) -> None:
    """Earth Engine script: choose an ID and a year, see Sentinel-2 or Landsat of that year."""
    if ruta.exists():
        raise SourceError(f"refusing to overwrite {ruta}")
    v = _ventanas(clave)
    puntos = [
        [str(w.id), float(w.lon), float(w.lat), int(w.anio_t_menos_1), int(w.anio_t_mas_3)]
        for _, w in v.iterrows()
    ]
    texto = f"""// Vista de respaldo de la fotointerpretación ciega: Sentinel-2 o Landsat del año.
// Pegar en https://code.earthengine.google.com y ejecutar. Elegir ID y año en el panel.
var PUNTOS = {json.dumps(puntos)};
var MEDIO = {grilla.paso / 2!r};

function landsat(anio) {{
  var col = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
    .filterDate(anio + '-01-01', (anio + 1) + '-01-01');
  return col.map(function(i) {{
    var qa = i.select('QA_PIXEL');
    var limpio = qa.bitwiseAnd(1 << 3).eq(0).and(qa.bitwiseAnd(1 << 4).eq(0));
    return i.select(['SR_B4', 'SR_B3', 'SR_B2']).multiply(0.0000275).add(-0.2).updateMask(limpio);
  }}).median();
}}

function sentinel(anio) {{
  var col = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterDate(anio + '-01-01', (anio + 1) + '-01-01')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 40));
  return col.map(function(i) {{
    var scl = i.select('SCL');
    var limpio = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10));
    return i.select(['B4', 'B3', 'B2']).divide(10000).updateMask(limpio);
  }}).median();
}}

var ids = PUNTOS.map(function(p) {{ return p[0]; }});
var selId = ui.Select({{items: ids, placeholder: 'ID'}});
var selAnio = ui.Select({{items: ['t-1', 't+3'], value: 't-1'}});
var selFuente = ui.Select({{items: ['Sentinel-2', 'Landsat'], value: 'Sentinel-2'}});
var etiqueta = ui.Label('');

function mostrar() {{
  var id = selId.getValue();
  if (!id) {{ return; }}
  var p = PUNTOS[ids.indexOf(id)];
  var anio = selAnio.getValue() === 't-1' ? p[3] : p[4];
  var fuente = selFuente.getValue();
  if (fuente === 'Sentinel-2' && anio < 2016) {{
    etiqueta.setValue(anio + ': Sentinel-2 es incompleto antes de 2016; se muestra Landsat');
    fuente = 'Landsat';
  }} else {{
    etiqueta.setValue(id + ' | ' + selAnio.getValue() + ' = ' + anio + ' | ' + fuente);
  }}
  var img = fuente === 'Sentinel-2' ? sentinel(anio) : landsat(anio);
  var cuadro = ee.Geometry.Rectangle([p[1] - MEDIO, p[2] - MEDIO, p[1] + MEDIO, p[2] + MEDIO]);
  Map.layers().reset();
  Map.addLayer(img, {{min: 0, max: 0.25}}, fuente + ' ' + anio);
  Map.addLayer(ee.Image().paint(ee.FeatureCollection([ee.Feature(cuadro)]), 0, 2),
               {{palette: ['ffff00']}}, 'píxel');
  Map.setCenter(p[1], p[2], 16);
}}

selId.onChange(mostrar);
selAnio.onChange(mostrar);
selFuente.onChange(mostrar);
Map.setOptions('SATELLITE');
ui.root.insert(0, ui.Panel([ui.Label('Fotointerpretación ciega'), selId, selAnio, selFuente,
                            etiqueta], ui.Panel.Layout.flow('vertical'), {{width: '220px'}}));
"""
    ruta.write_bytes(texto.encode("utf-8"))


# ---------------------------------------------------------------- simplified sheet (E-12)

FUENTES_SIMPLES = ("Google Earth", "Sentinel-2 (vista GEE)", "Landsat (vista GEE)")
AVISO = (
    "Rellena solo las 4 columnas AMARILLAS (F a I), una fila por punto y en orden. "
    "Para cada fila: pincha 'Abrir' en la columna C, busca la imagen del año de la columna D "
    "y anota qué cubre la mayor parte del cuadrado amarillo. Dudas: pestaña AYUDA."
)
AYUDA = [
    ("PASO", "QUÉ HACER"),
    (
        "1",
        "Pincha 'Abrir' (columna C). Google Earth vuela al punto. El cuadrado amarillo del "
        "KML importado es el píxel de 30 m.",
    ),
    (
        "2",
        "Activa las imágenes históricas (ícono del reloj) y busca la imagen más cercana al año "
        "de la columna D, dentro de las 'Fechas válidas' (columna E).",
    ),
    ("3", "Mira SOLO el cuadrado amarillo y elige en la columna F lo que ocupa más de la mitad."),
    (
        "4",
        "Columna G: escribe la fecha que muestra la imagen (por ejemplo 2020-03-15, o 2020 si "
        "solo sabes el año).",
    ),
    (
        "5",
        "Columna H: elige de dónde salió la imagen. Si Google Earth no tiene imagen nítida en "
        "esas fechas, usa la vista de Earth Engine (vista_respaldo_gee.js) y elige Sentinel-2 o "
        "Landsat.",
    ),
    (
        "6",
        "Si no hay imagen en esas fechas o no puedes decidir, elige 'no determinable'. "
        "La columna I es opcional, para notas cortas.",
    ),
    ("", ""),
    ("CLASE", "CÓMO RECONOCERLA"),
    ("bosque", "Bosque NATIVO o renoval nativo: copas irregulares, textura rugosa, sin filas."),
    (
        "natural no boscosa",
        "Matorral, pradera natural, estepa, humedal: vegetación natural sin "
        "dosel de bosque cerrado.",
    ),
    (
        "agro/silvicultura",
        "Plantación de pino o eucalipto (filas, textura pareja, bordes rectos), "
        "también cosechada o recién replantada; cultivos y potreros.",
    ),
    ("otra", "Suelo desnudo, roca, construcción, camino, agua."),
    ("no determinable", "Sin imagen en las fechas válidas, imagen borrosa o nubes, o empate."),
    ("", ""),
    (
        "OJO",
        "Se clasifica la COBERTURA, no la quema: un renoval nativo después del fuego es "
        "'bosque'; un matorral que rebrota es 'natural no boscosa'.",
    ),
    (
        "AL TERMINAR",
        "Archivo > Descargar > Microsoft Excel (.xlsx), con el nombre planilla_respondida.xlsx.",
    ),
]


def _url_earth(lat: float, lon: float) -> str:
    return f"https://earth.google.com/web/@{lat:.6f},{lon:.6f},300a,450d,35y,0h,0t,0r"


def _ventana_t3(anio: int) -> str:
    return f"{anio + 2}-01 a {anio + 4}-12"


def excel_simple(sub: pd.DataFrame, ruta: Path) -> None:
    """One row per point (column n gives the order): only t + 3, four yellow columns to fill."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    from nadir.estudio.fotointerpretacion import CLASES

    if ruta.exists():
        raise SourceError(f"refusing to overwrite {ruta}")
    n = len(sub)
    libro = Workbook()
    for vacia in list(libro.worksheets):
        libro.remove(vacia)
    hoja = libro.create_sheet("puntos")
    hoja.merge_cells("A1:I1")
    hoja["A1"] = AVISO
    hoja["A1"].font = Font(bold=True, size=12, color="FFFFFF")
    hoja["A1"].fill = PatternFill("solid", fgColor="1F4E78")
    hoja["A1"].alignment = Alignment(wrap_text=True, vertical="center")
    hoja.row_dimensions[1].height = 66
    hoja["J1"] = f'="Avance: "&COUNTA(F3:F{n + 2})&" de {n}"'
    hoja["J1"].font = Font(bold=True, size=12)
    cabecera = [
        "N°",
        "ID",
        "Ir al punto",
        "Año a mirar",
        "Fechas válidas",
        "¿Qué hay en el cuadrado?",
        "Fecha de la imagen",
        "Fuente de la imagen",
        "Nota (opcional)",
    ]
    hoja.append(cabecera)
    gris = PatternFill("solid", fgColor="E7E6E6")
    amarillo = PatternFill("solid", fgColor="FFE699")
    fino = Side(style="thin", color="BFBFBF")
    for i, celda in enumerate(hoja[2]):
        celda.font = Font(bold=True)
        celda.fill = amarillo if i >= 5 else gris
        celda.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    hoja.row_dimensions[2].height = 32
    for _, p in sub.iterrows():
        anio = int(p.anio) + 3
        hoja.append(
            [int(p.n), str(p.id), "Abrir", anio, _ventana_t3(int(p.anio)), None, None, None, None]
        )
        fila = hoja.max_row
        enlace = hoja.cell(row=fila, column=3)
        enlace.hyperlink = _url_earth(float(p.lat), float(p.lon))
        enlace.font = Font(color="0563C1", underline="single")
        for k in range(1, 10):
            c = hoja.cell(row=fila, column=k)
            c.border = Border(bottom=fino)
            c.fill = amarillo if k >= 6 else PatternFill(fill_type=None)
            c.alignment = Alignment(horizontal="center" if k <= 5 else "left")
        hoja.cell(row=fila, column=7).number_format = "@"
    listas = libro.create_sheet("listas")
    for i, c in enumerate(CLASES, start=1):
        listas.cell(row=i, column=1, value=c)
    for i, f in enumerate(FUENTES_SIMPLES, start=1):
        listas.cell(row=i, column=2, value=f)
    listas.sheet_state = "hidden"
    for col, rango in (("F", f"listas!$A$1:$A${len(CLASES)}"), ("H", "listas!$B$1:$B$3")):
        dv = DataValidation(type="list", formula1=f"={rango}", allow_blank=True)
        dv.error = "Elige un valor de la lista"
        dv.showErrorMessage = True
        hoja.add_data_validation(dv)
        dv.add(f"{col}3:{col}{n + 2}")
    for col, ancho in zip("ABCDEFGHIJ", (6, 8, 11, 10, 18, 26, 18, 24, 30, 20), strict=True):
        hoja.column_dimensions[col].width = ancho
    hoja.freeze_panes = "C3"
    ayuda = libro.create_sheet("AYUDA")
    for fila_ayuda in AYUDA:
        ayuda.append(list(fila_ayuda))
    ayuda.column_dimensions["A"].width = 20
    ayuda.column_dimensions["B"].width = 110
    for fila_celdas in ayuda.iter_rows():
        fila_celdas[1].alignment = Alignment(wrap_text=True, vertical="top")
        if fila_celdas[0].value in ("PASO", "CLASE", "OJO", "AL TERMINAR"):
            fila_celdas[0].font = Font(bold=True)
            fila_celdas[1].font = Font(bold=True)
    libro.active = 0
    libro.save(ruta)


def kml_simple(sub: pd.DataFrame, grilla: exportacion.Grilla, ruta: Path) -> None:
    """One 30 m square per point, named 'N° ID' so the list follows the sheet's order."""
    if ruta.exists():
        raise SourceError(f"refusing to overwrite {ruta}")
    m = grilla.paso / 2
    marcas = []
    for _, p in sub.sort_values("n").iterrows():
        o, e, s, n = p.lon - m, p.lon + m, p.lat - m, p.lat + m
        anillo = " ".join(f"{x:.7f},{y:.7f},0" for x, y in [(o, n), (e, n), (e, s), (o, s), (o, n)])
        nombre = f"{int(p.n):03d} {p.id}"
        descripcion = f"Mirar {int(p.anio) + 3} (fechas válidas {_ventana_t3(int(p.anio))})"
        marcas.append(
            f"<Placemark><name>{escape(nombre)}</name>"
            f"<description>{escape(descripcion)}</description><styleUrl>#px</styleUrl>"
            f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{anillo}</coordinates>"
            f"</LinearRing></outerBoundaryIs></Polygon></Placemark>"
        )
    texto = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Puntos t+3</name>'
        '<Style id="px"><LineStyle><color>ff00ffff</color><width>2</width></LineStyle>'
        "<PolyStyle><fill>0</fill></PolyStyle></Style>\n"
        + "\n".join(marcas)
        + "\n</Document></kml>\n"
    )
    ruta.write_bytes(texto.encode("utf-8"))
