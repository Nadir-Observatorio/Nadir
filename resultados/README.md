# Resultados por celda y por región

Efecto del incendio sobre el bosque en Chile central y centro-sur, de Valparaíso a La Araucanía,
para los fuegos de 2013 a 2021. Son los datos de la figura 3 y de la tabla por región del estudio
"Trayectorias de la cobertura del suelo después del fuego en Chile central y centro-sur". El método
está en [docs/estudio.md](../docs/estudio.md).

El archivo [`celdas_r6.geojson`](celdas_r6.geojson) tiene 1.635 celdas H3 de resolución 6 (unos 36 km²
cada una), en EPSG:4326. Se abre directamente en QGIS, y desde ahí se puede exportar como tabla.

## Columnas

| Columna | Qué es |
|---|---|
| `h3` | Identificador de la celda H3 |
| `quemado_ha` | Área quemada una sola vez, de cualquier cobertura previa, en hectáreas |
| `bosque_quemado_ha` | Parte que era formación boscosa el año anterior al fuego |
| `bosque_comparable_ha` | Bosque quemado que tiene un control comparable que nunca se quemó |
| `efecto_pp` | Pérdida de bosque atribuida al fuego a los tres años, en puntos porcentuales sobre el control |
| `p_quemado_pct`, `p_control_pct` | Porcentaje que dejó de ser bosque, en lo quemado y en el control |
| `aporte_pp` | Parte del efecto total que aporta la celda. Todas suman 27,16 puntos |

## Cómo leerlos

- Un `efecto_pp` alto señala lugares donde el bosque quemado no volvió en tres años y su entorno sin
  quemar sí se mantuvo. Sirve para priorizar dónde mirar, no reemplaza una visita a terreno.
- `efecto_pp` viene vacío en las celdas con menos de 100 ha de bosque comparable, porque con tan
  poca superficie el porcentaje no es estable. En 317 celdas hay valor.
- Los valores por celda y por región no tienen intervalo de confianza. El intervalo se calculó solo
  para el efecto total (22,12 a 32,76 puntos).
- Parte del efecto, unos 4,5 puntos en el total, podría ser una tendencia anterior al fuego.
- "Sin región" reúne las celdas cuyo centro cae fuera de los límites regionales.

## Por región

| Región | Quemado (ha) | Bosque quemado (ha) | Efecto (puntos) | Aporte al total (puntos) |
|---|---:|---:|---:|---:|
| Maule | 317.082 | 41.995 | 24,97 | 8,34 |
| O'Higgins | 107.611 | 19.947 | 34,26 | 5,90 |
| Metropolitana | 59.104 | 10.624 | 40,91 | 3,77 |
| Biobío | 98.615 | 18.937 | 18,43 | 3,03 |
| Valparaíso | 48.476 | 9.105 | 38,00 | 3,00 |
| La Araucanía | 60.932 | 11.895 | 18,46 | 1,91 |
| Ñuble | 46.132 | 6.164 | 22,14 | 1,18 |
| Sin región | 733 | 140 | 17,35 | 0,02 |

## Fuentes y licencia

Elaboración propia con MapBiomas Fuego Chile, colección 1, y MapBiomas Cobertura y Uso del Suelo de
Chile, colección 2. Estos resultados se publican bajo
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es), con las citas que pide MapBiomas:

- MapBiomas Project. MapBiomas Fire Chile Collection 1, accessed on November 4, 2026 through the
  link: https://chile.mapbiomas.org
- MapBiomas Chile Project. Collection 2.0 of the Annual Series of Land Cover and Land Use Maps of
  Chile, consulted on November 4 and 5, 2026 via the link: https://chile.mapbiomas.org

MapBiomas indica además en sus preguntas frecuentes que sus datos son para uso no comercial o de
interés público. Quien quiera un uso comercial debe consultarlo con MapBiomas.

Autor: Camilo López Barra.
