# Clasificación del desempeño comercial de películas

Proyecto integrador de Machine Learning, Ruta A. La clase 1 indica que la recaudación mundial registrada por TMDb es al menos el doble del presupuesto. La clase 0 indica que queda por debajo. Los registros con valores financieros desconocidos, incluidos los ceros de TMDb, quedan sin etiqueta. El umbral omite gastos de distribución, marketing e ingresos que recibe el estudio.

La base proviene de [D4ri4na/Proyecto-Integrador](https://github.com/D4ri4na/Proyecto-Integrador) en el commit `cf2b466`. El recolector y su caché se reutilizan. En `historico/` quedan el notebook, los experimentos y las entregas anteriores.

## Reproducir en Windows

Desde la raíz:

```powershell
python -m pip install -r requirements.txt
python build_movies_dataset.py --assemble-only --pilot
python build_movies_dataset.py --historical-cache
python entrenar.py
python entrenar.py --evaluate-test --exploratory
```

El notebook `Proyecto_Integrador_Peliculas.ipynb` abre estas evidencias desde la raíz del proyecto y permite inspeccionar las tablas, gráficos y casos de prueba.

- **Piloto sin red.** Selecciona 300 IDs distribuidos entre los diez estratos anuales. Informa cuántos detalles existen en caché y cuántos son elegibles. Los pendientes impiden estimar cobertura total o duración de red.
- **Censo exploratorio.** Usa todos los detalles ya cacheados cuyo primer estreno teatral mundial fue en 2015–2024. Permite entrenar y probar toda la aplicación con datos reales mientras se completa la muestra.
- **Modelo y evidencia.** El entrenamiento escribe el artefacto, métricas, diagnósticos y gráficos en `resultados/ruta_a_exploratoria/`. La prueba se ejecuta como comando separado. Si el directorio ya registra una prueba, el programa evita volver a ajustarlo o repetir la evaluación.

### Completar la muestra con TMDb

La primera corrida dejó 91 fichas utilizables de 10.000 candidatos. Para reforzar los años de evaluación, ejecuta:

```powershell
.\generar_dataset_tmdb.cmd --coverage
```

El nuevo diseño reutiliza las fichas elegibles de 2015-2021 de la caché para entrenamiento. Para 2022, 2023 y 2024, sortea candidatos por año en franjas de **5-49, 50-499 y 500 o más votos**, con cupos de 200, 300 y 300 por año, respectivamente. La selección reciente se congela con semilla y catálogo verificables, y excluye los títulos de validación y prueba del censo exploratorio si su CSV está disponible. La consulta respeta el catálogo teatral y se verifica el año del primer estreno teatral de cada ficha.

Los votos sirven para priorizar la recolección y se usan solo en el muestreo. Los resultados se aplican a películas con cierta visibilidad en TMDb cuyos datos financieros están disponibles. Los cupos son máximos, sujetos al contenido de cada franja. Presupuesto y recaudación se revisan después del sorteo para determinar elegibilidad y etiqueta.

El recolector guarda esta corrida en `datos_actualizados/ruta_a/cobertura/tmdb/`. Repite el mismo comando si se interrumpe. En `calidad.json`, revisa `meets_eval_coverage`, el conteo por clase y `coverage_by_stratum`. El piso operativo sigue siendo 30 por clase en validación y prueba. Si ya está descargada, puedes reconstruir la corrida sin red con `python build_movies_dataset.py --coverage --assemble-only`.

#### Reproducir el muestreo original

```powershell
.\generar_dataset_tmdb.cmd --pilot
.\generar_dataset_tmdb.cmd
```

Si ya configuraste `TMDB_TOKEN` o `TMDB_API_KEY`, puedes usar directamente `python build_movies_dataset.py --pilot` y `python build_movies_dataset.py`. La credencial ingresada por el lanzador queda en memoria. Conserva una sola ejecución de descarga por carpeta de caché.

Se corta el catálogo a enero de 2015–diciembre de 2024. Los candidatos son películas descubiertas por TMDb con estreno teatral limitado o general. Los IDs se deduplican tomando primero el mes más temprano encontrado dentro del período. El orden usa semilla 42 dentro de cada estrato y alterna años. No se utiliza la etiqueta, recaudación, presupuesto ni popularidad para ordenar candidatos. El catálogo que ya existe cubre los 120 meses y se reutiliza. El conjunto final usa la fecha más temprana de estreno teatral mundial conocida.

El piloto y la muestra comparten el mismo orden. El programa consulta solo los detalles faltantes, combina créditos y fechas en una sola llamada, usa cuatro trabajadores y limita las solicitudes globales a ocho por segundo. Si hay HTTP 429 espera `Retry-After`. Guarda cada detalle conforme llega y guarda el estado al concluir cada bloque de hasta 250. Las rondas de la muestra son 300, 5.000, 7.500 y 10.000 candidatos en total, y termina en el primer corte que alcance 2.000 etiquetas válidas o agote el presupuesto de consultas. El rendimiento observado determinará si hacen falta más candidatos o un diseño de muestreo complementario. El piloto puede durar varios minutos si hay latencia o reintentos.

La tasa de datos financieros completos puede ser baja. Los tamaños son objetivos de planificación. Para evitar una falsa impresión de representatividad, el informe separa el censo exploratorio cacheado de la muestra por cuotas. Las actualizaciones son manuales y versionadas con `--out-dir` y el hash de catálogo. Conservar los datos previos permite replicar el trabajo.

Cuando la muestra tenga cobertura:

```powershell
$datos = 'datos_actualizados/ruta_a/cobertura/tmdb/peliculas_elegibles.csv'
python entrenar.py --data $datos --out resultados/ruta_a_v1
python entrenar.py --data $datos --out resultados/ruta_a_v1 --evaluate-test
```

El conjunto de prueba se mantiene fuera del ajuste. Entrenamiento 2015–2021, validación 2022 y prueba 2023–2024. Para la prueba confirmatoria se exige un mínimo operativo de 30 observaciones por clase en validación y prueba. Ese piso permite detectar muestras pequeñas, pero no garantiza potencia estadística ni representatividad.

Para regenerar el informe técnico y el resumen ejecutivo con los resultados finales:

```powershell
python documentacion/generar_informes.py
```

Si faltan los diagnósticos de desarrollo, genéralos con `python evaluar_tecnica.py`.

## Demostración local

Abre dos terminales en la raíz del proyecto:

```powershell
python -m aplicacion.servicio
```

```powershell
python -m aplicacion.generador --interval 5 --scenario demostracion
```

Abre [el panel local](http://127.0.0.1:8050). El generador toma fichas completas de validación y envía registros normales, duración faltante, presupuesto atípico, presupuesto inválido y una pausa de 15 segundos. El panel muestra latencia, estado, alertas, historial y sensibilidad a cambios puntuales de entrada. Los ejemplos de la demo sirven para verificar el flujo. Las métricas se calculan aparte con películas reales reservadas. La cadencia automática del generador es independiente de TMDb.

Para un modelo versionado, pasar `--model resultados/ruta_a_v1/modelo.joblib` al servicio y `--examples resultados/ruta_a_v1/ejemplos_demo.json` al generador. Los binarios joblib deben provenir de este proyecto y ejecutarse con versiones compatibles con las registradas en `validacion.json`.

## Archivos de evidencia

| Archivo | Contenido |
| --- | --- |
| `extraccion.jsonl` | Filas de API normalizadas tal como llegaron a la caché histórica. Las respuestas HTTP nuevas también se guardan en `cache_tmdb_v2/raw_v3/`. |
| `peliculas_auditadas.csv` | Metadatos del período, etiquetas disponibles y motivos de exclusión por fila. |
| `peliculas_elegibles.csv` | Filas con presupuesto y recaudación positivos, etiqueta provisional y partición. |
| `calidad.json`, `muestra.json`, `plan.json`, `progreso.json` | Cobertura, exclusiones, errores, candidatos, versión del catálogo y tiempos. El censo omite plan y progreso al ensamblar detalles ya disponibles. |
| `validacion.json`, `prueba.json`, `cv_*.csv` | Comparación de modelos, evaluación temporal interna, métricas e incertidumbre. |
| `documentacion/diccionario.md` | Definiciones, tipos, unidades y uso de columnas. |
| `output/pdf/` | Informe técnico y resumen ejecutivo con los resultados finales. |
| `output/word/Informe_tecnico_peliculas_compacto.docx` | Informe técnico editable con índice enlazado. |
| `output/presentacion/` | Presentación de la corrida exploratoria. |
| `historico/revisiones_finalml/` | Word anterior, borradores de presentación y herramientas de revisión archivadas. |

Datos y credenciales quedan excluidos de Git. Para una entrega académica, respalda las evidencias permitidas según las condiciones de la fuente.

This product uses the TMDB API but is not endorsed or certified by TMDB.

Documentación oficial de [descubrimiento](https://developer.themoviedb.org/reference/discover-movie), [consultas combinadas](https://developer.themoviedb.org/docs/append-to-response) y [límites](https://developer.themoviedb.org/docs/rate-limiting).
