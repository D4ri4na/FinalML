# Clasificación del desempeño comercial de películas

Proyecto integrador de Machine Learning, Ruta A. La clase 1 indica que la recaudación mundial registrada por TMDb es al menos el doble del presupuesto. La clase 0 indica que queda por debajo. Los registros con valores financieros desconocidos, incluidos los ceros de TMDb, quedan sin etiqueta. El umbral omite gastos de distribución, marketing e ingresos que recibe el estudio.

## Modelo final y resultados

El modelo final es **v3**: regresión logística entrenada con 4.089 películas (2008-2021), con el historial de éxito previo de productoras, elenco, dirección y franquicia, y predicción selectiva. Está en `resultados/ruta_a_v3/`.

| Prueba | v3 | Árbol v1 | Clase mayoritaria |
| --- | --- | --- | --- |
| 2023-2024 (214 películas): exactitud | **68,7 %** | 58,9 % | 55,1 % |
| 2023-2024: F1 macro | **0,682** | 0,572 | 0,355 |
| 2023-2024: exactitud en las respondidas (84 %) | **72,2 %** | — | — |
| **2025, nueva (222 películas): exactitud** | **66,2 %** | — | 61,7 % |
| 2025: F1 macro | **0,646** | — | 0,382 |
| 2025: exactitud en las respondidas (83 %) | 67,4 % | — | — |

La prueba 2023-2024 ya se había usado una vez con v1, por eso se evaluó además el modelo congelado con estrenos de 2025 (`python -m experimentos.prueba_2025 recolectar` y `evaluar`). Esa es la cifra más confiable: unas dos de cada tres películas. La regla «dudoso» no alcanzó en 2025 la meta de 70 %. El informe técnico (`output/pdf/Informe_tecnico_peliculas.pdf`) documenta la evolución v1 → v3, los supuestos y las limitaciones.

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

El notebook `Proyecto_Integrador_Peliculas.ipynb` recorre el modelo final v3 con sus evidencias guardadas: exploración, supuestos, comparación de modelos, prueba, predicción selectiva y ejemplos con la misma tubería de la aplicación. Se guarda con sus salidas y no reentrena.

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

Para reproducir el modelo final v3, sus análisis y el informe:

```powershell
python -m experimentos.calendario
python -m experimentos.medir_bloques --ampliado
python entrenar.py --data $datos --out resultados/ruta_a_v3 --ampliar
python -m experimentos.selectiva --model resultados/ruta_a_v3
python entrenar.py --data $datos --out resultados/ruta_a_v3 --evaluate-test
python -m experimentos.prueba_2025 recolectar
python -m experimentos.prueba_2025 evaluar
python documentacion/analisis_final.py
python documentacion/generar_informes.py
python -m jupyter nbconvert --to notebook --execute --inplace Proyecto_Integrador_Peliculas.ipynb
```

`analisis_final.py` genera en `resultados/ruta_a_v3/informe/` los gráficos de exploración, supuestos (VIF, linealidad del logit, residuos), curvas de validación, aporte por bloque y costos que usa el informe.

## Experimentos para aumentar la exactitud

La meta inicial era **80 % de exactitud** sobre todas las películas. Tras probar todas las variables disponibles en TMDb, el techo medido quedó entre 66 y 68 %. La meta vigente es **al menos 70 % en las películas que el modelo responde**, informando siempre la cobertura: se cumplió en 2023-2024 (72,2 %) pero no en la prueba nueva de 2025 (67,4 %). Los resultados de 2023-2024 no se usan para seleccionar variables, modelos ni umbrales.

El desarrollo usa pliegues temporales dentro de 2015-2021 y una revisión posterior en 2022. La recaudación, los votos, la popularidad y las reseñas de la película evaluada quedan excluidos. El historial de otras películas solo puede aportar datos disponibles para la fecha evaluada. Una prueba retrospectiva con recaudaciones históricas y un rezago supuesto debe identificarse como tal. Consulta `experimentos/registro_exactitud.csv` para las corridas y sus métricas de desarrollo.

Ejecuta la comparación con la caché de fichas existente. El comando guarda las métricas y la curva de aprendizaje en `resultados/exactitud_desarrollo_v2/`.

```powershell
python -m experimentos.mejorar_exactitud
```

Para reproducir la ampliación con TMDb, los recolectores piden el token sin mostrarlo si falta la variable de entorno. Los votos solo intervienen en el sorteo de la ampliación 2020-2021. Las sinopsis y palabras clave son fichas actuales, sin una versión archivada previa al estreno. La comparación de presupuesto real usa el promedio anual del CPI-U disponible antes de cada estreno. [Tabla histórica de la BLS](https://www.bls.gov/cpi/tables/supplemental-files/historical-cpi-u-202312.pdf)

```powershell
python -m experimentos.recolectar_texto
python -m experimentos.recolectar_recientes
python -m experimentos.mejorar_exactitud --texto datos_actualizados/cache_tmdb_v2/texto_desarrollo.jsonl --out resultados/exactitud_desarrollo_v2_texto
python -m experimentos.mejorar_exactitud --solo-ampliados --texto datos_actualizados/cache_tmdb_v2/texto_desarrollo.jsonl --cache-adicional datos_actualizados/cache_tmdb_v2/entrenamiento_reciente/details.jsonl --out resultados/exactitud_desarrollo_v2_tmdb
```

El pipeline principal (`variables.py`) incluye ahora la tasa de éxito previa de dirección, elenco principal y productoras, junto con cuántas de sus películas anteriores conoce. Solo cuenta estrenos con al menos 90 días de antigüedad, la misma regla que la etiqueta. También incluye el conteo de títulos previos de la productora y la clasificación por edades. Para medir el aporte de cada bloque con validación rodante en 2017-2022, sin leer la prueba, usa:

```powershell
python -m experimentos.medir_bloques
```

La opción `--lightgbm` añade comparaciones si LightGBM está instalado en el entorno. Cuando el candidato justifique una evaluación final, se fijan el modelo y su umbral antes de abrir las etiquetas. El diseño busca alrededor de 600 películas de estrenos posteriores a 2024, con al menos 30 por clase, para estimar la exactitud en la muestra completa.

## Demostración local

Abre dos terminales en la raíz del proyecto:

```powershell
python -m aplicacion.servicio
```

```powershell
python -m aplicacion.generador --interval 5 --scenario demostracion
```

Abre [el panel local](http://127.0.0.1:8050). El generador toma fichas completas de validación y envía registros normales, duración faltante, presupuesto atípico, presupuesto inválido y una pausa de 15 segundos. El panel muestra latencia, estado, alertas, historial, un gráfico de los últimos puntajes con la zona «dudoso», las tres variables que más pesaron en cada predicción y la sensibilidad a cambios puntuales de entrada. El servicio precarga el modelo al iniciar. Los ejemplos de la demo sirven para verificar el flujo. Las métricas se calculan aparte con películas reales reservadas. La cadencia automática del generador es independiente de TMDb.

El servicio y el generador usan por defecto `resultados/ruta_a_v3/`, entrenado con películas extra de la caché y con predicción selectiva:

```powershell
python entrenar.py --data datos_actualizados/ruta_a/cobertura/tmdb/peliculas_elegibles.csv --out resultados/ruta_a_v3 --ampliar
python -m experimentos.selectiva --model resultados/ruta_a_v3
```

La predicción selectiva elige, con predicciones fuera de muestra de 2017-2021, el margen alrededor del corte desde el cual el modelo acierta al menos 70 %. Dentro de ese margen el panel muestra «Dudoso: no se pronuncia». Toda cifra de exactitud debe informarse junto con su cobertura (`selectiva.json`). Para otra versión, pasar `--model resultados/ruta_a_v1/modelo.joblib` al servicio y `--examples resultados/ruta_a_v1/ejemplos_demo.json` al generador. Los binarios joblib deben provenir de este proyecto y ejecutarse con versiones compatibles con las registradas en `validacion.json`.

## Archivos de evidencia

| Archivo | Contenido |
| --- | --- |
| `extraccion.jsonl` | Filas de API normalizadas tal como llegaron a la caché histórica. Las respuestas HTTP nuevas también se guardan en `cache_tmdb_v2/raw_v3/`. |
| `peliculas_auditadas.csv` | Metadatos del período, etiquetas disponibles y motivos de exclusión por fila. |
| `peliculas_elegibles.csv` | Filas con presupuesto y recaudación positivos, etiqueta provisional y partición. |
| `calidad.json`, `muestra.json`, `plan.json`, `progreso.json` | Cobertura, exclusiones, errores, candidatos, versión del catálogo y tiempos. El censo omite plan y progreso al ensamblar detalles ya disponibles. |
| `validacion.json`, `prueba.json`, `cv_*.csv` | Comparación de modelos, evaluación temporal interna, métricas e incertidumbre. |
| `resultados/ruta_a_v3/selectiva.json` | Corte, margen de abstención, cobertura y exactitud de la predicción selectiva. |
| `resultados/ruta_a_v3/informe/` | Gráficos y tablas del análisis final que usa el informe técnico. |
| `resultados/bloques_historial_ampliado_v3/` | Aporte medido de cada bloque de variables, con y sin películas extra. |
| `documentacion/diccionario.md` | Definiciones, tipos, unidades y uso de columnas. |
| `output/pdf/` | Informe técnico y resumen ejecutivo con los resultados finales. |
| `output/presentacion/` | Presentación final exportada de Canva (PDF y PowerPoint, con el guion en las notas). |
| `historico/entrega_v1/` | Informe, presentación y generadores de la primera entrega (modelo v1). Solo como referencia. |
| `documentacion/guia_defensa.md` | Guion de la exposición, recorrido de la demo y respuestas a preguntas probables. |
| `historico/revisiones_finalml/` | Word anterior, borradores de presentación y herramientas de revisión archivadas. |

Datos y credenciales quedan excluidos de Git. Para una entrega académica, respalda las evidencias permitidas según las condiciones de la fuente.

This product uses the TMDB API but is not endorsed or certified by TMDB.

Documentación oficial de [descubrimiento](https://developer.themoviedb.org/reference/discover-movie), [consultas combinadas](https://developer.themoviedb.org/docs/append-to-response) y [límites](https://developer.themoviedb.org/docs/rate-limiting).
