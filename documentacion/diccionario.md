# Diccionario de variables

La fuente es la API de TMDb, con una observación por ID. Un valor separado por `|` representa una lista en el CSV. La fecha se guarda en formato ISO 8601 y el importe financiero en USD tal como lo reporta TMDb.

| Campo | Tipo o unidad | Uso |
| --- | --- | --- |
| tmdb_id, title, source_url | Entero, texto, URL | Identificar y rastrear el registro. |
| release_date | Fecha | Primer estreno teatral mundial conocido. Determina año, estacionalidad y división temporal. |
| release_type, release_country | Texto | Auditoría del estreno elegido. |
| age_certification | País:código (p. ej. `US:PG-13`) | Predictor categórico (one-hot). Vacío se codifica como «(faltante)». |
| primary_release_date, release_date_us, reference_market | Fecha, fecha, texto | Comparar las fechas disponibles y documentar el mercado de referencia. |
| budget_usd | USD entero | Predictor tras log(1 + presupuesto). Un cero indica presupuesto desconocido. |
| runtime_minutes | Minutos | Predictor. El pipeline utiliza mediana de entrenamiento e indicador si hubo duraciones faltantes. |
| genres | Lista de nombres TMDb | Predictores binarios por género con las categorías oficiales empleadas en el proyecto. |
| original_language | Código de idioma | Predictor con codificación categórica. |
| production_countries | Códigos por país | Predictores de primer país reportado y cantidad de países. El orden procede de TMDb. |
| director_ids, cast_ids | Listas de identificadores | Mayor número de títulos de fecha estrictamente anterior dentro del conjunto de ajuste para un director o integrante del elenco. Hasta diez intérpretes. |
| production_company_ids | Lista de identificadores | Predictor: títulos previos de la productora y tasa de éxito previa. |
| collection_id | Identificador de colección TMDb | Predictor: resultado de las entregas anteriores de la misma franquicia. |
| is_sequel, sequel_inference | Vacío | Columnas del esquema anterior. La Ruta A evita consultar colecciones. |
| revenue_worldwide_usd | USD entero | Construcción de la etiqueta. Un cero indica recaudación desconocida. |
| success | 0, 1 o vacío | Clase 1 si recaudación ≥ 2 × presupuesto. |
| collected_at, revenue_observed_at | Fecha y hora UTC | Fecha de observación en la API. |
| outcome_complete, completion_basis, label_status | Texto | Constancia del grado de madurez, heurística de 90 días y etiqueta provisional. |
| eligible_for_training, exclusion_reason | 0/1, texto | Clasificación utilizable y motivo de exclusión. |
| features_as_of, pre_release_features_verified | Vacío, 0 | Indican que la disponibilidad histórica preestreno de los metadatos no se verificó. |
| tmdb_status | Texto | Estado publicado por TMDb. Solo `Released` genera etiqueta. |
| split | train, val o test | Partición temporal. |
| skip_reason | Texto | Motivo de omisión en JSONL, por ejemplo ausencia de estreno teatral o HTTP 404. |

El modelo final (v3) recibe presupuesto, duración, fecha, géneros, idioma, países, dirección, elenco, productoras, franquicia y clasificación por edades. Los recuentos de trayectoria excluyen estrenos del mismo día y usan únicamente datos del pliegue de ajuste. Cubren el catálogo disponible y pueden subestimar carreras anteriores a 2008 o trabajos ausentes en la muestra. La captura actual puede registrar revisiones posteriores al estreno.

## Variables derivadas por el pipeline (`variables.MovieFeatures`)

| Variable | Cálculo | Uso en v3 |
| --- | --- | --- |
| log_budget | log(1 + presupuesto USD) | Sí |
| release_year, season_sin, season_cos | Año y mes cíclico de la fecha de estreno | Sí |
| country_count, first_country | Número de países y primer país reportado | Sí |
| director_previous, cast_previous, company_previous | Mayor número de títulos previos en el conjunto de ajuste | Sí |
| director_success_rate, cast_success_rate, company_success_rate, collection_success_rate | Tasa de éxito de películas previas, suavizada hacia la tasa global con dos películas ficticias. Solo cuenta estrenos con al menos 90 días de antigüedad, como la etiqueta. El elenco usa las tres primeras personas. | Sí |
| director_known, cast_known, company_known, collection_known | Número de películas previas con resultado conocido que alimentan la tasa | Sí |
| competition_big, competition_share | Estrenos de al menos 50 M USD a ±7 días y parte del presupuesto de esa semana, con `datos_actualizados/calendario_estrenos.csv` | No: medido sin aporte (bloque experimental) |
| genre_* | Indicador por cada género TMDb | Sí |

