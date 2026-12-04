# Resultado del experimento de mejora del accuracy

Se evaluaron las mismas 2.583 películas de desarrollo mediante validación anidada: tres folds externos y dos internos. La prueba anterior de 646 películas no se reutilizó. Se compararon ocho estrategias, con 24 evaluaciones externas y cuatro candidatos por búsqueda.

La comparación mide el efecto de incorporar productoras e identidades del elenco y directores. Ambas representaciones se ajustan ahora priorizando accuracy; no es una comparación directa con las cifras de prueba del informe original.

| Modelo | Base | Ampliada | Cambio en puntos porcentuales |
|---|---:|---:|---:|
| Arbol | 57.8% | 56.9% | -0.97 |
| Boosting | 59.0% | 61.2% | +2.13 |
| RandomForest | 61.4% | 61.9% | +0.54 |
| SVM | 61.3% | 63.3% | +2.01 |

SVM y Boosting mejoraron en las tres particiones externas. Random Forest mejoró poco en promedio y el Árbol empeoró: más variables no ayudan a todos los modelos. La estrategia observada con mayor accuracy externo fue SVM ampliada. Tres folds no bastan para garantizar que la ventaja se repita en otros periodos ni sobre estrenos futuros.

El F1 macro interno de 0.55 se utiliza como preferencia: si ningún candidato lo alcanza, la búsqueda elige el mayor F1 macro y deja registrado ese valor. No se oculta ese incumplimiento.

El notebook contiene la ejecución y el ajuste final de un modelo candidato usando solo desarrollo. Para confirmar generalización final hacen falta datos adicionales no usados para elegir estas estrategias. No se reemplazó el informe anterior con una afirmación de mejora sobre su prueba.

Los archivos nuevos necesarios se describen en ../DATOS_PARA_MEJORAR.md. La pregunta sobre predecir después del estreno todavía no cambia el objetivo: este experimento sigue usando solo variables supuestamente disponibles antes del estreno.

Referencia metodológica: https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html
