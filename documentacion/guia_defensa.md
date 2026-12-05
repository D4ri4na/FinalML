# Guía para la defensa

Repositorio: https://github.com/D4ri4na/FinalML

Presentación: [Canva](https://www.canva.com/design/DAHct5MVTew/T_5M6gshhzuELnvbxPbT1A/edit). El guion de cada diapositiva está en sus notas del orador.

## 1. Tiempos

| Bloque | Diapositivas | Tiempo objetivo |
| --- | --- | --- |
| Problema y meta | 1–6 | 2 min |
| Datos y método | 7–10 | 1 min 20 s |
| Resultados y límites | 11–14 | 1 min 20 s |
| Demostración en vivo | 15–18 | 3 a 4 min |
| Cierre | 19 | 20 s |
| **Total** | 19 | **8 a 9 min** |

Ensaya con cronómetro al menos dos veces. Si te pasas, recorta la demo, no las diapositivas de resultados.

## 2. Antes de entrar

1. Abre `abrir_demo_local.cmd` **5 minutos antes**. El servicio tarda entre 12 y 25 segundos en arrancar; el lanzador espera hasta 60.
2. Comprueba que se abrió el panel en `http://127.0.0.1:8051/` y que el estado dice «Recibiendo fichas».
3. Deja abiertas tres ventanas: la presentación, el panel y la consola del generador.
4. Si el lanzador dice que no pudo verificar el servicio, cierra las ventanas «FinalML» y vuelve a abrirlo.

## 3. Recorrido de la demo

El generador repite un ciclo de 7 envíos, uno cada 5 segundos:

| Envío del ciclo | Qué envía | Qué mostrar en el panel |
| --- | --- | --- |
| 1 y 2 | Fichas normales | Predicción, meta, «Lo que más pesó» |
| 3 | Duración faltante | Aviso de imputación: el sistema no se cae |
| 4 | Presupuesto de 900 M | Aviso «fuera del percentil 1–99» |
| 5 | Presupuesto inválido (-1) | Fila «Rechazada» en el historial; el servicio sigue funcionando |
| 6 | Pausa de 15 s | Estado «Pausa en la recepción» y luego se recupera solo |
| 7 | Ficha normal | — |

Los casos **«Dudoso: no se pronuncia»** aparecen solos cuando el puntaje cae cerca del corte. Si aparece uno, señálalo en el gráfico de puntajes (zona gris).

Después, la **ficha manual** (diapositivas 17–18): «Probar mi película» → *Proyecto Aurora*, estreno 14/06/2024, 105 min, USD 20.000.000. El modelo responde «Prevé quedar por debajo».

Frase para explicar la arquitectura: *«Un programa aparte envía fichas por HTTP a un servicio local. El servicio carga el modelo ya entrenado, valida cada ficha, predice y guarda todo en una base SQLite. El panel lee ese historial cada pocos segundos.»*

**Plan B:** si la demo falla, muestra el historial que quedó guardado y explica el flujo con la diapositiva 16. No improvises con la consola.

## 4. Preguntas probables y respuestas cortas

**¿Por qué cambiaron del árbol a la regresión logística?**
Con más películas antiguas y el historial de éxito de productoras y franquicias, la logística fue la mejor en 2022 y la más estable año a año. En la prueba subió de 58,9 % a 68,7 % de aciertos.

**¿La prueba sigue siendo válida si ya la habían usado?**
La de 2023-2024 sí la habíamos mirado con la primera versión. Por eso hicimos una prueba nueva con 222 estrenos de 2025, sin tocar el modelo: acertó 66,2 %, muy cerca de lo que esperábamos (67,8 % en la validación interna).

**¿Por qué no llegan al 80 %?**
La ficha no dice nada de publicidad, salas ni críticas. Probamos todas las variables disponibles y el techo fue de 66 a 68 %. La regla «dudoso» ayudó en 2023-2024 (72 %), pero en 2025 quedó en 67 %: lo decimos tal cual.

**¿Qué es exactamente «dudoso»?**
Cuando el puntaje queda entre 0,357 y 0,467, muy cerca del corte de 0,412. Ese margen se eligió con datos de 2017 a 2021. Responde cerca del 84 % de las películas; acertó 72 % de las respondidas en 2023-2024 y 67 % en 2025. Recalibrarlo cada año es la primera mejora pendiente.

**¿Qué variable pesa más?**
El éxito previo de la productora; luego la franquicia y la duración. Son asociaciones, no causas.

**¿Cómo evitaron hacer trampa con los datos?**
Separamos por fecha; el historial de cada película solo cuenta estrenos con al menos 90 días de antigüedad; no usamos votos, popularidad ni recaudación como pista.

**¿Por qué F1 macro y no solo exactitud?**
F1 macro da el mismo peso a las dos clases y castiga al modelo que ignora los éxitos. La exactitud la usamos para comunicar.

**¿Bagging o boosting?**
Las diferencias entre ellos fueron menores que la diferencia entre un año y otro. Ninguno superó a la logística en 2022.

**¿Se cumplen los supuestos de la logística?**
El presupuesto no es lineal en el logit y hay variables redundantes. Probamos corregir ambas cosas y la exactitud no cambió, así que dejamos el modelo más simple con regularización.

**¿Qué pasa si llega un dato raro?**
Se rechaza si es inválido, se avisa si está fuera del rango habitual y se imputa si falta la duración. El servicio nunca se detiene y todo queda registrado.
