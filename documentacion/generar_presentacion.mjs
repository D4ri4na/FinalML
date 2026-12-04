import fs from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

const runtime = process.env.RUNTIME_NODE_MODULES ??
  path.join(process.env.USERPROFILE, ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules");
const require = createRequire(path.join(runtime, "__resolver.cjs"));
const { Presentation, PresentationFile } = await import(
  pathToFileURL(require.resolve("@oai/artifact-tool")).href);
const results = "resultados/ruta_a_exploratoria";
const output = "output/presentacion";
const review = "resultados/revision/diapositivas";
await Promise.all([fs.mkdir(output, { recursive: true }), fs.mkdir(review, { recursive: true })]);

const read = async (file) => JSON.parse(await fs.readFile(file, "utf8"));
const validation = await read(path.join(results, "validacion.json"));
const test = await read(path.join(results, "prueba.json"));
const pilot = await read("datos_actualizados/ruta_a/piloto/cache/calidad.json");
const quality = await read("datos_actualizados/ruta_a/historico/calidad.json");
const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const color = { navy: "#142939", teal: "#176B73", light: "#F2F7F7",
  white: "#FFFFFF", muted: "#48616D", line: "#D9E5E6", warm: "#B3643B" };
const value = (n) => n.toLocaleString("es-BO", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const whole = (n) => n.toLocaleString("es-BO");
const names = { mayoria: "Mayoría", logistica: "Logística", svm_rbf: "SVM RBF", arbol: "Árbol",
  random_forest: "Random Forest", gradient_boosting: "Gradient Boosting", adaboost: "AdaBoost" };

function box(slide, name, content, left, top, width, height, options = {}) {
  const shape = slide.shapes.add({ name, geometry: "textbox",
    position: { left, top, width, height }, fill: "none",
    line: { style: "solid", fill: "none", width: 0 } });
  shape.text = content;
  shape.text.style = { typeface: "Arial", fontSize: options.size ?? "19pt",
    bold: options.bold ?? false, color: options.color ?? color.navy,
    insets: { top: 0, bottom: 0, left: 0, right: 0 }, verticalAlignment: "top" };
  return shape;
}

function rule(slide, left, top, width, fill = color.line) {
  slide.shapes.add({ name: "Línea", geometry: "rect", position: { left, top, width, height: 2 },
    fill, line: { style: "solid", fill: "none", width: 0 } });
}

function notes(slide, body, source) {
  slide.speakerNotes.text = [{ runs: [{ run: "Notes", textStyle: { bold: true } }] },
    { runs: [{ run: body }] }, { runs: [] }, { runs: [] },
    { runs: [{ run: "Sources", textStyle: { bold: true } }] }, { runs: [{ run: source }] }];
}

function body(title, subtitle, source) {
  const slide = deck.slides.add();
  slide.background.fill = color.white;
  box(slide, "Title", title, 68, 52, 1144, 57, { size: "34pt", bold: true });
  box(slide, "Subtitle", subtitle, 69, 119, 1110, 63, { size: "18pt", color: color.muted });
  rule(slide, 68, 649, 1144);
  box(slide, "Fuente", source, 68, 669, 1120, 30, { size: "10pt", color: color.muted });
  return slide;
}

function panel(slide, heading, detail, left, top, width = 500) {
  box(slide, "Panel heading", heading, left, top, width, 38, { size: "21pt", bold: true, color: color.teal });
  box(slide, "Contenido", detail, left, top + 47, width, 105, { size: "19pt" });
}

const cover = deck.slides.add();
cover.background.fill = color.navy;
rule(cover, 80, 169, 160, "#63BEC0");
box(cover, "Title", "Desempeño comercial\nde películas mediante\naprendizaje automático",
    80, 205, 1120, 258, { size: "50pt", bold: true, color: color.white });
box(cover, "Subtitle", "Machine Learning, Ruta A  /  Estrenos de 2015 a 2024",
    82, 512, 1090, 48, { size: "21pt", color: "#C9E6E6" });
notes(cover, "Abrir con la pregunta de si podemos anticipar el umbral comercial usando la ficha de producción.",
      "Rúbrica del proyecto final, Ruta A. Catálogo de The Movie Database.");

const problem = body("¿La recaudación alcanza el doble del presupuesto?",
  "Clasificamos películas con características de producción y una referencia comercial verificable.",
  "Fuente de los datos: The Movie Database (TMDb).");
panel(problem, "Clase 1", "La recaudación mundial reportada alcanza al menos 2 veces el presupuesto.", 70, 222, 536);
panel(problem, "Clase 0", "La recaudación se ubica por debajo de 2 veces el presupuesto.", 660, 222, 520);
panel(problem, "Ficha de entrada", "Presupuesto, duración, estreno, géneros, países, idioma y trayectoria previa.", 70, 428, 536);
panel(problem, "Cobertura de la etiqueta", "Las fichas sin datos financieros quedan fuera. El umbral omite varios gastos del negocio.", 660, 428, 520);
notes(problem, "Explicar que el presupuesto forma parte de la regla de etiquetado y figura también como dato de producción.",
      "documentacion/diccionario.md; clasificación provisional del recolector.");

const sample = body("La caché aportó 1.725 películas utilizables",
  "La cobertura reciente fue el principal límite del experimento.",
  "Fuente: extracción del proyecto desde TMDb y auditoría por partición.");
const groups = [["2015–2021", validation.training_rows, "Entrenamiento"],
  ["2022", validation.validation_rows, "Validación"], ["2023–2024", test.metrics.n, "Prueba exploratoria"]];
groups.forEach(([years,n,label],i)=>{
  const x = 72 + i * 389;
  box(sample, "Partición", label, x, 237, 350, 33, { size: "19pt", bold: true });
  box(sample, "Cantidad", whole(n), x, 276, 350, 83, { size: "50pt", bold: true, color: color.teal });
  box(sample, "Período", years, x, 366, 350, 36, { size: "18pt", color: color.muted });
});
rule(sample, 71, 439, 1120);
box(sample, "Auditoría", `Piloto de ${pilot.selected} candidatos: ${pilot.resolved} con detalle en caché y ${pilot.eligible} con etiqueta válida.`,
    72, 477, 1110, 44, { size: "20pt" });
box(sample, "Selección", `El censo exploratorio revisó ${whole(quality.selected)} fichas. La descarga por cuotas usa semilla 42.`,
    72, 540, 1110, 52, { size: "19pt", color: color.muted });
notes(sample, "El catálogo disponible cubre los 120 meses. Los estratos se alternan y se descargan los detalles faltantes en bloques de 250.",
      "datos_actualizados/ruta_a/historico/calidad.json y piloto/cache/calidad.json.");

const compare = body("AdaBoost quedó primero en la validación de 2022",
  "F1 macro pondera por igual el desempeño de las dos clases.",
  "Fuente: comparación temporal propia con datos de TMDb. Validación de 21 películas.");
const ranking = validation.ranking.toReversed();
compare.charts.add("bar", {
  position: { left: 64, top: 199, width: 748, height: 416 },
  categories: ranking.map(r => names[r.model]),
  series: [{ name: "F1 macro", values: ranking.map(r => Number(r.validation.f1_macro.toFixed(3))), fill: color.teal }],
  barOptions: { direction: "bar", grouping: "clustered", gapWidth: 65 },
  hasLegend: false,
  dataLabels: { showValue: true, position: "outEnd", textStyle: { fontSize: "13pt" } },
  xAxis: { textStyle: { fontSize: "14pt" } },
  yAxis: { min: 0, max: 1, textStyle: { fontSize: "12pt" } },
});
panel(compare, "Validación temporal", "Cada pliegue aprende de años anteriores. La comparación final de candidatos usa 2022.", 849, 237, 357);
panel(compare, "Selección del umbral", "El ganador conservó 0,50. La prueba de 2023–2024 se abrió después.", 849, 435, 357);
notes(compare, "AdaBoost y Random Forest casi empatan en los pliegues internos, cerca de 0,610. El ganador quedó primero al comparar las reglas originales en 2022.",
      "resultados/ruta_a_exploratoria/validacion.json y tablas cv_*.csv.");

const trial = body("La ventaja en la prueba reciente sigue incierta",
    "La evaluación exploratoria incluye 28 películas estrenadas en 2023–2024.",
    "Fuente: prueba reservada con datos de TMDb. Intervalo bootstrap pareado y estratificado del 95 %.");
const metrics = [[value(test.metrics.f1_macro), "F1 macro de AdaBoost"],
  [value(test.baseline_metrics.f1_macro), "F1 macro de la mayoría"],
  [`${test.metrics.confusion[1][1]} de ${test.metrics.by_class["1"].support}`, "Casos de clase 1 detectados"]];
metrics.forEach(([n,label],i)=>{
  const x = 71 + i * 389;
  box(trial, "Resultado", n, x, 238, 360, 83, { size: "47pt", bold: true, color: i===2?color.warm:color.teal });
  box(trial, "Medida", label, x, 342, 370, 65, { size: "18pt", bold: true });
});
rule(trial, 71, 433, 1135);
const ci = test.ci.delta_vs_majority;
box(trial, "Intervalo", `Intervalo para la diferencia de F1: [${value(ci[0])}, ${value(ci[1])}]. Incluye cero.`,
    72, 470, 1110, 48, { size: "22pt" });
box(trial, "Conclusión", "La cobertura de películas recientes debe ampliarse antes de sostener una mejora.",
    72, 540, 1110, 52, { size: "19pt", color: color.muted });
notes(trial, "Hubo cinco falsos positivos y ocho falsos negativos. El Brier de AdaBoost empeoró ligeramente frente a la línea base.",
      "resultados/ruta_a_exploratoria/prueba.json y predicciones_prueba.csv.");

const demo = body("Demostración del sistema en tiempo real",
    "Un generador independiente envía una ficha cada cinco segundos.",
    "This product uses the TMDB API but is not endorsed or certified by TMDB.");
panel(demo, "Generador", "Alterna fichas normales, duración faltante, un presupuesto atípico y una pausa programada.", 70, 223, 530);
panel(demo, "Servicio de inferencia", "Valida el registro y ejecuta el pipeline guardado. Rechaza entradas inválidas y mantiene el historial.", 660, 223, 530);
panel(demo, "Panel en vivo", "Muestra clase, latencia, estado del flujo, avisos y sensibilidad a cambios en la ficha.", 70, 441, 530);
panel(demo, "Siguiente paso", "Completar la muestra de TMDb y reservar una prueba con mayor cobertura de ambas clases.", 660, 441, 530);
notes(demo, "Abrir el panel local. Mostrar el rechazo del presupuesto negativo y esperar la recuperación automática después de la pausa.",
      "aplicacion/servicio.py, aplicacion/generador.py y aplicacion/panel.html.");

const pptx = await PresentationFile.exportPptx(deck);
await pptx.save(path.join(output, "Presentacion_peliculas_ruta_a.pptx"));
for (const [i, slide] of deck.slides.items.entries()) {
  const png = await deck.export({ slide, format: "png", scale: 0.7 });
  await fs.writeFile(path.join(review, `diapositiva-${i + 1}.png`), new Uint8Array(await png.arrayBuffer()));
}

