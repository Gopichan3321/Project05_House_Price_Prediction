// build_ppt.js - presentation for Project 5: House Price Prediction (Python + ML)
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const R = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "data", "key_results.json")));
const OUT = path.join(__dirname, "..", "presentation", "House_Price_Prediction_Presentation.pptx");
fs.mkdirSync(path.dirname(OUT), { recursive: true });

const THEME = {
  name: "Brick and Slate", headFontFace: "Bookman Old Style", bodyFontFace: "Calibri",
  colors: { dk1: "1F2A30", lt1: "FFFFFF", dk2: "264653", lt2: "F3F0EB",
    accent1: "264653", accent2: "B5482E", accent3: "E9C46A", accent4: "8A9499", accent5: "D7CFC4", accent6: "6A994E",
    hlink: "1C6FB5", folHlink: "6B4E9B" },
};
const HEAD = "Bookman Old Style";
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "House Price Prediction"; pres.author = "Data Analytics Portfolio";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "Title Dark", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.1, w: 8.6, h: 1.7, fontSize: 42, bold: true, color: C.background1, fontFace: HEAD, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 8.6, h: 1.0, fontSize: 19, color: C.accent5, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Content", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 27, bold: true, color: C.text2, fontFace: HEAD, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Project 5 · House Price Prediction · Python + Machine Learning", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});
pres.defineSlideMaster({
  title: "Closing Dark", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 27, bold: true, color: C.background1, fontFace: HEAD, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
});

const chartBase = () => ({
  catAxisLabelColor: "1F2A30", valAxisLabelColor: "8A9499", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: "1F2A30",
  valGridLine: { color: "E6E2DC", size: 0.75 }, catGridLine: { style: "none" }, showLegend: false, showTitle: true,
  titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: "1F2A30",
});
function card(slide, x, y, w, h, head, lines, name, size = 15) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: C.background2 }, line: { type: "none" }, rectRadius: 0.12, objectName: name + " card" });
  slide.addText([{ text: head, options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
    ...lines.map((t, i) => ({ text: t, options: { bullet: true, fontSize: size, color: C.text1, paraSpaceBefore: 8, breakLine: i < lines.length - 1 } }))],
  { x: x + 0.25, y: y + 0.2, w: w - 0.5, h: h - 0.4, valign: "top", isTextBox: true, objectName: name + " text" });
}
function badge(slide, x, y, label, fill, name) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.55, h: 0.55, fill: { color: fill }, line: { type: "none" }, objectName: name });
  slide.addText(String(label), { x, y, w: 0.55, h: 0.55, align: "center", valign: "middle", bold: true, fontSize: 15, color: C.background1, margin: 0, isTextBox: true });
}
function kpiRow(slide, items, y, darkFirst = true) {
  items.forEach(([n, l], i) => {
    const w = 12.1 / items.length - 0.2, x = 0.6 + i * (w + 0.2 + 0.2 / (items.length - 1) * 0);
    const dark = darkFirst && i === 0;
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 1.9, fill: { color: dark ? C.text2 : C.background2 }, line: { type: "none" }, rectRadius: 0.12, objectName: "kpi " + i });
    slide.addText(n, { x: x + 0.15, y: y + 0.15, w: w - 0.3, h: 0.95, align: "center", fontSize: 36, bold: true, fontFace: HEAD, color: dark ? C.accent3 : C.text2, margin: 0, isTextBox: true });
    slide.addText(l, { x: x + 0.15, y: y + 1.1, w: w - 0.3, h: 0.6, align: "center", fontSize: 14, color: dark ? C.background1 : C.text1, margin: 0, isTextBox: true });
  });
}
const T = R.test;

// 1 title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "Title Dark", sectionTitle: "Introduction" });
s.addText("House Price Prediction", { placeholder: "title" });
s.addText("Python + Machine Learning  ·  12,389 listings in Hyderabad, Bengaluru, Pune and Chennai  ·  Portfolio Project 5", { placeholder: "body" });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.9, y: 2.1, w: 2.8, h: 2.9, fill: { color: "335A69" }, line: { type: "none" }, rectRadius: 0.15, objectName: "hero card" });
s.addText([{ text: `R² ${T.R2.toFixed(2)}`, options: { fontSize: 34, bold: true, color: C.accent3, fontFace: HEAD, breakLine: true } },
  { text: "on unseen listings", options: { fontSize: 14, color: C.background1, breakLine: true } }, { text: " ", options: { fontSize: 10, breakLine: true } },
  { text: `±${T["MAPE_%"].toFixed(1)}%`, options: { fontSize: 34, bold: true, color: C.accent3, fontFace: HEAD, breakLine: true } },
  { text: "average error", options: { fontSize: 14, color: C.background1 } }],
{ x: 10.1, y: 2.3, w: 2.4, h: 2.5, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "hero stats" });
s.addNotes("A property portal wants an automatic fair-price estimate for every listing. This project builds, tunes and explains that model.");

// 2 problem + workflow
s = pres.addSlide({ masterName: "Content", sectionTitle: "Introduction" });
s.addText("Buyers can't tell if an asking price is fair", { placeholder: "title" });
s.addText("A property portal wants a \"Fair Price Estimate\" on every listing: buyers spot over-priced homes, sellers price with confidence, and the portal builds trust.",
  { x: 0.6, y: 1.5, w: 5.4, h: 1.8, fontSize: 17, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: "context" });
s.addText([{ text: "Success criteria", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "Average error under 10%", options: { bullet: true, breakLine: true } }, { text: "Clearly better than a simple linear model", options: { bullet: true, breakLine: true } },
  { text: "Every prediction explainable to a customer", options: { bullet: true } }],
{ x: 0.6, y: 3.5, w: 5.4, h: 2.2, fontSize: 15, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: "criteria" });
[["Clean", "Units, duplicates, wrong price units"], ["Engineer", "8 new features, no target leakage"], ["Compare", "7 models, 5-fold cross-validation"],
  ["Tune", "RandomizedSearchCV on LightGBM"], ["Explain & deploy", "SHAP, saved model, Streamlit app"]].forEach(([h, d], i) => {
  const y = 1.5 + i * 1.05;
  badge(s, 6.9, y + 0.12, i + 1, i === 4 ? C.accent2 : C.text2, "step " + i);
  s.addText([{ text: h, options: { bold: true, fontSize: 17, color: C.text2, breakLine: true } }, { text: d, options: { fontSize: 14, color: C.accent4 } }],
    { x: 7.65, y, w: 5, h: 0.8, valign: "middle", margin: 0, isTextBox: true });
});
s.addNotes("Define what good looks like before modelling: under 10% average error and explainable predictions.");

// 3 data
pres.addSection({ title: "Data" });
s = pres.addSlide({ masterName: "Content", sectionTitle: "Data" });
s.addText("Listing-portal data is messy, so it's fixed before modelling", { placeholder: "title" });
[[String(R.removed_dups), "duplicate listings re-posted under new IDs"], [String(R.rupee_fixed), "prices typed in rupees, not lakhs"], [String(R.removed_bad), "impossible price or area removed"],
  ["\"1,450 sqft\"", "area text parsed to numbers"], ["\"3 BHK\"", "BHK text parsed to integers"], ["12,389", "clean listings, 30 features"]].forEach(([n, l], i) => {
  const col = i % 3, row = Math.floor(i / 3), x = 0.6 + col * 4.1, y = 1.55 + row * 2.0, dark = i === 5;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 3.8, h: 1.7, fill: { color: dark ? C.text2 : C.background2 }, line: { type: "none" }, rectRadius: 0.12, objectName: "clean " + i });
  s.addText(n, { x: x + 0.25, y: y + 0.15, w: 3.3, h: 0.85, fontSize: 34, bold: true, color: dark ? C.accent3 : C.text2, fontFace: HEAD, margin: 0, isTextBox: true });
  s.addText(l, { x: x + 0.25, y: y + 1.0, w: 3.3, h: 0.55, fontSize: 15, color: dark ? C.background1 : C.text1, margin: 0, isTextBox: true });
});
s.addText("Missing values are imputed inside the scikit-learn pipeline, so test data never leaks into training. Synthetic data with real locality names; prices are simulated.",
  { x: 0.6, y: 5.7, w: 12.1, h: 0.8, fontSize: 14, color: C.accent4, margin: 0, isTextBox: true });
s.addNotes("Two interview points: the rupee-vs-lakh unit fix, and imputing inside the pipeline to avoid leakage.");

// 4 EDA: tier drives price
s = pres.addSlide({ masterName: "Content", sectionTitle: "Data" });
s.addText("Same flat, 3× the price: location beats size", { placeholder: "title" });
const wi = R.whatif;
s.addChart(pres.charts.BAR, [{ name: "Price", labels: wi.map(w => w.locality + " (" + w.city.slice(0, 3) + ")"), values: wi.map(w => w.predicted_lakh) }], {
  ...chartBase(), x: 0.6, y: 1.5, w: 7.8, h: 5.2, barDir: "col", chartColors: wi.map(w => w.tier === "Prime" ? "B5482E" : "8A9499"),
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '"₹"0"L"', valAxisMinVal: 0, valAxisLabelFormatCode: '"₹"0"L"', catAxisLabelFontSize: 11,
  title: "Model estimate: identical 2BHK, 1,150 sq ft, 3 years old", objectName: "whatif chart" });
card(s, 8.8, 1.5, 3.9, 5.2, "What the data shows", [
  "Gachibowli ₹87L vs Kompally ₹29L for the same flat",
  "Distance to IT hubs and metro access drive the gap",
  "Area is the top single numeric driver (r ≈ 0.7)",
  "These effects are non-linear, which favours tree models",
], "eda");
s.addNotes("This what-if uses the final model: only the location changes, everything else stays fixed.");

// 5 model comparison
pres.addSection({ title: "Modelling" });
s = pres.addSlide({ masterName: "Content", sectionTitle: "Modelling" });
s.addText("Boosted trees cut the error by 26% versus linear regression", { placeholder: "title" });
const cvr = R.cv.slice().sort((a, b) => a.RMSE_lakh - b.RMSE_lakh);
s.addChart(pres.charts.BAR, [{ name: "RMSE", labels: cvr.map(c => c.model), values: cvr.map(c => +c.RMSE_lakh.toFixed(1)) }], {
  ...chartBase(), x: 0.6, y: 1.5, w: 7.8, h: 5.2, barDir: "bar", catAxisOrientation: "maxMin",
  chartColors: cvr.map((c, i) => i === 0 ? "B5482E" : c.model.startsWith("Baseline") ? "D7CFC4" : "264653"),
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '"₹"0.0"L"', valAxisMinVal: 0, valAxisMaxVal: 60, valAxisLabelFormatCode: "0",
  title: "Cross-validated RMSE in ₹ lakh (5-fold), lower is better", objectName: "cv chart" });
card(s, 8.8, 1.5, 3.9, 5.2, "Why LightGBM wins", [
  "Captures interactions: prime × premium builder, villa × outskirts",
  "Handles threshold effects such as walking distance to metro",
  "XGBoost is a close second; Random Forest trails",
  "Every model is far ahead of the ₹50L baseline",
], "cv", 14);
s.addNotes("Always include a dumb baseline. It proves the model learned something and anchors the error scale.");

// 6 tuning + test
s = pres.addSlide({ masterName: "Content", sectionTitle: "Modelling" });
s.addText("On unseen listings: 7.6% average error, 70% within ±10%", { placeholder: "title" });
kpiRow(s, [[`${T.R2.toFixed(3)}`, "R² on test set"], [`₹${T.RMSE_lakh.toFixed(1)}L`, "RMSE"], [`₹${T.MAE_lakh.toFixed(1)}L`, "MAE, typical error"],
  [`${T["MAPE_%"].toFixed(1)}%`, "MAPE"], [`${T["within_10%"].toFixed(0)}%`, "homes within ±10%"]], 1.55);
const tt = R.test_table;
s.addTable([
  [{ text: "Test set (2,478 listings)", options: { bold: true, color: "FFFFFF", fill: { color: "264653" } } }, ...["RMSE ₹L", "MAE ₹L", "R²", "MAPE %"].map(h => ({ text: h, options: { bold: true, color: "FFFFFF", fill: { color: "264653" }, align: "center" } }))],
  ...tt.map((r, i) => [{ text: r.model, options: { bold: i === 0, fill: { color: i === 0 ? "F3F0EB" : "FFFFFF" } } },
    ...[r.RMSE_lakh, r.MAE_lakh, r.R2, r["MAPE_%"]].map(v => ({ text: v.toFixed(2), options: { align: "center", bold: i === 0, fill: { color: i === 0 ? "F3F0EB" : "FFFFFF" } } }))]),
], { x: 0.6, y: 3.75, w: 7.2, colW: [2.8, 1.1, 1.1, 1.1, 1.1], fontSize: 14, color: "1F2A30", border: { type: "solid", pt: 0.5, color: "D7CFC4" }, rowH: 0.45, fontFace: "Calibri" });
card(s, 8.1, 3.75, 4.6, 2.95, "Tuning: an honest result", [
  "25-combination random search matched the defaults (CV ₹8.4L)",
  "Kept the tuned, more regularised settings: 15 leaves, L2 = 5",
], "tune", 14);
s.addNotes("Being honest that tuning didn't improve the score is a strength in interviews: the defaults were already near-optimal.");

// 7 error analysis
s = pres.addSlide({ masterName: "Content", sectionTitle: "Modelling" });
s.addText("Error is consistent across cities and price bands", { placeholder: "title" });
const band = R.mape_band, cityE = R.mape_city;
s.addChart(pres.charts.BAR, [{ name: "MAPE", labels: [...Object.keys(cityE), ...Object.keys(band)], values: [...Object.values(cityE), ...Object.values(band)] }], {
  ...chartBase(), x: 0.6, y: 1.5, w: 7.8, h: 5.2, barDir: "col",
  chartColors: [...Object.keys(cityE).map(() => "264653"), ...Object.keys(band).map(k => k === "> 1.5Cr" ? "B5482E" : "8A9499")],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.0"%"', valAxisMinVal: 0, valAxisMaxVal: 10, valAxisLabelFormatCode: '0"%"', catAxisLabelFontSize: 11,
  title: "Mean absolute % error: by city (dark) and by price band (grey)", objectName: "error chart" });
card(s, 8.8, 1.5, 3.9, 5.2, "Where to be careful", [
  "All four cities: 7.5–7.8%. No city bias",
  `Luxury homes above ₹1.5 Cr and villas: about 8.5%, because there are fewer examples`,
  "Show a ± range, not a single number, on the portal",
], "err");
s.addNotes("Error analysis by segment shows where the model can be trusted and where to add a wider range.");

// 8 explainability
s = pres.addSlide({ masterName: "Content", sectionTitle: "Modelling" });
s.addText("Locality tier and area explain most of the price", { placeholder: "title" });
const imp = Object.entries(R.importance).slice(0, 8);
s.addChart(pres.charts.BAR, [{ name: "Importance", labels: imp.map(i => i[0].replace(/_/g, " ")), values: imp.map(i => +i[1].toFixed(1)) }], {
  ...chartBase(), x: 0.6, y: 1.5, w: 6.4, h: 5.2, barDir: "bar", catAxisOrientation: "maxMin",
  chartColors: imp.map((i, k) => k < 2 ? "B5482E" : "264653"), showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
  valAxisMinVal: 0, valAxisMaxVal: 30, title: "Permutation importance (RMSE increase in ₹L when shuffled)", objectName: "imp chart" });
s.addImage({ path: path.join(__dirname, "..", "images", "08_shap_summary.png"), x: 7.3, y: 1.7, w: 5.4, h: 3.6, objectName: "shap image",
  altText: "SHAP summary plot: area and locality tier have the largest impact on predicted log price" });
s.addText("SHAP: red = high value. Bigger area and prime tier raise the price; outer tier, distance from IT hubs and age lower it.",
  { x: 7.3, y: 5.5, w: 5.4, h: 0.9, fontSize: 13, color: C.accent4, margin: 0, isTextBox: true });
s.addNotes("Permutation importance is model-agnostic; SHAP explains direction and size per home. Both agree.");

// 9 business use
pres.addSection({ title: "Impact" });
s = pres.addSlide({ masterName: "Content", sectionTitle: "Impact" });
s.addText("Fair Price Checker: 1 in 13 listings is over-priced", { placeholder: "title" });
const v = R.verdict;
s.addChart(pres.charts.DOUGHNUT, [{ name: "Verdict", labels: ["Fair (±15%)", "Over-priced", "Good deal"], values: [v["Fair"], v["Over-priced"], v["Under-priced / good deal"]] }], {
  x: 0.6, y: 1.4, w: 5.6, h: 5.3, holeSize: 58, chartColors: ["264653", "B5482E", "6A994E"], showLegend: true, legendPos: "b",
  legendFontFace: "+mn-lt", legendFontSize: 13, legendColor: "1F2A30", showPercent: true, showValue: false, dataLabelColor: "FFFFFF",
  dataLabelFontSize: 13, dataLabelFontFace: "+mn-lt", dataLabelFontBold: true, showTitle: true, title: "Test listings: asking price vs model estimate",
  titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: "1F2A30", objectName: "verdict chart" });
card(s, 6.6, 1.5, 6.1, 2.4, "Delivered with the model", [
  "predict.py: single listing or batch CSV, with a verdict",
  "app.py: Streamlit app where users pick a city, locality, BHK and area",
], "deliver", 14);
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.6, y: 4.15, w: 6.1, h: 2.55, fill: { color: C.text2 }, line: { type: "none" }, rectRadius: 0.12, objectName: "example card" });
s.addText([{ text: "Example", options: { bold: true, fontSize: 16, color: C.accent3, breakLine: true } },
  { text: "3BHK, 1,650 sq ft, Gachibowli, asking ₹160L", options: { fontSize: 15, color: C.background1, breakLine: true } },
  { text: "Fair estimate ₹110.7L → +44.5% → Over-priced", options: { fontSize: 18, bold: true, color: C.background1 } }],
{ x: 6.85, y: 4.35, w: 5.6, h: 2.15, valign: "middle", margin: 0, isTextBox: true });
s.addNotes("This is how the model becomes a product feature. The example is real output from predict.py.");

// 10 recommendations
s = pres.addSlide({ masterName: "Closing Dark", sectionTitle: "Impact" });
s.addText("Recommendations for the portal", { placeholder: "title" });
[["Launch the Fair Price badge", "Show the estimate with a ±8% range on every listing; flag anything 15%+ above it for review."],
  ["Seller pricing assistant", "Suggest an asking price at listing time to cut the 7.5% over-priced share and speed up sales."],
  ["Collect better luxury data", "Villas and homes above ₹1.5 Cr have the highest error; add plot size and gated-community fields."],
  ["Retrain monthly", "Use listing_month to track market drift; alert if MAPE rises above 10%."]].forEach(([h, d], i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 1.55 + Math.floor(i / 2) * 2.65;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.95, h: 2.4, fill: { color: "335A69" }, line: { type: "none" }, rectRadius: 0.12, objectName: "rec " + i });
  badge(s, x + 0.3, y + 0.3, i + 1, C.accent2, "rec badge " + i);
  s.addText(h, { x: x + 1.05, y: y + 0.28, w: 4.6, h: 0.6, fontSize: 19, bold: true, color: C.background1, valign: "middle", margin: 0, isTextBox: true });
  s.addText(d, { x: x + 0.3, y: y + 1.0, w: 5.35, h: 1.25, fontSize: 15, color: C.accent5, valign: "top", margin: 0, isTextBox: true });
});
s.addNotes("Each recommendation maps to a finding: the accuracy, the verdict split, the luxury error, and drift.");

// 11 skills
s = pres.addSlide({ masterName: "Content", sectionTitle: "Impact" });
s.addText("ML skills shown in this project", { placeholder: "title" });
[["Data prep", "Regex parsing, unit fixes, deduplication"], ["Pipelines", "ColumnTransformer, imputation, one-hot, log target"],
  ["Model selection", "7 models, K-fold CV, baseline"], ["Tuning", "RandomizedSearchCV, regularisation"],
  ["Explainability", "SHAP, permutation importance, error analysis"], ["Deployment", "joblib model, CLI, Streamlit app"]].forEach(([h, d], i) => {
  const col = i % 3, row = Math.floor(i / 3), x = 0.6 + col * 4.1, y = 1.8 + row * 2.2;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 3.8, h: 1.8, fill: { color: C.background2 }, line: { type: "none" }, rectRadius: 0.12, objectName: "skill " + i });
  badge(s, x + 0.25, y + 0.25, i + 1, i % 2 ? C.accent2 : C.text2, "skill badge " + i);
  s.addText(h, { x: x + 0.95, y: y + 0.25, w: 2.7, h: 0.55, fontSize: 18, bold: true, color: C.text2, valign: "middle", margin: 0, isTextBox: true });
  s.addText(d, { x: x + 0.25, y: y + 0.95, w: 3.3, h: 0.7, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true });
});
s.addNotes("Map these to ML job descriptions.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
