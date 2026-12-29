// Builds slides/SkillSpan_Slides.pptx (14 slides, under 15 minutes, speaker notes included).
// Run from the repo root:  NODE_PATH=<folder with pptxgenjs> PPTX_SKILL=<pptx skill dir> node slides/build_slides.js
// Every number comes from results/metrics/*.json (see the report for where each is computed).
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const FIG = (f) => path.join(ROOT, "results", "figures", f);
const OUT = path.join(__dirname, "SkillSpan_Slides.pptx");

const THEME = {
  name: "SkillSpan",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "2B2B2B", lt1: "FFFFFF", dk2: "2B2B2B", lt2: "ECE8DF", // white slides (figures blend in), warm-grey cards and title slides; charcoal text
    accent1: "12808A", // fine-tuned
    accent2: "E0823D", // general LLM
    accent3: "B4495A", // specialist LLM
    accent4: "6B6B6B", // lexical / classical
    accent5: "C9A227", // zero-shot small
    accent6: "2F6FA8",
    hlink: "2B2B2B", folHlink: "2B2B2B",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.title = "Skill Extraction from Job Ads: Fine-Tune a Small Model or Prompt an LLM?";
pres.author = "Emre Karakas";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.background2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.9, fontSize: 40, bold: true,
      color: C.text1, fontFace: THEME.headFontFace, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.1, w: 11.7, h: 2.2, fontSize: 20,
      color: C.text1, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "DARK_LIST",
  background: { color: C.background2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.6, w: 11.7, h: 1.2, fontSize: 36, bold: true,
      color: C.text1, fontFace: THEME.headFontFace, valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "label", type: "body", x: 0.6, y: 0.5, w: 12.1, h: 0.3, fontSize: 13, color: "5E5E5E",
      align: "center", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 2.1, w: 11.7, h: 4.6, fontSize: 20,
      color: C.text1, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.95, fontSize: 30, bold: true,
      color: C.text2, fontFace: THEME.headFontFace, valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "label", type: "body", x: 0.6, y: 0.2, w: 12.1, h: 0.3, fontSize: 13, color: "5E5E5E",
      align: "center", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "Skill extraction: fine-tune or prompt?", options: { x: 0.6, y: 7.0, w: 6, h: 0.3, fontSize: 10, color: "6B6B6B" } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: "6B6B6B", align: "right" },
});

let n = 0;
const card = (s, x, y, w, h, fill = C.background2) =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.12,
    objectName: `card-${++n}` });
const text = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, fontSize: 16, color: C.text1, valign: "top", ...o,
  objectName: o.objectName || `text-${++n}` });
const stat = (s, x, y, w, big, small, color = C.text1) => {
  text(s, big, { x, y, w, h: 0.9, fontSize: 44, bold: true, color, fontFace: THEME.headFontFace });
  text(s, small, { x, y: y + 0.95, w, h: 0.9, fontSize: 14, color: C.text1 });
};
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", titleFontFace: "+mn-lt", catAxisLabelColor: "1C2B36", valAxisLabelColor: "6B6B6B",
  dataLabelColor: "1C2B36", catAxisLabelFontSize: 13, valAxisLabelFontSize: 11, dataLabelFontSize: 12 };

// ---------- 1. title ----------
let s = pres.addSlide({ masterName: "DARK" });
s.addText("Skill Extraction from Job Ads: Fine-Tune a Small Model or Prompt an LLM?", { placeholder: "title" });
s.addText([{ text: "Emre Karakas", options: { bold: true, breakLine: true } },
  { text: "Natural Language Processing project, SkillSpan dataset" }], { placeholder: "body" });
s.addNotes("Hello. My project asks a practical question: if you want to extract skills from job ads, should you fine-tune a small model like BERT on labelled data, or simply prompt a large language model? I compared eight methods on the SkillSpan dataset, from a dictionary to two prompted LLMs, and I will show where each one wins and fails, and what it costs.");

// ---------- 2. problem ----------
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Selected domain", { placeholder: "label" });
s.addText("Which skills does a job ad ask for?", { placeholder: "title" });
text(s, [
  { text: "Why it matters", options: { bold: true, color: C.text2, fontSize: 18, breakLine: true } },
  { text: "Job matching, career advice, curriculum design and labour-market statistics (e.g. the EU ESCO taxonomy) need skills as data, not free text.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Two ways to do it today", options: { bold: true, color: C.text2, fontSize: 18, breakLine: true } },
  { text: "Fine-tune a small encoder on a few thousand labelled sentences", options: { bullet: true, breakLine: true } },
  { text: "Prompt an LLM with instructions and a few examples: no training data", options: { bullet: true } },
], { x: 0.6, y: 1.5, w: 5.6, h: 4.8, paraSpaceAfter: 6 });
card(s, 6.7, 1.5, 6.0, 2.3);
text(s, "SKILL: something a person can do", { x: 7.0, y: 1.7, w: 5.4, h: 0.4, bold: true, color: C.text1 });
text(s, [{ text: "You like to " }, { text: "solve technical challenges independently", options: { bold: true, color: C.text1, underline: { style: "sng" } } }],
  { x: 7.0, y: 2.2, w: 5.4, h: 1.3, fontSize: 20, fontFace: THEME.headFontFace });
card(s, 6.7, 4.0, 6.0, 2.3);
text(s, "KNOWLEDGE: something a person knows", { x: 7.0, y: 4.2, w: 5.4, h: 0.4, bold: true, color: C.text1 });
text(s, [{ text: "… a super user of the MS office tools, especially " }, { text: "Excel", options: { bold: true, color: C.text1, underline: { style: "sng" } } }],
  { x: 7.0, y: 4.7, w: 5.4, h: 1.3, fontSize: 20, fontFace: THEME.headFontFace });
s.addNotes("Companies and public employment services want structured lists of skills from job ads, for matching people to jobs or for statistics. The task has two span types. A SKILL is something you can do, like 'solve technical challenges independently'. A KNOWLEDGE span is something you know, like Excel. The research questions: does a fine-tuned encoder beat a prompted LLM, how much labelled data does it need, does domain pretraining help, and what errors and costs does each approach have.");

// ---------- 3. dataset ----------
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Dataset", { placeholder: "label" });
s.addText("SkillSpan: expert-annotated English job ads", { placeholder: "title" });
stat(s, 0.6, 1.6, 3.6, "263", "job ads, official train / validation / test split (140 / 58 / 65)");
stat(s, 4.7, 1.6, 3.6, "11,543", "sentences with 9,387 SKILL and KNOWLEDGE spans");
stat(s, 8.8, 1.6, 3.9, "~70%", "of sentences contain no span: company, benefits, how to apply");
card(s, 0.6, 4.1, 12.1, 2.1);
text(s, "Three things to know", { x: 0.9, y: 4.3, w: 11.5, h: 0.4, bold: true, color: C.text2, fontSize: 18 });
text(s, [
  { text: "Most sentences have nothing to extract: a good method must also learn when to tag nothing", options: { bullet: true, breakLine: true } },
  { text: "Skills are long, knowledge is short: SKILL spans average 4.5 words, KNOWLEDGE 1.9, so skill boundaries are much harder", options: { bullet: true, breakLine: true } },
  { text: "Two label layers (skill, knowledge) merged into one; where they overlap, the longer span is kept", options: { bullet: true } },
], { x: 0.9, y: 4.8, w: 11.5, h: 1.7, paraSpaceAfter: 6 });
s.addNotes("SkillSpan has 263 job ads from two sources, tech ads from StackOverflow and an in-house collection of varied ads, labelled by domain experts. I use the official splits. Two things make the task hard. First, about 70 percent of sentences have no span at all, so a method also has to learn when to tag nothing. Second, skills are long phrases, 4.5 words on average, while knowledge spans are mostly one word like Python. The data stores skills and knowledge as two separate label layers, and I merged them into one.");

// ---------- 4. task ----------
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("NLP task addressed", { placeholder: "label" });
s.addText("Sequence labelling: one tag for every word", { placeholder: "title" });
const words = [["Experience", 1.45, "O"], ["in", 0.6, "O"], ["working", 1.3, "B-SKILL"], ["on", 1.05, "I-SKILL"], ["a", 1.05, "I-SKILL"],
  ["cloud-based", 1.55, "I-SKILL"], ["application", 1.5, "I-SKILL"], ["running", 1.15, "O"], ["on", 0.6, "O"], ["Docker", 1.25, "B-KNOW"]];
let wx = 0.6;
words.forEach(([word, w, tag]) => {
  const skill = tag.endsWith("SKILL"), know = tag.endsWith("KNOW");
  text(s, word, { x: wx, y: 1.75, w, h: 0.45, align: "center", valign: "middle", fontSize: 18, bold: skill || know, fontFace: THEME.headFontFace });
  s.addText(tag, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08, x: wx, y: 2.3, w, h: 0.5, margin: 0, align: "center", valign: "middle",
    fontSize: 14, bold: skill || know, color: skill ? C.background1 : C.text1, fill: { color: skill ? C.text1 : know ? C.background1 : C.background2 },
    line: { color: skill || know ? C.text1 : C.background2, width: 1.5 }, objectName: `tag-${++n}` });
  wx += w + 0.065;
});
text(s, "A real training sentence. Result: one SKILL span (5 words) and one KNOWLEDGE span (1 word).",
  { x: 0.6, y: 3.0, w: 12.1, h: 0.35, fontSize: 14, color: "5E5E5E", align: "center" });
[["B", "begins a span", "B-SKILL or B-KNOW: the first word of a skill or a knowledge span"],
 ["I", "continues it", "I-SKILL or I-KNOW: every following word of the same span"],
 ["O", "outside", "The word belongs to no span, like most words in a job ad"]].forEach(([t, h, b], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 3.7, 3.9, 1.75);
  text(s, [{ text: t, options: { fontSize: 26, bold: true, fontFace: THEME.headFontFace } }, { text: `   ${h}`, options: { fontSize: 18, bold: true } }],
    { x: x + 0.3, y: 3.85, w: 3.3, h: 0.55, valign: "middle" });
  text(s, b, { x: x + 0.3, y: 4.5, w: 3.3, h: 0.85, fontSize: 15 });
});
text(s, [
  { text: "BERT, JobBERT and the CRF predict these tags directly", options: { bullet: true, breakLine: true } },
  { text: "The LLMs return the spans as text, which is mapped back to the same tags, so every method is scored the same way", options: { bullet: true } },
], { x: 0.6, y: 5.75, w: 12.1, h: 0.9, paraSpaceAfter: 6 });
s.addNotes("The NLP task is span extraction, solved as sequence labelling: every word gets one tag. This is a real sentence from the training set. B marks the first word of a span, I the words that continue it, and O everything outside. So \"working on a cloud-based application\" is one skill, something you do, and \"Docker\" is knowledge, something you know. BERT, JobBERT and the CRF predict these tags directly. The LLMs give back the text of the spans, and I map it to the same tags, so all methods are scored in the same way.");

// ---------- 5. evaluation ----------
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("NLP task addressed", { placeholder: "label" });
s.addText("Strict span F1, tested for significance over job ads", { placeholder: "title" });
const evalCards = [
  ["Strict F1 (main)", "A span counts only if start, end and type all match. Fits the use: a span is mapped to a taxonomy entry, and it is the metric of the SkillSpan paper."],
  ["Partial F1", "A span counts if it overlaps a gold span of the same type. Shows how much of the gap is only about boundaries."],
  ["Paired bootstrap", "Resample the 65 test ads 1,000 times, recompute both methods' F1: 95% confidence intervals and p-values. Ads, not sentences, because sentences of one ad are not independent."],
  ["No test tuning", "Learning rates, epochs, prompts and few-shot strategy were chosen on validation; the test set was used once per final method."],
];
evalCards.forEach(([h, b], i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 1.55 + Math.floor(i / 2) * 2.65;
  card(s, x, y, 5.95, 2.45);
  text(s, h, { x: x + 0.3, y: y + 0.25, w: 5.35, h: 0.45, bold: true, color: C.text1, fontSize: 20 });
  text(s, b, { x: x + 0.3, y: y + 0.85, w: 5.35, h: 1.5 });
});
s.addNotes("My main metric is strict span F1: a predicted span is correct only if both boundaries and the type are exactly right. I also report partial F1, where any overlap of the right type counts, to see how much of a gap is only about boundaries. To check whether differences are real, I use a paired bootstrap over job ads: I resample the 65 test ads a thousand times. I resample ads and not sentences because sentences of the same ad are related. All choices were made on validation; the test set was used once.");

// ---------- 6. methods ----------
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Experiments", { placeholder: "label" });
s.addText("The method ladder: from a word list to a 4.5B LLM", { placeholder: "title" });
const ladder = [
  ["Dictionary", "spans seen in training", "lexical", C.accent4],
  ["CRF", "hand-made word features", "classical", C.accent4],
  ["BERT", "fine-tuned, 108M", "fine-tuned", C.accent1],
  ["JobBERT", "BERT + 3.2M job-ad sentences", "fine-tuned", C.accent1],
  ["GLiNER2.5", "label names only, 194M", "zero-shot", C.accent5],
  ["Qwen3-4B", "0 and 10 examples", "general LLM", C.accent2],
  ["NuExtract3", "extraction LLM, 10 ex.", "specialist LLM", C.accent3],
];
ladder.forEach(([name, desc, kind, col], i) => {
  const x = 0.6 + i * 1.75, h = 1.5 + i * 0.42, y = 6.55 - h;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 1.6, h, fill: { color: col }, line: { color: col }, rectRadius: 0.1,
    objectName: `step-${name}` });
  text(s, name, { x: x + 0.1, y: y + 0.15, w: 1.4, h: 0.45, bold: true, color: C.background1, fontSize: 16 });
  text(s, desc, { x: x + 0.1, y: y + 0.6, w: 1.4, h: 0.85, color: C.background1, fontSize: 12 });
  text(s, kind, { x: x + 0.1, y: 6.55 - 0.45, w: 1.4, h: 0.35, color: C.background1, fontSize: 11, italic: true });
});
text(s, "LLMs: the prompt defines both types with examples; the 10 examples are the training sentences most similar to the input (MiniLM embeddings); output is JSON, mapped back to the words by exact match. vLLM on one L4 GPU, temperature 0.",
  { x: 0.6, y: 1.5, w: 6.2, h: 1.6, fontSize: 14 });
s.addNotes("I followed the course ladder from simplest to strongest. A dictionary of spans seen in training, and a CRF with classic word features. Then BERT and JobBERT, which is the same model further pretrained on job ads, both fine-tuned as token classifiers. GLiNER is a small zero-shot model that only gets label names. Finally two LLMs: Qwen3-4B, a general model, with zero or ten examples, and NuExtract3, which is specialised for extraction. The ten examples are the training sentences most similar to the input. The LLMs answer in JSON, and I map their strings back to the words.");

// ---------- 7. main results ----------
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Experiments", { placeholder: "label" });
s.addText("Fine-tuned JobBERT wins: .590 vs .511 for the best LLM", { placeholder: "title" });
const methods = ["GLiNER2.5", "Dictionary", "CRF", "Qwen3-4B 0-shot", "NuExtract3 10-shot", "Qwen3-4B 10-shot", "BERT", "JobBERT"];
const f1 = [0.167, 0.184, 0.381, 0.406, 0.499, 0.511, 0.561, 0.590];
const barCols = [HEX.accent5, HEX.accent4, HEX.accent4, HEX.accent2, HEX.accent3, HEX.accent2, HEX.accent1, HEX.accent1];
const lab = (v) => v.toFixed(3).slice(1); // ".590": written into the labels, so no locale decimal comma
s.addChart(pres.charts.BAR, [{ name: "Test strict F1", labels: methods.map((m, i) => `${m}   ${lab(f1[i])}`), values: f1 }], {
  x: 0.5, y: 1.4, w: 7.6, h: 5.4, barDir: "bar", chartColors: barCols, showValue: false, valAxisMinVal: 0, valAxisMaxVal: 0.7, valAxisHidden: true, valGridLine: { style: "none" },
  catGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 45, ...chartText, objectName: "chart-main",
  altText: "Test strict F1 by method: JobBERT .590, BERT .561, Qwen3-4B 10-shot .511, NuExtract3 10-shot .499, Qwen3-4B 0-shot .406, CRF .381, Dictionary .184, GLiNER2.5 .167",
});
card(s, 8.5, 1.5, 4.2, 5.2);
text(s, [
  { text: "+.078", options: { bold: true, fontSize: 32, color: C.text1, fontFace: THEME.headFontFace, breakLine: true } },
  { text: "JobBERT over 10-shot Qwen, 95% CI [.052, .107], p < .002", options: { breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Holds for both types and under partial F1 (.780 vs .662)", options: { bullet: true, breakLine: true } },
  { text: "10 examples add +.105 to Qwen; 0-shot ties the CRF", options: { bullet: true, breakLine: true } },
  { text: "Specialist NuExtract3 ties general Qwen (p = .37)", options: { bullet: true, breakLine: true } },
  { text: "In line with the SkillSpan paper: JobBERT .597 on its larger test set", options: { bullet: true } },
], { x: 8.8, y: 1.75, w: 3.6, h: 4.8, fontSize: 15, paraSpaceAfter: 6 });
s.addNotes("These are the test results. The two fine-tuned encoders are best: JobBERT .590 and BERT .561. The best LLM, Qwen with ten examples, reaches .511. JobBERT's lead of 7.8 points is significant, and it holds for both span types and also under partial matching, so it is not only about boundaries. Examples matter a lot for the LLM: they add more than ten points, and without them Qwen is only as good as the CRF. Surprisingly, the extraction specialist NuExtract does not beat the general Qwen. GLiNER is last: SkillSpan's long skills are far from the named-entity spans it was built for. Is .59 low? The original paper reports about .60 for the same model, on a slightly larger test set, so this is the normal level for a strict metric on this task.");

// ---------- 8. prompting ----------
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Experiments", { placeholder: "label" });
s.addText("For the LLM, which examples matter more than how many", { placeholder: "title" });
const pl = ["0 examples", "5 random", "10 random", "5 similar", "10 similar", "10 nearest"];
const pv = [0.385, 0.390, 0.409, 0.442, 0.448, 0.465];
s.addChart(pres.charts.BAR, [{ name: "Validation strict F1", labels: pl.map((l, i) => `${l}\n${lab(pv[i])}`), values: pv }], {
  x: 0.5, y: 1.4, w: 7.8, h: 5.3, barDir: "col", chartColors: [HEX.accent4, "F2B98A", "F2B98A", HEX.accent2, HEX.accent2, HEX.dk2],
  showValue: false, valAxisMinVal: 0.3, valAxisMaxVal: 0.5,
  valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 40,
  ...chartText, objectName: "chart-prompt",
  altText: "Qwen3-4B validation strict F1: 0 examples .385, 5 random .390, 10 random .409, 5 similar .442, 10 similar .448, 10 nearest .465",
});
card(s, 8.7, 1.5, 4.0, 5.2);
text(s, [
  { text: "Qwen3-4B on validation", options: { bold: true, color: C.text2, fontSize: 18, breakLine: true } },
  { text: "Random examples barely help; similar ones help a lot", options: { bullet: true, breakLine: true } },
  { text: "Nearest: the 10 most similar training sentences, with or without spans. Better than similar (p < .002)", options: { bullet: true, breakLine: true } },
  { text: "Chosen before touching the test set", options: { bullet: true } },
], { x: 9.0, y: 1.75, w: 3.4, h: 4.8, fontSize: 15, paraSpaceAfter: 8 });
s.addNotes("How did I set up the LLM? On validation I compared zero, five and ten examples, chosen randomly or by similarity. Random examples hardly help. Similar examples help a lot: the model copies the annotation style of sentences like the input. The best was 'nearest', the ten most similar training sentences whatever their labels, which also teaches the model when to answer nothing. I fixed this setting before running anything on test.");

// ---------- 9. learning curve ----------
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Experiments", { placeholder: "label" });
s.addText("JobBERT passes the LLM after 1–2k labelled sentences", { placeholder: "title" });
s.addImage({ path: FIG("learning_curve.png"), x: 0.5, y: 1.4, w: 7.9, h: 7.9 * 600 / 975, objectName: "fig-curve",
  altText: "Learning curve: test strict F1 of BERT and JobBERT against training sentences, with the LLMs as horizontal lines" });
stat(s, 8.9, 1.5, 3.8, "1–2k", "sentences (about 30–60 ads) for JobBERT to pass 10-shot Qwen; BERT needs all 4,800");
stat(s, 8.9, 3.4, 3.8, "500", "sentences already beat zero-shot Qwen");
stat(s, 8.9, 5.1, 3.8, "+.07", "JobBERT over BERT at 500 sentences, +.03 with all data");
s.addNotes("This answers the data question. I trained BERT and JobBERT on subsets from 100 to 4,800 sentences, three seeds for the small sizes. The dashed lines are the LLMs. JobBERT passes the ten-shot LLM somewhere between 1,000 and 2,000 sentences, roughly 30 to 60 job ads. Plain BERT needs the full training set. And domain pretraining helps most when data is scarce: JobBERT is seven points ahead at 500 sentences but only three with all data. So with no labelled data, start with an LLM; with a few thousand sentences, fine-tune.");

// ---------- 10. errors ----------
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Analysis of the results", { placeholder: "label" });
s.addText("The LLMs' main error: spans where there are none", { placeholder: "title" });
const cats = ["correct", "boundary", "wrong type", "spurious", "missed"];
s.addChart(pres.charts.BAR, [
  { name: "JobBERT", labels: cats, values: [1404, 554, 156, 399, 202] },
  { name: "Qwen3-4B 10-shot", labels: cats, values: [1348, 464, 174, 1038, 256] },
  { name: "NuExtract3 10-shot", labels: cats, values: [1423, 496, 241, 1295, 164] },
], {
  x: 0.5, y: 1.4, w: 7.9, h: 5.4, barDir: "col", barGrouping: "clustered", chartColors: [HEX.accent1, HEX.accent2, HEX.accent3],
  showValue: false, valGridLine: { color: "E1E6E8", size: 0.5 }, catGridLine: { style: "none" }, showLegend: true,
  legendPos: "t", legendFontSize: 13, ...chartText, objectName: "chart-errors",
  altText: "Error categories on test. Spurious spans: JobBERT 399, Qwen 1038, NuExtract 1295. Correct: 1404, 1348, 1423.",
});
card(s, 8.7, 1.5, 4.0, 5.2);
text(s, [
  { text: "2.6–3.2×", options: { bold: true, fontSize: 32, color: C.text1, fontFace: THEME.headFontFace, breakLine: true } },
  { text: "more spurious spans than JobBERT, with as many correct ones", options: { breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Of 2,595 sentences with no gold span, JobBERT tags 125, Qwen 408, NuExtract 485", options: { bullet: true, breakLine: true } },
  { text: "All methods lose on long skills: JobBERT .641 on 1-word spans, .515 on 4+", options: { bullet: true } },
], { x: 9.0, y: 1.75, w: 3.4, h: 4.8, fontSize: 15, paraSpaceAfter: 6 });
s.addNotes("Where do the LLMs lose? Not on finding skills: they find as many correct spans as JobBERT. They lose on precision. They produce three times as many spurious spans, spans where the annotators marked nothing. Of the 2,595 test sentences without any skill, Qwen tags something in 408 and NuExtract in 485, JobBERT in 125. Boundaries are a shared problem: every method gets worse on long skill spans.");

// ---------- 11. qualitative ----------
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Analysis of the results", { placeholder: "label" });
s.addText("Reading the errors: who the sentence is about", { placeholder: "title" });
const qual = [
  ["Company, not candidate", C.text1, [{ text: "Our product needs to " }, { text: "handle information at massive scale", options: { bold: true, color: C.text1 } }, { text: " …" }],
    "The LLM tags a skill: the phrase looks like one, but the subject is the product. The prompt never said to ignore such sentences."],
  ["Debatable boundaries", C.text1, [{ text: "You like to " }, { text: "solve technical challenges", options: { bold: true, color: C.text1 } }, { text: " independently" }],
    "Gold includes \"independently\", the LLM stops before it: wrong under strict F1, right under partial."],
  ["Inconsistent gold", C.text1, [{ text: "Assertive", options: { bold: true, color: C.text1 } }, { text: " and pro-active  ·  an " }, { text: "outgoing", options: { bold: true, color: C.text1 } }, { text: " & fun personality" }],
    "\"Assertive\" is a gold SKILL, \"outgoing\" is not labelled. Some errors are annotation noise."],
];
qual.forEach(([h, col, ex, why], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.55, 3.9, 4.3);
  text(s, h, { x: x + 0.3, y: 1.8, w: 3.3, h: 0.45, bold: true, color: col, fontSize: 19 });
  text(s, ex, { x: x + 0.3, y: 2.45, w: 3.3, h: 1.5, fontSize: 18, fontFace: THEME.headFontFace });
  text(s, why, { x: x + 0.3, y: 4.0, w: 3.3, h: 1.7, fontSize: 15 });
});
s.addNotes("I read twelve test sentences in detail. Three patterns stand out. First, the LLM tags skill-like phrases in sentences about the company: here the product needs to handle information at scale, not the candidate. My prompt did not state that rule, which is a limitation I discuss later. Second, boundaries are often debatable: is 'independently' part of the skill? Third, the gold labels are not always consistent: 'assertive' is a skill in one ad, 'outgoing' is unlabelled in another. So part of every method's error is annotation noise.");

// ---------- 12. explainability ----------
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Analysis of the results", { placeholder: "label" });
s.addText("Integrated Gradients: JobBERT reads context both ways", { placeholder: "title" });
s.addImage({ path: FIG("ig_1.png"), x: 0.5, y: 1.4, w: 4.6, h: 4.6 * 480 / 802, objectName: "fig-ig1",
  altText: "Integrated Gradients for B-SKILL at 'solve': 'to' +3.4, 'solve' +2.7, 'technical' +1.1" });
s.addImage({ path: FIG("ig_5.png"), x: 5.3, y: 1.4, w: 7.5, h: 7.5 * 480 / 1710, objectName: "fig-ig5",
  altText: "Integrated Gradients for B-SKILL at 'outgoing': 'outgoing' +4.9, 'you' +2.2, 'fun' -1.6" });
card(s, 5.3, 3.75, 7.4, 2.4);
text(s, [
  { text: "\"to\" + verb starts a skill: \"to\" (+3.4) outweighs \"solve\" itself (+2.7)", options: { bullet: true, breakLine: true } },
  { text: "Words on the right count too (\"technical\"): bidirectional encoder", options: { bullet: true, breakLine: true } },
  { text: "\"you\" pushes towards a label (+2.2), but \"We\" never pushes against one (0.00)", options: { bullet: true, breakLine: true } },
  { text: "\"outgoing\" is tagged for the same reasons as gold \"Assertive\"", options: { bullet: true } },
], { x: 5.6, y: 3.95, w: 6.9, h: 2.6, fontSize: 15, paraSpaceAfter: 6 });
text(s, "Red: towards the label, blue: against. [PAD] baseline, completeness error under 5%. Five hand-picked examples: illustrations, not proof.",
  { x: 0.5, y: 4.4, w: 4.6, h: 2.2, fontSize: 13, color: "5E5E5E" });
s.addNotes("To see why JobBERT decides, I used Integrated Gradients on five sentences. Each bar is a word's contribution to the label score. For 'solve', the strongest evidence is the word before it, 'to': the model learned that 'to' plus a verb often starts a skill, and it also uses words to the right, which a bidirectional encoder can do. In other sentences 'you' pushes towards a label, but 'we' never pushes against one, so the model also has a mild version of the LLMs' company-sentence problem. And 'outgoing' is tagged for the same reasons as the gold skill 'assertive'. These are five chosen examples, so they illustrate rather than prove.");

// ---------- 13. speed and cost ----------
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Analysis of the results", { placeholder: "label" });
s.addText("87 times faster and cheaper on the same GPU", { placeholder: "title" });
const cost = [
  ["JobBERT", "685", "1.3 min", "€0.007", C.text1],
  ["Qwen3-4B 10-shot", "7.9", "116 min", "€0.60", C.text1],
  ["NuExtract3 10-shot", "6.6", "139 min", "€0.72", C.text1],
];
const heads = ["", "sentences / s", "per 1,000 ads", "cost / 1,000 ads"];
heads.forEach((h, j) => text(s, h, { x: 0.6 + (j === 0 ? 0 : 3.4 + (j - 1) * 3.1), y: 1.6, w: 3.0, h: 0.4, fontSize: 14, color: "5E5E5E", bold: true }));
cost.forEach(([m, sps, mins, eur, col], i) => {
  const y = 2.15 + i * 1.35;
  card(s, 0.6, y, 12.1, 1.15);
  text(s, m, { x: 0.9, y: y + 0.32, w: 3.0, h: 0.5, bold: true, color: col, fontSize: 20 });
  [sps, mins, eur].forEach((v, j) => text(s, v, { x: 4.0 + j * 3.1, y: y + 0.18, w: 3.0, h: 0.8, fontSize: 30, bold: true,
    color: col, fontFace: THEME.headFontFace }));
});
text(s, "One NVIDIA L4, same 500 test sentences, after warm-up. 54.9 sentences per ad. Cost from Colab compute units: 2.73 per hour, €11.38 per 100 units (Dec 2026). Ten examples make Qwen's prompt long: 3.8 times slower than 0-shot.",
  { x: 0.6, y: 6.25, w: 12.1, h: 0.6, fontSize: 13, color: "5E5E5E" });
s.addNotes("Speed and cost on the same GPU. JobBERT processes 685 sentences per second, the ten-shot LLMs fewer than eight. For a thousand job ads that is about a minute against two hours. In money the amounts are small, less than one cent against 60 to 72 cents per thousand ads, but the difference grows with volume. On the same GPU, 87 times faster also means 87 times cheaper. The examples that make the LLM accurate also make it slow, because they make every prompt long.");

// ---------- 14. conclusions ----------
s = pres.addSlide({ masterName: "DARK_LIST" });
s.addText("Conclusions", { placeholder: "label" });
s.addText("With a few thousand labelled sentences, fine-tune", { placeholder: "title" });
s.addText([
  ...[["RQ1", "JobBERT beats every prompted LLM, for both types, strict and partial"],
      ["RQ2", "The LLM is the better start with no data; JobBERT passes it after 1–2k sentences"],
      ["RQ3", "Domain pretraining helps, most with little data"],
      ["RQ4", "LLMs over-extract in company sentences; all struggle with long skill boundaries; encoders are 87× cheaper"]]
    .flatMap(([q, a]) => [{ text: `${q}   `, options: { bold: true, color: C.text1, bullet: true } }, { text: a, options: { breakLine: true } }]),
  { text: "Future work   ", options: { bold: true, color: C.text1, bullet: true } },
  { text: "state the annotation rule in the prompt; add a CRF layer to JobBERT; then link the extracted skills to ESCO" },
], { placeholder: "body", paraSpaceAfter: 14 });
s.addNotes("To conclude. With a few thousand labelled sentences, fine-tune a small encoder: JobBERT beats every prompted LLM and is far faster and cheaper. With no labelled data, a prompted LLM with well-chosen examples is the better start. Domain pretraining helps most when data is scarce. The LLMs fail mainly by tagging skills in sentences about the company, and every method struggles with the boundaries of long skills. The main limitation is my prompt, which did not state the annotation rule; testing that on validation is the first future step. After that, I would add a CRF layer to JobBERT, and link the extracted skills to ESCO, so that different spellings count as the same skill. Thank you, I am happy to take questions.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (process.env.PPTX_SKILL) {
    const { applyTheme } = require(path.join(process.env.PPTX_SKILL, "scripts", "apply_theme.js"));
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})();
