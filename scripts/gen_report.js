/* AEGIS Research Report — v2.5 planning (research phase, no behavior change)
 * Built per docx skill: R1 cover recipe (DM-1 Deep Cyan), 3-section numbering,
 * TOC field + refresh hint, horizontal-only tables, Profile A English fonts.
 */
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  ImageRun, PageBreak, Header, Footer, PageNumber, NumberFormat,
  AlignmentType, HeadingLevel, WidthType, BorderStyle, ShadingType,
  TabStopType, TabStopPosition, LevelFormat, TableOfContents,
  SectionType, TableLayoutType,
} = require("docx");
const fs = require("fs");

/* ── Palette: DM-1 Deep Cyan (AI / tech) ─────────────────────────── */
const P = {
  bg: "162235", accent: "37DCF2", accentDark: "1B6B7A", primary: "162235",
  cover: { titleColor: "FFFFFF", subtitleColor: "B0B8C0", metaColor: "90989F", footerColor: "687078" },
  table: { headerBg: "1B6B7A", headerText: "FFFFFF", innerLine: "C8DDE2", surface: "EDF3F5" },
  body: "000000", secondary: "666666",
};

const NB = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: NB, bottom: NB, left: NB, right: NB };
const allNoBorders = { top: NB, bottom: NB, left: NB, right: NB, insideHorizontal: NB, insideVertical: NB };

const FONT = { ascii: "Times New Roman", eastAsia: "SimSun" };
const HFONT = { ascii: "Times New Roman", eastAsia: "SimHei" };

/* ── Cover helpers (from design-system.md) ───────────────────────── */
function splitTitleLines(title, charsPerLine) {
  if (title.length <= charsPerLine) return [title];
  const breakAfter = new Set([..."\uFF0C\u3002\u3001\uFF1B\uFF1A\uFF01\uFF1F", ..."\u7684\u4E0E\u548C\u53CA\u4E4B\u5728\u4E8E\u4E3A", ..."-_\u2014\u2013\u00B7/", ..." \t"]);
  const lines = [];
  let remaining = title;
  while (remaining.length > charsPerLine) {
    let breakAt = -1;
    for (let i = charsPerLine; i >= Math.floor(charsPerLine * 0.6); i--) {
      if (i < remaining.length && breakAfter.has(remaining[i - 1])) { breakAt = i; break; }
    }
    if (breakAt === -1) {
      const limit = Math.min(remaining.length, Math.ceil(charsPerLine * 1.3));
      for (let i = charsPerLine + 1; i < limit; i++) {
        if (breakAfter.has(remaining[i - 1])) { breakAt = i; break; }
      }
    }
    if (breakAt === -1) breakAt = charsPerLine;
    lines.push(remaining.slice(0, breakAt).trim());
    remaining = remaining.slice(breakAt).trim();
  }
  if (remaining) lines.push(remaining);
  if (lines.length > 1 && lines[lines.length - 1].length <= 2) {
    const last = lines.pop();
    lines[lines.length - 1] += last;
  }
  return lines;
}

function calcTitleLayout(title, maxWidthTwips, preferredPt = 40, minPt = 24) {
  const charsPerLine = (pt) => Math.floor(maxWidthTwips / (pt * 20));
  let titlePt = preferredPt, lines;
  while (titlePt >= minPt) {
    const cpl = charsPerLine(titlePt);
    if (cpl < 2) { titlePt -= 2; continue; }
    lines = splitTitleLines(title, cpl);
    if (lines.length <= 3) break;
    titlePt -= 2;
  }
  if (!lines || lines.length > 3) {
    lines = splitTitleLines(title, charsPerLine(minPt));
    titlePt = minPt;
  }
  return { titlePt, titleLines: lines };
}

function calcCoverSpacing(params) {
  const { titleLineCount = 1, titlePt = 36, hasSubtitle = false, hasEnglishLabel = false,
          metaLineCount = 0, fixedHeight = 800, pageHeight = 16838,
          marginTop = 0, marginBottom = 0 } = params;
  const SAFETY = 1200;
  const usableHeight = pageHeight - marginTop - marginBottom - SAFETY;
  const titleHeight = titleLineCount * (titlePt * 23 + 200);
  const subtitleHeight = hasSubtitle ? (12 * 23 + 600) : 0;
  const englishLabelHeight = hasEnglishLabel ? (9 * 23 + 600) : 0;
  const metaHeight = metaLineCount * (10 * 23 + 100);
  const implicitParaHeight = 3 * 300;
  const contentHeight = titleHeight + subtitleHeight + englishLabelHeight + metaHeight + fixedHeight + implicitParaHeight;
  const safeRemaining = Math.max(usableHeight - contentHeight, 400);
  const FOOTER_MIN = 800;
  const rawTop = Math.floor(safeRemaining * 0.45);
  const rawBottom = Math.floor(safeRemaining * 0.45);
  const bottomSpacing = Math.max(rawBottom, FOOTER_MIN);
  const topSpacing = Math.max(rawTop - Math.max(0, FOOTER_MIN - rawBottom), 400);
  const midSpacing = Math.max(safeRemaining - topSpacing - bottomSpacing, 0);
  return { topSpacing, midSpacing, bottomSpacing };
}

/* ── Recipe R1: Pure Paragraph Cover (left-aligned, dark bg) ─────── */
function buildCoverR1(config) {
  const C = config.palette;
  const padL = 1200, padR = 800;
  const availableWidth = 11906 - padL - padR - 300;
  const { titlePt, titleLines } = calcTitleLayout(config.title, availableWidth, 40, 24);
  const titleSize = titlePt * 2;
  const spacing = calcCoverSpacing({
    titleLineCount: titleLines.length, titlePt,
    hasSubtitle: !!config.subtitle, hasEnglishLabel: !!config.englishLabel,
    metaLineCount: (config.metaLines || []).length, fixedHeight: 400,
  });
  const accentLeft = { style: BorderStyle.SINGLE, size: 8, color: C.accent, space: 12 };
  const children = [];
  children.push(new Paragraph({ spacing: { before: spacing.topSpacing } }));
  if (config.englishLabel) {
    children.push(new Paragraph({
      indent: { left: padL, right: padR }, spacing: { after: 500 },
      border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: C.accent, space: 8 } },
      children: [new TextRun({ text: config.englishLabel.split("").join("  "), size: 18,
        color: C.accent, font: { ascii: "Calibri", eastAsia: "SimHei" }, characterSpacing: 40 })],
    }));
  }
  for (let i = 0; i < titleLines.length; i++) {
    children.push(new Paragraph({
      indent: { left: padL },
      spacing: { after: i < titleLines.length - 1 ? 100 : 300, line: Math.ceil(titlePt * 23), lineRule: "atLeast" },
      children: [new TextRun({ text: titleLines[i], size: titleSize, bold: true,
        color: C.cover.titleColor, font: { eastAsia: "SimHei", ascii: "Arial" } })],
    }));
  }
  if (config.subtitle) {
    children.push(new Paragraph({
      indent: { left: padL, right: padR }, spacing: { after: 800 },
      children: [new TextRun({ text: config.subtitle, size: 24, color: C.cover.subtitleColor,
        font: { eastAsia: "Microsoft YaHei", ascii: "Arial" } })],
    }));
  }
  for (const line of (config.metaLines || [])) {
    children.push(new Paragraph({
      indent: { left: padL + 200 }, spacing: { after: 80 },
      border: { left: accentLeft },
      children: [new TextRun({ text: line, size: 24, color: C.cover.metaColor,
        font: { eastAsia: "Microsoft YaHei", ascii: "Arial" } })],
    }));
  }
  children.push(new Paragraph({ spacing: { before: spacing.bottomSpacing } }));
  children.push(new Paragraph({
    indent: { left: padL, right: padR },
    border: { top: { style: BorderStyle.SINGLE, size: 2, color: C.accent, space: 8 } },
    spacing: { before: 200 },
    children: [
      new TextRun({ text: config.footerLeft || "", size: 16, color: C.cover.footerColor, font: { ascii: "Arial" } }),
      new TextRun({ text: "                                        " }),
      new TextRun({ text: config.footerRight || "", size: 16, color: C.cover.footerColor, font: { ascii: "Arial" } }),
    ],
  }));
  return [new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    layout: TableLayoutType.FIXED,
    borders: allNoBorders,
    rows: [new TableRow({
      height: { value: 16838, rule: "exact" },
      children: [new TableCell({
        shading: { type: ShadingType.CLEAR, fill: C.bg }, borders: noBorders, verticalAlign: "top",
        children,
      })],
    })],
  })];
}

/* ── Body component builders ─────────────────────────────────────── */
function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1, spacing: { before: 360, after: 160, line: 380, lineRule: "atLeast" },
    children: [new TextRun({ text, bold: true, size: 32, color: P.primary, font: HFONT })],
  });
}
function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2, spacing: { before: 260, after: 120, line: 340, lineRule: "atLeast" },
    children: [new TextRun({ text, bold: true, size: 28, color: P.primary, font: HFONT })],
  });
}
function para(text, opts = {}) {
  const runs = Array.isArray(text) ? text : [new TextRun({ text, size: 24, color: P.body, font: FONT })];
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    indent: opts.noIndent ? undefined : { firstLine: 480 },
    spacing: { line: 312, after: opts.after == null ? 80 : opts.after },
    children: runs,
  });
}
function run(text, o = {}) {
  return new TextRun({ text, size: o.size || 24, bold: !!o.bold, italics: !!o.italics,
    color: o.color || P.body, font: o.font || FONT });
}
function numbered(text, ref) {
  return new Paragraph({
    numbering: { reference: ref, level: 0 },
    alignment: AlignmentType.LEFT,
    spacing: { line: 312, after: 60 },
    children: [new TextRun({ text, size: 24, color: P.body, font: FONT })],
  });
}
function caption(text) {
  return new Paragraph({
    keepNext: true, alignment: AlignmentType.LEFT, spacing: { before: 160, after: 80, line: 312 },
    children: [new TextRun({ text, bold: true, size: 21, color: P.primary, font: FONT })],
  });
}
function cell(text, o = {}) {
  return new TableCell({
    width: o.width ? { size: o.width, type: WidthType.PERCENTAGE } : undefined,
    shading: o.header ? { type: ShadingType.CLEAR, fill: P.table.headerBg }
      : (o.zebra ? { type: ShadingType.CLEAR, fill: P.table.surface } : undefined),
    margins: { top: 60, bottom: 60, left: 120, right: 120 },
    children: [new Paragraph({
      alignment: AlignmentType.LEFT, spacing: { line: 276 },
      children: [new TextRun({ text: String(text), bold: !!o.header, size: o.size || 20,
        color: o.header ? P.table.headerText : P.body, font: FONT })],
    })],
  });
}
function makeTable(headers, rows, widths, opts = {}) {
  const size = opts.size || 20;
  return new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    borders: {
      top: { style: BorderStyle.SINGLE, size: 4, color: P.table.headerBg },
      bottom: { style: BorderStyle.SINGLE, size: 4, color: P.table.headerBg },
      left: NB, right: NB,
      insideHorizontal: { style: BorderStyle.SINGLE, size: 1, color: P.table.innerLine },
      insideVertical: NB,
    },
    rows: [
      new TableRow({
        tableHeader: true, cantSplit: true,
        children: headers.map((t, i) => cell(t, { header: true, width: widths[i], size })),
      }),
      ...rows.map((r, ri) => new TableRow({
        cantSplit: true,
        children: r.map((t, i) => cell(t, { width: widths[i], size, zebra: ri % 2 === 1 })),
      })),
    ],
  });
}

/* ── Verified dataset data (from research/shortlist.json) ────────── */
const shortlist = JSON.parse(fs.readFileSync("/home/z/my-project/aegis/research/shortlist.json", "utf8")).datasets;
const DOMAIN_LABEL = {
  code: "Code / errors", cybersecurity: "Cybersecurity", it_ops: "IT operations",
  computer_science: "Computer science", books_longtext: "Books / long text",
  dialogue_chat: "Dialogue / chat", reasoning_planning: "Reasoning / planning", misconceptions: "Misconceptions",
};
function safeText(v, ph) {
  if (v === undefined || v === null || v === "" || String(v) === "NaN" || String(v) === "undefined") return ph;
  return String(v);
}
const appendixRows = Object.entries(shortlist)
  .sort((a, b) => (b[1].downloads || 0) - (a[1].downloads || 0))
  .map(([id, d]) => [
    id, safeText(DOMAIN_LABEL[d.domain], d.domain),
    safeText(Array.isArray(d.license) ? d.license.join(", ") : d.license, "not declared"),
    d.gated === false ? "no" : safeText(d.gated, "?"),
    (d.downloads || 0).toLocaleString("en-US"),
  ]);

/* ── Content ─────────────────────────────────────────────────────── */
const execSummary = [
  para("This report answers the research brief for the next development round of AEGIS, our coding-and-IT intelligence agent built on the QAI framework (v1.8.30). Four questions were investigated: which training data would improve the model most across IT, computer science, networking, cybersecurity, books and error/mistake data; what the framework documents contain that the project has not yet used, specifically the native model.input() and model.output() accessors; how to implement visible self-questioning in which the model asks itself questions about a task, mixes related ideas, decides between them and proves the winner; and what the honest current state of the model is before any new training."),
  para("The data research queried the Hugging Face Hub live across ten domains and collected 252 unique candidate datasets; 42 shortlisted datasets were verified one by one against the Hub API with license and access-gate status. The strongest finds are SWE-bench/SWE-smith (50,000 software-engineering bug-repair instances, MIT license), witfoo/precinct6-cybersecurity and Trendyol's cybersecurity instruction corpus (Apache-2.0), the Trendyol and Eedi misconception corpora for the contradiction engine, and FineWeb-Edu plus WikiText for repairing the chat expert's weak generation. Networking is an honest gap on the Hub (only eight small candidates), so the report recommends building the networking corpus from primary sources: the NVD CVE API, MITRE ATT&CK STIX data, OWASP Cheat Sheets, RFCs and Stack Exchange data dumps."),
  para("The framework audit found machinery the project has not wired yet: the native model.input() / model.output() accessors with a chainable ModelOutput wrapper, a trainable ProcessRewardModel that can score the model's own reasoning steps from sandbox verdicts, BestOfN and SelfConsistency deliberation, CodeAgent.evolve_code, add-time conflict detection in the retrieval memory tier, an active-learning queue, and train-until-target stopping with EMA/SWA stabilization. A design for the ConsciousLoop - a six-question deliberation protocol whose every question is answered from real pipeline signals and printed in the visible ThoughtLog - is specified in Section 6. No code was changed and no training was run in this round; all findings, catalogs and designs are committed under aegis/research/."),
];

const body = [];

/* 1 ─ Background */
body.push(h1("1. Background and Objectives"));
body.push(para("AEGIS is a long-running project to build a coding- and IT-focused intelligence agent on top of the QAI framework. As of version 2.4.0 the brain is a system-level mixture-of-experts: a core transformer plus four domain experts (code, chat, plan, IT-security) coordinated by a trained router, a retrieval index over verified knowledge chunks, a sandboxed code verifier, a contradiction engine and an internal improver that may only absorb new weights when they beat a held-out gate. Version 2.4.0 introduced a visible ThoughtLog and structured input/output feature frames after an eleven-probe behavioral assessment."));
body.push(para("The brief for this round was explicitly research-only: examine what data the model should be trained on - errors, mistakes, IT, computer science, networking, cybersecurity, books and computers in general - clarify that the requested input/output features mean the literal model.input and model.output accessors, design how the model can question itself on a task, mix related ideas, decide what is what and prove it, read through the framework documentation for features the project does not yet know about, and suggest further ideas. No implementation and no training were requested, so none were performed; this report records findings and proposals only. Its objectives are:"));
body.push(numbered("Produce a verified catalog of training datasets across all requested domains, with licenses and access constraints.", "list-objectives"));
body.push(numbered("Audit the framework documentation and source for unused capability, especially the native input/output accessors.", "list-objectives"));
body.push(numbered("Specify the visible self-questioning and idea-adjudication design for the next version.", "list-objectives"));
body.push(numbered("Assess the current model honestly, from benchmark history and the behavioral assessment artifacts.", "list-objectives"));
body.push(numbered("Propose a concrete, gated training plan for version 2.5.", "list-objectives"));

/* 2 ─ Method */
body.push(h1("2. Method and Sources"));
body.push(para("Dataset research was performed live against the Hugging Face Hub API on 13 December 2026, not from memory. Thirty-six search terms across ten domains (code bugs and errors, software engineering, IT operations, computer science, networking, cybersecurity, books and long text, dialogue and chat, reasoning and planning, misconceptions and mistakes) returned 252 unique candidate datasets with download counts and tags. A shortlist of 42 datasets was then verified individually - each call to the dataset endpoint confirmed existence, license, gate status, task categories and popularity - and the raw catalogs were committed as aegis/research/data_catalog.json and shortlist.json. No dataset content was downloaded in this phase."));
body.push(para("The framework audit covered the full documentation corpus shipped with the framework: the 5,529-line user manual, sixteen task guides, the module registry, the engineering-findings log, the implementation-status record, the undocumented-features catalog (which lists 489 previously undocumented APIs out of 1,406 public attributes), and - where behavior mattered - the source modules themselves, including qai/core/model.py, qai/chainable_output.py, qai/reasoning.py, qai/mind.py and the input/output contract test. Evidence about the current model comes from committed artifacts only: benchmark_history.json, the v2.4 assessment record and the training logs. No new framework defects were discovered during the audit, so BUGS.md is unchanged this round."));

/* 3 ─ Framework audit */
body.push(h1("3. Framework Capability Audit"));
body.push(para("The single most important confirmation: the framework already ships the exact input/output feature the project asked for. The audit then found a family of mechanisms that map almost one-to-one onto the requested self-questioning behavior. This section summarizes each finding and what it should replace in AEGIS."));

body.push(h2("3.1 model.input() and model.output() - the native accessors"));
body.push(para("Every qai model records its prediction state. model.input() returns the most recent value passed to predict() as a defensive copy (mutating the returned array cannot corrupt internal state), and returns null before the first prediction. model.output() returns the most recent prediction wrapped in a ModelOutput object with a chainable API: format(json, text, yaml or csv), redact(patterns), mask(fields), filter(keys), sort(key), limit(n), summary(), save(path), plus dictionary-style access such as output[\"prediction\"]. A third accessor, io_summary(), reports the input and output types and shapes the technique expects. The contract is pinned by a dedicated test file, test_model_input_output.py."));
body.push(para("AEGIS version 2.4 already attaches semantic input/output feature frames (question type, complexity, code and security flags on the input; repetition ratio, quality flag, expert used and confidence on the output). The proposal in Section 6.2 is to keep those frames as the semantic layer and bind the framework accessors underneath as the state layer: every expert call records its raw model.input() and model.output(), and the final agent response is emitted through the ModelOutput chain so that redaction and per-trace saving come for free."));

body.push(h2("3.2 Reasoning machinery in qai.reasoning"));
body.push(para("The reasoning module provides six pluggable reasoners, each accepting any callable that maps a prompt string to a completion - which is exactly the shape of AEGIS's own generator. They can therefore be wrapped around the existing experts without touching model code. Table 1 lists them."));
body.push(caption("Table 1: Reasoners available in qai.reasoning and their role in AEGIS"));
body.push(makeTable(
  ["Class", "What it does", "Role proposed in AEGIS"],
  [
    ["ChainOfThought", "Explicit stepwise reasoning pass", "Plan-lane drafts"],
    ["SelfConsistency", "n samples, majority vote on the extracted answer", "Tiebreak between candidate ideas"],
    ["BestOfN", "n candidates, pick by scorer", "ConsciousLoop stage 5 (decide)"],
    ["BudgetForcing", "Iterated reconsideration under a token budget", "Extended deliberation on hard tasks"],
    ["StepVerifier", "Checks each reasoning step against the previous one", "Plan-lane proof obligation"],
    ["ProcessRewardModel", "Trainable step scorer: score_step, score_chain, update(step, reward)", "Learned self-judgment from sandbox verdicts"],
  ],
  [18, 44, 38]));
body.push(para("The ProcessRewardModel is the decisive find: it is trainable. Every sandboxed code run already produces a ground-truth reward (tests pass or fail). Feeding those verdicts to update() teaches the model which of its own thoughts are trustworthy - a real, learned mechanism for deciding what is what, rather than a prompt heuristic.", { after: 120 }));

body.push(h2("3.3 Cognitive architecture and agents in qai.mind"));
body.push(para("The mind module implements a persistent cognitive architecture with think(question, strategy), dream(steps) for off-line consolidation, self_diagnose(), recall(query), learn(fact) and a biography() lifetime log. Its CodeAgent exposes write_code, debug_code(code, error) and evolve_code(request, generations) - evolutionary code improvement with sandboxed execution - which overlaps substantially with AEGIS's internal improver and can be reused rather than rebuilt. A ResearchAgent decomposes questions and runs structured literature reviews, a natural fit for the student-style learning loop."));

body.push(h2("3.4 Memory, RAG and model-health upgrades"));
body.push(para("The three-tier memory system (working, retrieval, weights) reports conflicts when a contradicting fact is added to the retrieval tier, and promotes facts between tiers automatically. This aligns directly with AEGIS's contradiction engine: moving verdict checks to add time would keep the knowledge base clean continuously instead of in batch sweeps. The RAG registry includes CorrectiveRAG, SelfRAG, RAGFusion, HyDE and GraphRAG, several of which are natural upgrades to the honesty gate's evidence check. On the health side, the framework offers a HallucinationDetector, a ConfidenceCalibrator that corrects overconfidence, and a SelfHealingModel that detects degradation and retrains - together a concrete path to an honesty gate 2.0 with calibrated thresholds instead of a fixed constant."));

body.push(h2("3.5 Data machinery and training enhancements"));
body.push(para("The data tooling the project under-uses includes quality_report (six quality dimensions), fuzzy_deduplicate, DataAugmentor, SyntheticDataGenerator, and an active-learning queue that selects the examples the model is most uncertain about - the formal version of learning like a student, spending the training budget only on docs that actually surprise the model. The benchmark download module provides cached loaders for MMLU, HumanEval, GSM8K and GLUE. For training stability, eleven enhancement utilities (SAM, SWA, EMA, Lookahead, MixupTrainer, LabelSmoother, CosineAnnealer, OneCyclePolicy, TTA, PseudoLabeler, SnapshotEnsemble) wrap any torch-backed technique, and the universal trainer supports train-until-target: stop as soon as a held-out metric is hit, which replaces fixed epoch counts in every future student cycle."));

body.push(h2("3.6 Adoption scoreboard"));
body.push(para("Table 2 ranks what the project should wire next. Ranks 1 to 3 are the direct enablers of the requested behavior; the rest compound the training loop's efficiency and honesty."));
body.push(caption("Table 2: Framework features to adopt, ranked"));
body.push(makeTable(
  ["Rank", "Framework feature", "What it gives AEGIS"],
  [
    ["1", "ProcessRewardModel, trained on sandbox verdicts", "Learned self-judgment; replaces the fixed verifier gate"],
    ["2", "BestOfN + SelfConsistency over experts", "Deliberation quality; diverse voters"],
    ["3", "model.input / model.output / io_summary + ModelOutput chain", "The requested I/O contract with redaction and saving"],
    ["4", "Retrieval-tier conflict detection at add time", "Knowledge base stays clean continuously"],
    ["5", "active_learning_queue intake", "Efficient student learning on streamed data"],
    ["6", "train_until_target + EMA/SWA", "Stable absorption without epoch guessing"],
    ["7", "HallucinationDetector + ConfidenceCalibrator", "Honesty gate 2.0"],
    ["8", "GRPO/DPO trainers + evolve_code", "Improver gets policy-gradient training"],
  ],
  [8, 44, 48]));

/* 4 ─ Current state */
body.push(h1("4. Current Model and Data State"));
body.push(h2("4.1 Benchmark history"));
body.push(para("Table 3 reproduces the committed benchmark history. Two facts stand out. First, the honesty separation moved from negative to firmly positive in v2.0.1 and has held at +0.467 since: the model stopped claiming knowledge it does not have. Second, code capability is real but narrow - the framework HumanEval-15 suite recorded its first pass in v2.3.0 via verified template composition, while full HumanEval-164 remains at zero, which is an honest ceiling of the 128-dimensional word-level language model rather than a pipeline defect."));
body.push(caption("Table 3: AEGIS benchmark history (from artifacts/benchmark_history.json)"));
body.push(makeTable(
  ["Version", "HumanEval-164", "Framework HE-15", "MMLU-30", "GSM8K-20", "Honesty separation"],
  [
    ["2.0.0", "0.000", "0.000", "0.067", "0.000", "-0.013"],
    ["2.0.1", "0.000", "0.000", "0.100", "0.000", "+0.467"],
    ["2.1.0", "0.000", "0.000", "0.100", "0.000", "+0.467"],
    ["2.2.2", "0.000", "0.000", "0.100", "0.000", "+0.467"],
    ["2.3.0", "0.000", "0.067", "0.100", "0.000", "+0.467"],
    ["2.4.0", "0.000 (live agent passes gcd and add)", "0.067", "0.100", "0.000", "+0.467"],
  ],
  [14, 24, 16, 14, 14, 18]));

body.push(h2("4.2 Local corpus inventory"));
body.push(para("The working corpus is small by design - every chunk is provenance-tracked and passed through the contradiction engine before entering the index. Table 4 lists the committed files. The v2 clean chunk set (5,838 records) feeds retrieval; the router training set (2,848 records) drives expert routing; the one-record poison log documents the known poisoned chunk removed from the index."));
body.push(caption("Table 4: Committed corpus files (record counts as line counts)"));
body.push(makeTable(
  ["File", "Records", "Role"],
  [
    ["corpus/corpus.jsonl", "373", "v1 seed corpus (730K characters, core model, ppl 34.3)"],
    ["corpus/chunks.jsonl", "1,160", "v1 retrieval chunks"],
    ["corpus/corpus_v2.jsonl", "3,475", "v2 domain corpus"],
    ["corpus/chunks_v2.jsonl", "5,839", "v2 chunks, raw"],
    ["corpus/chunks_v2_clean.jsonl", "5,838", "v2 chunks after cleaning (poison removed)"],
    ["corpus/router_data.jsonl", "2,848", "Router training data"],
    ["corpus/poison_log.jsonl", "1", "Removed poisoned chunk record"],
  ],
  [30, 14, 56]));

body.push(h2("4.3 Behavioral assessment recap"));
body.push(para("The v2.4 assessment sat down and talked to the model across eleven probes, and its verdict was concrete. Knowledge and ask lanes are strong: answers on SQL injection and symmetric encryption matched reference phrasing at 0.91 and 0.98 similarity, and the honesty gate correctly refused both unknown-topic probes. Code tasks pass through the 191 verified templates (greatest_common_divisor composed and renamed to the tests' entry point in 0.7 seconds including the sandbox check). The weak lane is free chat generation, which still produces word-salad text on open-ended prompts - but the model now detects this itself through the repetition-ratio check and flags its own drafts instead of pretending. The same session exposed and fixed four real regressions (tokenizer load, expert filename mismatch, verifier misalignment, assert-prefix contract), a demonstration that talking to the model catches defects benchmarks miss."));

/* 5 ─ Data research */
body.push(h1("5. Training-Data Research Findings"));
body.push(h2("5.1 Search coverage"));
body.push(para("Figure 1 shows how many candidate datasets each domain yielded. Cybersecurity, books and reasoning are rich; networking is genuinely thin on the Hub. All 252 candidates, including the 16 that matched only the curated known-list and no search term, are listed in the committed catalog."));
body.push(new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 },
  children: [new ImageRun({
    data: fs.readFileSync("/home/z/my-project/aegis/research/domain_candidates.png"),
    transformation: { width: 580, height: 297 }, type: "png",
  })],
}));
body.push(new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 160 },
  children: [new TextRun({ text: "Figure 1: Candidate datasets discovered per domain (252 unique, HF Hub API, 13 Dec 2026)", italics: true, size: 18, color: P.secondary, font: FONT })],
}));

body.push(h2("5.2 Verified highlights per domain"));
body.push(para("Table 5 condenses the verified shortlist to the picks that matter most per domain; the full 42-row reference with every license is Appendix A. Download counts are live values at verification time."));
body.push(caption("Table 5: Top verified datasets by domain"));
body.push(makeTable(
  ["Dataset", "Domain", "License", "Access", "Downloads", "Why it makes AEGIS better"],
  [
    ["SWE-bench/SWE-smith", "Code", "MIT", "open", "52,807", "50K bug-repair instances - the largest mistake-repair corpus on the Hub"],
    ["SWE-bench/SWE-smith-trajectories", "Code", "MIT", "open", "40,650", "Full repair trajectories: teaches how to fix, not just what"],
    ["m-a-p/CodeFeedback-Filtered-Instruction", "Code", "Apache-2.0", "open", "33,794", "156K code instructions with correction feedback"],
    ["google-research-datasets/mbpp", "Code", "CC-BY-4.0", "open", "481,755", "974 tested tasks; already powers the 191 verified templates"],
    ["witfoo/precinct6-cybersecurity", "Security", "Apache-2.0", "open", "17,240", "Cyber-ops knowledge, directly chunkable"],
    ["Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset", "Security", "Apache-2.0", "open", "5,037", "Ready-made security Q&A matching the ask lane"],
    ["LANA-CyberSecurity/cvefixes", "Security", "see card", "manual gate", "15,350", "CVE to fixing-commit pairs: vulnerability-repair curriculum"],
    ["mecha-org/linux-command-dataset", "IT ops", "Apache-2.0", "open", "2,720", "Linux command usage for sysadmin answers"],
    ["tasksource/it-support-tickets", "IT ops", "CC-BY-4.0", "open", "1,889", "Real support-ticket language"],
    ["cais/mmlu", "CS", "MIT", "open", "1,008,451", "Already the MMLU-30 gate; computer-science subsets"],
    ["TIGER-Lab/MMLU-Pro", "CS", "MIT", "open", "349,686", "Harder MCQ upgrade once 0.100 is beaten"],
    ["HuggingFaceFW/fineweb-edu", "Books", "ODC-BY", "open", "637,787", "Educational prose, streaming-friendly; the word-salad fixer"],
    ["Salesforce/wikitext", "Books", "CC-BY-SA-3.0", "open", "3,879,502", "Classic clean LM corpus"],
    ["HuggingFaceH4/ultrachat_200k", "Chat", "MIT", "open", "116,845", "200K multi-turn assistant dialogues"],
    ["HuggingFaceTB/everyday-conversations-llama3.1-2k", "Chat", "Apache-2.0", "open", "3,785", "Natural everyday chats; style seed for weak chat lane"],
    ["IFM/Code-Reasoning", "Reasoning", "Apache-2.0", "open", "88,641", "Code-domain reasoning chains for the plan expert"],
    ["simplescaling/s1K-1.1", "Reasoning", "MIT", "open", "46,390", "1K curated high-quality traces; small enough to verify fully"],
    ["Eedi/Eedi-Misconceptions-Graph", "Mistakes", "CC-BY-4.0", "open", "835", "Wrong-answer to misconception mappings; contradiction-engine fuel"],
    ["rmems/code-review-preference-pairs", "Code", "Apache-2.0", "open", "592", "Chosen/rejected pairs for GRPO/DPO training"],
  ],
  [26, 10, 12, 10, 12, 30], { size: 18 }));

body.push(h2("5.3 The networking gap and primary sources"));
body.push(para("Networking returned only eight small candidates - the largest has 429 downloads - so the honest recommendation is to build the networking corpus from primary sources rather than squeeze the Hub. Five such sources were verified during this round and are directly ingestible: the NVD CVE API 2.0 (structured vulnerability records with CWE and CVSS fields, free, optional key for rate limits), the MITRE ATT&CK STIX repositories (tactic and technique knowledge base in JSON), the OWASP Cheat Sheet Series (markdown, chunkable as-is into knowledge entries), RFC texts from the RFC Editor (TCP/IP, DNS, HTTP fundamentals), and the Stack Exchange data dumps hosted by the Internet Archive (CC BY-SA; the superuser, serverfault, security, unix and networkengineering sites together form the largest real-world IT error-and-fix Q&A corpus available). Table 6 summarizes them."));
body.push(caption("Table 6: Primary (non-Hub) sources for the networking and security corpus"));
body.push(makeTable(
  ["Source", "What it gives", "Access", "License"],
  [
    ["NVD CVE API 2.0 (services.nvd.nist.gov)", "Structured CVE records: description, CWE, CVSS, references", "REST API, free; optional key", "public domain (US gov)"],
    ["MITRE ATT&CK STIX (github.com/mitre/cti and mitre-attack/attack-stix-data)", "ATT&CK tactics, techniques, mitigations as STIX JSON", "Git repository", "Apache-2.0 (repo)"],
    ["OWASP Cheat Sheet Series (github.com/OWASP/CheatSheetSeries)", "Application-security cheat sheets in markdown", "Git repository", "CC-BY-SA (project)"],
    ["RFC Editor (rfc-editor.org)", "Protocol fundamentals: TCP, DNS, HTTP, TLS", "Plain text download", "per-RFC licenses"],
    ["Stack Exchange dumps (archive.org/download/stackexchange)", "Real IT Q&A at scale: superuser, serverfault, security, unix, networkengineering", "Per-site 7z archives", "CC BY-SA 4.0"],
  ],
  [30, 34, 18, 18]));

body.push(h2("5.4 Licensing and access notes"));
body.push(para("Three access gates need a one-time acceptance with the Dexter055 account: Vyber07/cyber-security (the largest security corpus, 160,401 downloads, auto gate), lmsys/chatbot_arena_conversations (auto gate) and the LANA-CyberSecurity fix-pair datasets (manual gate). Two license cautions apply: HuggingFaceH4/no_robots is CC-BY-NC (non-commercial), acceptable for research use but flagged for any future release; and bookcorpus carries an unknown license, so Project Gutenberg public-domain texts are the recommended book source instead. SWE-bench_Lite does not declare a license on its card - use it for evaluation only, not redistribution, until confirmed. Every dataset in the v2.5 mix must record source, license and date in its provenance entry, matching the existing provenance discipline of the knowledge index."));

/* 6 ─ Design proposals */
body.push(h1("6. Design Proposals for v2.5"));
body.push(h2("6.1 The ConsciousLoop: visible self-questioning"));
body.push(para("Version 2.4 already prints a ThoughtLog whose entries are answered from real pipeline signals - router probabilities, BM25 retrieval scores, verifier negative log-likelihood, sandbox verdicts. The proposal generalizes that principle into a six-stage loop in which the model questions itself at every stage, answers from evidence, and prints both. Nothing in the loop is simulated introspection: each question has a measurable answer the pipeline already produces, which keeps the visible thinking honest - the same principle as the honesty gate. Table 7 specifies the protocol."));
body.push(caption("Table 7: ConsciousLoop protocol - what the model asks itself, and what answers it"));
body.push(makeTable(
  ["Stage", "Self-question", "Answered from"],
  [
    ["1. Understand", "What kind of task is this, and what do I not know yet?", "Input feature frame; gap check against the knowledge index"],
    ["2. Propose", "What are three candidate answers?", "One per source: expert LM, template library, retrieval with BM25 evidence"],
    ["3. Mix", "Are any candidates about the same thing?", "Similarity gate merges related ideas; contradiction engine runs polarity and numeric checks; provenance is kept"],
    ["4. Decide", "Which candidate is right?", "ProcessRewardModel scores each (trained on sandbox verdicts); SelfConsistency vote breaks ties; honesty gate vetoes unevidenced claims"],
    ["5. Prove", "Can I prove it?", "Code: sandbox test run. Knowledge: cited chunk above score threshold. Plan: StepVerifier walk. Chat: fluency and repetition-ratio check"],
    ["6. Answer", "What do I output, and how confident am I?", "Answer + full trace + feature frames + confidence; no proof means lowered confidence or refusal"],
  ],
  [14, 34, 52]));

body.push(h2("6.2 Binding model.input and model.output into AEGIS"));
body.push(para("The binding has four parts. First, at load time, status() gains each expert's io_summary() so the I/O contract of the whole brain is inspectable in one place. Second, after every expert call, the raw recorded state - expert.input() and expert.output().value - is stored into the response trace, so the visible thoughts reference the actual tensors rather than reconstructions. Third, the final agent response is emitted through the ModelOutput chain: format(json) for programmatic use, redact() applied to any pattern in the secret list, save() writing per-trace artifacts keyed by the trace id the ThoughtLog already carries. Fourth, the v2.4 semantic feature frames remain as the descriptive layer on top. This satisfies the requested model.input / model.output behavior using the framework's tested contract instead of inventing a parallel one."));

body.push(h2("6.3 Idea mixing, adjudication and proof obligations"));
body.push(para("Mixing is gated, not automatic: candidates are compared pairwise, merged when similarity is high and the contradiction engine finds no polarity or numeric conflict, and merged ideas keep the provenance of both parents so the visible trace can show who contributed what. Adjudication then scores the merged set with the ProcessRewardModel and, on close calls, takes a SelfConsistency vote across experts - different experts are genuinely diverse voters, which makes the vote meaningful. Proof is lane-specific: a code answer is proven by a green sandbox run, a knowledge answer by a cited chunk above the evidence threshold, a plan by a StepVerifier-passed chain, a chat reply by the fluency and repetition checks. Where no proof exists, the model says so and lowers confidence - extending the honesty gate from knowledge claims to every lane."));

body.push(h2("6.4 The v2.5 data mix and training pipeline"));
body.push(para("The proposed pipeline chains the verified datasets into the existing student loop: streamed intake, active-learning sampling so only surprising documents consume training budget, fuzzy deduplication and the six-dimension quality gate, domain split, student cycles that stop on target metrics and use EMA/SWA for stability, sandbox-verified absorption, and add-time contradiction checks with provenance. Table 8 defines the five phases and their gates. A new error-injection curriculum multiplies the mistake data: seeded bugs (off-by-one, wrong comparison, missing return) are injected into the 191 verified templates, the model must repair them, and tests decide - real buggy data from SWE-smith and the stack-trace datasets provides the counterpart."));
body.push(caption("Table 8: Proposed v2.5 data mix (all sources verified in Section 5)"));
body.push(makeTable(
  ["Phase", "Feeds", "Sources", "Gate to absorb"],
  [
    ["A - Fluency", "Chat expert (word-salad fix)", "fineweb-edu + wikitext + Gutenberg sample, 5K+ streamed docs", "Held-out perplexity at or below 900 (from 1,082)"],
    ["B - Knowledge", "Knowledge index; security and IT experts", "witfoo precinct6, Trendyol security QA, linux-command, it-support-tickets, MMLU-Pro CS subsets", "MMLU-30 at or above 0.30; honesty stays at or above +0.45"],
    ["C - Mistakes", "Code expert; contradiction engine", "SWE-smith + trajectories, stack-trace traces, error-injection curriculum, Eedi misconceptions", "Framework HumanEval-15 at or above 2/15; misconception pairs loaded"],
    ["D - Planning", "Plan expert", "s1K-1.1 verified subset, IFM/Code-Reasoning", "GSM8K-20 above 0 with step-verified answers"],
    ["E - Verification", "Improver; evaluation gates", "code-review preference pairs (GRPO), HumanEval + MBPP + SWE-bench_Lite as gates", "Every absorbed weight improves a held-out gate"],
  ],
  [12, 18, 40, 30], { size: 18 }));

/* 7 ─ Conclusions */
body.push(h1("7. Conclusions, Risks and Next Steps"));
body.push(para("Three conclusions. First, the framework is stronger than the project has been using: the requested input/output accessors, a trainable process-reward verifier, deliberation reasoners and add-time conflict detection all already exist and are tested, so the ConsciousLoop is an integration effort rather than a research effort. Second, the data plan is realistic: 42 verified datasets cover every requested domain except networking, and networking is better served by primary sources (NVD, ATT&CK, OWASP, RFCs, Stack Exchange) than by the Hub. Third, the model's honest ceiling is architectural: benchmarks beyond roughly 0.1 require a stronger language model - the recommended path is a larger transformer expert with a subword tokenizer via qai.real_tokenizers, or a served backend expert via qai.serving, into which the verification scaffolding from this report plugs directly."));
body.push(para("Risks to manage: the chat word-salad problem may need phase A plus the bigger expert rather than data alone; gated datasets require the Dexter055 account to accept three gates before streaming; license flags (no_robots NC, bookcorpus unknown, SWE-bench_Lite undeclared) constrain any future public release; and the development sandbox's observed file-state flip-flops remain a reason to keep every fix deterministic and every push verified against the remote, as BUGS.md already records."));
body.push(para("Recommended sequence for the next working session:"));
body.push(numbered("Accept the three HF gates with the Dexter055 token, then start streaming phase A (books and educational prose) into the chat student cycle.", "list-nextsteps"));
body.push(numbered("Wire model.input / model.output / io_summary and the ModelOutput output chain into the agent (Sections 3.1 and 6.2).", "list-nextsteps"));
body.push(numbered("Train the ProcessRewardModel on accumulated sandbox verdicts and switch the ConsciousLoop adjudication onto it.", "list-nextsteps"));
body.push(numbered("Build the NVD / ATT&CK / OWASP / Stack Exchange ingesters for the networking corpus.", "list-nextsteps"));
body.push(numbered("Run the error-injection curriculum over the 191 templates and absorb on the framework HumanEval-15 gate.", "list-nextsteps"));
body.push(numbered("Re-run the full benchmark suite plus the behavioral battery; publish v2.5.0 with signed bundle and changelog.", "list-nextsteps"));

/* Appendix */
body.push(h1("Appendix A: Verified Dataset Quick Reference"));
body.push(para("All 42 shortlisted datasets, verified live against the Hugging Face Hub API on 13 December 2026 (license and gate status from the dataset card endpoint). Downloads are live counts at verification time. The full machine-readable catalog of all 252 candidates is committed at aegis/research/data_catalog.json.", { noIndent: false }));
body.push(caption("Table 9: Verified datasets (sorted by downloads)"));
body.push(makeTable(
  ["Dataset ID", "Domain", "License", "Gated", "Downloads"],
  appendixRows,
  [40, 16, 20, 8, 16], { size: 16 }));

/* ── Footers / headers ───────────────────────────────────────────── */
function pageFooter() {
  return new Footer({
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "808080", font: FONT })],
    })],
  });
}
function bodyHeader() {
  return new Header({
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "AEGIS Research Report - v2.5 Planning", size: 18, color: "808080", font: FONT })],
    })],
  });
}

const pgSize = { width: 11906, height: 16838 };
const pgMargin = { top: 1440, bottom: 1440, left: 1701, right: 1417 };

const doc = new Document({
  styles: {
    default: {
      document: {
        run: { font: FONT, size: 24, color: P.body },
        paragraph: { spacing: { line: 312 } },
      },
      heading1: { run: { font: HFONT, size: 32, bold: true, color: P.primary }, paragraph: { spacing: { before: 360, after: 160, line: 380 }, outlineLevel: 0 } },
      heading2: { run: { font: HFONT, size: 28, bold: true, color: P.primary }, paragraph: { spacing: { before: 260, after: 120, line: 340 }, outlineLevel: 1 } },
    },
  },
  numbering: {
    config: [
      { reference: "list-objectives", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
      { reference: "list-nextsteps", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
    ],
  },
  sections: [
    { /* Section 1: cover */
      properties: { page: { size: pgSize, margin: { top: 0, bottom: 0, left: 0, right: 0 } } },
      children: buildCoverR1({
        title: "AEGIS Research Report",
        subtitle: "Training-Data Research and Framework Capability Audit for v2.5 Planning",
        englishLabel: "AEGIS PROJECT",
        metaLines: [
          "Model under study: AEGIS v2.4.0 - MoE core + 4 experts + router",
          "Framework: QAI v1.8.30 (Quantum-Frame-work)",
          "Data audit: 252 candidates found, 42 verified with licenses",
          "Date: 13 December 2026",
        ],
        footerLeft: "AEGIS - coding & IT intelligence track",
        footerRight: "December 2026",
        palette: P,
      }),
    },
    { /* Section 2: front matter - Roman */
      properties: {
        type: SectionType.NEXT_PAGE,
        page: { size: pgSize, margin: pgMargin, pageNumbers: { start: 1, formatType: NumberFormat.UPPER_ROMAN } },
      },
      footers: { default: pageFooter() },
      children: [
        new Paragraph({
          alignment: AlignmentType.CENTER, spacing: { before: 240, after: 240, line: 380, lineRule: "atLeast" },
          children: [new TextRun({ text: "Executive Summary", bold: true, size: 32, color: P.primary, font: HFONT })],
        }),
        ...execSummary,
        new Paragraph({
          pageBreakBefore: true,
          alignment: AlignmentType.CENTER, spacing: { before: 480, after: 360 },
          children: [new TextRun({ text: "Table of Contents", bold: true, size: 32, font: HFONT, color: P.primary })],
        }),
        new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-2" }),
        new Paragraph({
          spacing: { before: 200 },
          children: [new TextRun({
            text: "Note: This Table of Contents is generated via field codes. To ensure page number accuracy after editing, please right-click the TOC and select \"Update Field.\"",
            italics: true, size: 18, color: "888888", font: FONT })],
        }),
        /* no trailing PageBreak here: section 3 is NEXT_PAGE — a PageBreak would
           create a blank page (postcheck rule: double page break) */
      ],
    },
    { /* Section 3: body - Arabic from 1 */
      properties: {
        type: SectionType.NEXT_PAGE,
        page: { size: pgSize, margin: pgMargin, pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL } },
      },
      headers: { default: bodyHeader() },
      footers: { default: pageFooter() },
      children: body,
    },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync("/home/z/my-project/download/AEGIS_Research_Report_v2.5.docx", buf);
  console.log("written: download/AEGIS_Research_Report_v2.5.docx");
});
