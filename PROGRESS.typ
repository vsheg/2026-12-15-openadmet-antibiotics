#import "@preview/lilaq:0.6.0" as lq

#set page(paper: "a4", margin: 1.5cm)
#set text(font: ("Inter", "DejaVu Sans"), size: 9pt, fill: rgb("#0f172a"))
#set par(leading: 0.6em)

// ── Single source of truth (add new experiments or LB scores here) ───────────
#let dt(y, mo, d, h, mi) = datetime(year: y, month: mo, day: d, hour: h, minute: mi, second: 0)

#let experiments = (
  (
    date: dt(2026, 12, 16, 8, 2),
    name: "2026-12-16-chemprop-baseline",
    cv: "5× scaffold",
    reg_cv: 0.7970,
    reg_lb: 0.81,
    reg_lb_err: 0.011,
    reg_lb_date: dt(2026, 12, 16, 8, 9),
    clf_cv: 0.4609,
    clf_lb: 0.35,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 16, 8, 9),
  ),
  (
    date: dt(2026, 12, 16, 9, 11),
    name: "2026-12-16-tanimoto-kernel-svr-gp",
    cv: "5-fold scaffold",
    reg_cv: 0.7541,
    reg_lb: none,
    reg_lb_err: none,
    reg_lb_date: none,
    clf_cv: 0.5121,
    clf_lb: none,
    clf_lb_err: none,
    clf_lb_date: none,
  ),
  (
    date: dt(2026, 12, 16, 9, 28),
    name: "2026-12-16-gbdt-fp-rdkit2d",
    cv: "5-fold scaffold",
    reg_cv: 0.7531,
    reg_lb: none,
    reg_lb_err: none,
    reg_lb_date: none,
    clf_cv: 0.5027,
    clf_lb: none,
    clf_lb_err: none,
    clf_lb_date: none,
  ),
  (
    date: dt(2026, 12, 16, 9, 34),
    name: "2026-12-16-censored-bounded-mae",
    cv: "5-fold scaffold",
    reg_cv: 0.7696,
    reg_lb: none,
    reg_lb_err: none,
    reg_lb_date: none,
    clf_cv: 0.4986,
    clf_lb: none,
    clf_lb_err: none,
    clf_lb_date: none,
  ),
  (
    date: dt(2026, 12, 16, 9, 36),
    name: "2026-12-16-pretrained-mol-embeddings",
    cv: "5-fold scaffold",
    reg_cv: 0.7458,
    reg_lb: none,
    reg_lb_err: none,
    reg_lb_date: none,
    clf_cv: 0.5224,
    clf_lb: none,
    clf_lb_err: none,
    clf_lb_date: none,
  ),
  (
    date: dt(2026, 12, 16, 10, 36),
    name: "2026-12-16-chemprop-mae-rdkit2d-chemeleon",
    cv: "5-fold scaffold",
    reg_cv: 0.7356,
    reg_lb: none,
    reg_lb_err: none,
    reg_lb_date: none,
    clf_cv: 0.5216,
    clf_lb: none,
    clf_lb_err: none,
    clf_lb_date: none,
  ),
  (
    date: dt(2026, 12, 16, 11, 2),
    name: "2026-12-16-herg-tier-mcc-optimization",
    cv: "5-fold scaffold",
    reg_cv: none,
    reg_lb: none,
    reg_lb_err: none,
    reg_lb_date: none,
    clf_cv: 0.5371,
    clf_lb: none,
    clf_lb_err: none,
    clf_lb_date: none,
  ),
  (
    date: dt(2026, 12, 16, 12, 5),
    name: "2026-12-16-autogluon-multifamily-ensemble",
    cv: "5-fold scaffold",
    reg_cv: 0.7009,
    reg_lb: none,
    reg_lb_err: none,
    reg_lb_date: none,
    clf_cv: 0.5396,
    clf_lb: none,
    clf_lb_err: none,
    clf_lb_date: none,
  ),
  (
    date: dt(2026, 12, 16, 18, 53),
    name: "2026-12-16-autogluon-abstractmodel-ensemble",
    cv: "8-fold AG CV",
    reg_cv: 0.6693,
    reg_lb: 0.71,
    reg_lb_err: 0.0096,
    reg_lb_date: dt(2026, 12, 16, 20, 21),
    clf_cv: 0.5552,
    clf_lb: 0.38,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 16, 20, 22),
  ),
  (
    date: dt(2026, 12, 17, 7, 13),
    name: "2026-12-16-protein-similarity-sand-drugclip",
    cv: "8-fold AG CV",
    reg_cv: 0.6670,
    reg_lb: 0.71,
    reg_lb_err: 0.0095,
    reg_lb_date: dt(2026, 12, 17, 8, 29),
    clf_cv: 0.5619,
    clf_lb: 0.36,
    clf_lb_err: 0.023,
    clf_lb_date: dt(2026, 12, 17, 8, 29),
  ),
  (
    date: dt(2026, 12, 17, 8, 51),
    name: "2026-12-17-unimol2-1b (frozen+2D base)",
    cv: "5-fold scaffold",
    reg_cv: 0.7235,
    reg_lb: none,
    reg_lb_err: none,
    reg_lb_date: none,
    clf_cv: 0.5181,
    clf_lb: none,
    clf_lb_err: none,
    clf_lb_date: none,
  ),
  (
    date: dt(2026, 12, 17, 10, 5),
    name: "2026-12-17-unimol2-1b (LoRA 3D base)",
    cv: "5-fold scaffold",
    reg_cv: 0.7501,
    reg_lb: none,
    reg_lb_err: none,
    reg_lb_date: none,
    clf_cv: 0.5236,
    clf_lb: none,
    clf_lb_err: none,
    clf_lb_date: none,
  ),
  (
    date: dt(2026, 12, 17, 12, 7),
    name: "2026-12-17-unimol2-1b (AG 2h ensemble)",
    cv: "8-fold AG CV",
    reg_cv: 0.6698,
    reg_lb: none,
    reg_lb_err: none,
    reg_lb_date: none,
    clf_cv: 0.5597,
    clf_lb: none,
    clf_lb_err: none,
    clf_lb_date: none,
  ),
  (
    date: dt(2026, 12, 17, 20, 54),
    name: "2026-12-17-autogluon-scaffold-cv-5h",
    cv: "5-fold scaffold",
    reg_cv: 0.6916,
    reg_lb: 0.72,
    reg_lb_err: 0.0091,
    reg_lb_date: dt(2026, 12, 17, 20, 57),
    clf_cv: 0.5422,
    clf_lb: 0.39,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 17, 20, 57),
  ),
  (
    date: dt(2026, 12, 18, 8, 13),
    name: "2026-12-18-gnina-docking-poses-ensemble",
    cv: "5-fold scaffold",
    reg_cv: 0.6922,
    reg_lb: 0.72,
    reg_lb_err: 0.0091,
    reg_lb_date: dt(2026, 12, 18, 9, 13),
    clf_cv: 0.5448,
    clf_lb: 0.38,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 18, 9, 14),
  ),
  (
    date: dt(2026, 12, 18, 21, 36),
    name: "2026-12-18-autogluon-tfm-ensemble",
    cv: "5-fold scaffold",
    reg_cv: 0.6906,
    reg_lb: 0.72,
    reg_lb_err: 0.0092,
    reg_lb_date: dt(2026, 12, 18, 21, 55),
    clf_cv: 0.5408,
    clf_lb: 0.40,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 18, 21, 55),
  ),
  (
    date: dt(2026, 12, 19, 8, 2),
    name: "2026-12-19-positive-linear-ensemble-censoring",
    cv: "5-fold scaffold",
    reg_cv: 0.6819,
    reg_lb: 0.70,
    reg_lb_err: 0.010,
    reg_lb_date: dt(2026, 12, 19, 10, 1),
    clf_cv: 0.5481,
    clf_lb: 0.41,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 19, 10, 1),
  ),
  (
    date: dt(2026, 12, 20, 12, 21),
    name: "2026-12-20-butina-published-novel-ensemble",
    cv: "5-fold Butina Tc≥0.35",
    reg_cv: 0.6828,
    reg_lb: 0.70,
    reg_lb_err: 0.010,
    reg_lb_date: dt(2026, 12, 20, 13, 4),
    clf_cv: 0.5163,
    clf_lb: 0.41,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 20, 13, 5),
  ),
  (
    date: dt(2026, 12, 22, 18, 29),
    name: "2026-12-22-autoresearch (ckpt 1: 2026 TFMs + Mega OA)",
    cv: "7-fold Butina novel",
    reg_cv: 0.7249,
    reg_lb: 0.68,
    reg_lb_err: 0.010,
    reg_lb_date: dt(2026, 12, 22, 18, 31),
    clf_cv: 0.5275,
    clf_lb: 0.39,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 22, 18, 31),
  ),
  (
    date: dt(2026, 12, 23, 6, 15),
    name: "2026-12-22-autoresearch (ckpt 2: Boltz-2 5pk + TL1p-Resid + BayesMCC)",
    cv: "7-fold Butina novel",
    reg_cv: 0.7225,
    reg_lb: 0.68,
    reg_lb_err: 0.010,
    reg_lb_date: dt(2026, 12, 23, 8, 7),
    clf_cv: 0.5145,
    clf_lb: 0.43,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 23, 8, 7),
  ),
  (
    date: dt(2026, 12, 23, 20, 25),
    name: "2026-12-22-autoresearch (ckpt 3: Boltz-2 12pk + Wave2 Ext + AtomAttn + GraphGPS)",
    cv: "7-fold Butina novel",
    reg_cv: 0.7189,
    reg_lb: 0.67,
    reg_lb_err: 0.010,
    reg_lb_date: dt(2026, 12, 23, 20, 27),
    clf_cv: 0.5146,
    clf_lb: 0.45,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 23, 20, 27),
  ),
  (
    date: dt(2026, 12, 24, 10, 6),
    name: "2026-12-22-autoresearch (ckpt 4: 15pk Boltz-2 + Chai-1 + Ext-UniMol2 + QT(normal) + 2-Pillar)",
    cv: "7-fold Butina novel",
    reg_cv: 0.7139,
    reg_lb: 0.67,
    reg_lb_err: 0.010,
    reg_lb_date: dt(2026, 12, 24, 10, 14),
    clf_cv: 0.5247,
    clf_lb: 0.44,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 24, 10, 14),
  ),
  (
    date: dt(2026, 12, 24, 21, 43),
    name: "2026-12-22-autoresearch (ckpt 5: Wave-E Chai-1 3pk + 84 3D-Phys + sym50 UPGMA5F TabFM-L2 + 7F)",
    cv: "7-fold Butina novel",
    reg_cv: 0.7131,
    reg_lb: 0.67,
    reg_lb_err: 0.010,
    reg_lb_date: dt(2026, 12, 24, 22, 18),
    clf_cv: 0.5272,
    clf_lb: 0.44,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 24, 22, 19),
  ),
  (
    date: dt(2026, 12, 25, 10, 48),
    name: "2026-12-22-autoresearch (ckpt 6: Clean Minimal Single Causilo 1.5 — 2D + FoundMol + CoFold + cf85)",
    cv: "7-fold UPGMA TestIW",
    reg_cv: 0.6965,
    reg_lb: 0.68,
    reg_lb_err: 0.011,
    reg_lb_date: dt(2026, 12, 25, 10, 55),
    clf_cv: 0.4989,
    clf_lb: 0.42,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 25, 10, 55),
  ),
  (
    date: dt(2026, 12, 25, 14, 25),
    name: "2026-12-22-autoresearch (ckpt 7: Zero-Meta Ckpt#3 Restart — cf85 Non-QT + 5pk Chai-1 + E2E v2 + Full Refit)",
    cv: "7-fold Butina novel",
    reg_cv: 0.7188,
    reg_lb: 0.68,
    reg_lb_err: 0.010,
    reg_lb_date: dt(2026, 12, 26, 4, 54),
    clf_cv: 0.5435,
    clf_lb: 0.44,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 26, 4, 54),
  ),
  (
    date: dt(2026, 12, 26, 11, 15),
    name: "2026-12-25-coadd-chembl37 (419k×145 CO-ADD + ChEMBL-37 cf85 — discarded under >=0.01 bar)",
    cv: "7-fold Butina novel",
    reg_cv: 0.7194,
    reg_lb: none,
    reg_lb_err: none,
    reg_lb_date: none,
    clf_cv: 0.5404,
    clf_lb: none,
    clf_lb_err: none,
    clf_lb_date: none,
  ),
  (
    date: dt(2026, 12, 27, 5, 25),
    name: "2026-12-22-autoresearch (ckpt 3 restored: retrained best baseline — we pick the best we had)",
    cv: "7-fold Butina novel",
    reg_cv: 0.7178,
    reg_lb: 0.66,
    reg_lb_err: 0.010,
    reg_lb_date: dt(2026, 12, 27, 5, 30),
    clf_cv: 0.5115,
    clf_lb: 0.44,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 27, 5, 30),
  ),
  (
    date: dt(2026, 12, 27, 10, 35),
    name: "2026-12-25-coadd-chembl37 (Option A: replace 5 >=0.01 legs on ckpt 3, linear metamodel)",
    cv: "7-fold Butina novel",
    reg_cv: 0.7162,
    reg_lb: none,
    reg_lb_err: none,
    reg_lb_date: none,
    clf_cv: 0.5186,
    clf_lb: none,
    clf_lb_err: none,
    clf_lb_date: none,
  ),
  (
    date: dt(2026, 12, 27, 19, 57),
    name: "2026-12-27-checkpoint3-upgrades (4 >=0.01 3D+selective nov35 legs — regressed vs ckpt 3 on LB)",
    cv: "7-fold Butina novel",
    reg_cv: 0.7149,
    reg_lb: 0.67,
    reg_lb_err: 0.010,
    reg_lb_date: dt(2026, 12, 27, 20, 1),
    clf_cv: 0.5197,
    clf_lb: 0.43,
    clf_lb_err: 0.022,
    clf_lb_date: dt(2026, 12, 27, 20, 1),
  ),
)

// ── Helpers ──────────────────────────────────────────────────────────────────
#let fmt(val, digits: 4) = {
  if val == none { return "—" }
  let s = str(calc.round(val, digits: digits))
  if not s.contains(".") { s = s + "." }
  let frac = s.split(".").at(1)
  s + "0" * calc.max(0, digits - frac.len())
}

#let fmt-lb(val, err) = {
  if val == none { return "—" }
  fmt(val, digits: 2) + " ± " + str(err)
}

#let pareto-stair(xs, ys, minimize: true, end-x: none) = {
  let px = ()
  let py = ()
  let best = none
  for (x, y) in xs.zip(ys) {
    if best == none or (minimize and y < best) or (not minimize and y > best) {
      best = y
    }
    px.push(x)
    py.push(best)
  }
  if end-x != none and px.len() > 0 and px.last() != end-x {
    px.push(end-x)
    py.push(best)
  }
  (px, py)
}

#let latest-date = {
  let m = none
  for e in experiments {
    for d in (e.date, e.reg_lb_date, e.clf_lb_date) {
      if d != none and (m == none or d > m) { m = d }
    }
  }
  m
}

// Extract Track 1 (MA-RAE ↓) & Track 2 (MCC ↑) series
#let reg-cv-rows = experiments.filter(e => e.reg_cv != none)
#let reg-lb-rows = experiments.filter(e => e.reg_lb != none)
#let clf-cv-rows = experiments.filter(e => e.clf_cv != none)
#let clf-lb-rows = experiments.filter(e => e.clf_lb != none)

#let best-reg-cv = calc.min(..reg-cv-rows.map(e => e.reg_cv))
#let best-reg-lb = calc.min(..reg-lb-rows.map(e => e.reg_lb))
#let best-clf-cv = calc.max(..clf-cv-rows.map(e => e.clf_cv))
#let best-clf-lb = calc.max(..clf-lb-rows.map(e => e.clf_lb))

#let (reg-cv-px, reg-cv-py) = pareto-stair(
  reg-cv-rows.map(e => e.date),
  reg-cv-rows.map(e => e.reg_cv),
  minimize: true,
  end-x: latest-date,
)
#let (reg-lb-px, reg-lb-py) = pareto-stair(
  reg-lb-rows.map(e => e.reg_lb_date),
  reg-lb-rows.map(e => e.reg_lb),
  minimize: true,
  end-x: latest-date,
)
#let (clf-cv-px, clf-cv-py) = pareto-stair(
  clf-cv-rows.map(e => e.date),
  clf-cv-rows.map(e => e.clf_cv),
  minimize: false,
  end-x: latest-date,
)
#let (clf-lb-px, clf-lb-py) = pareto-stair(
  clf-lb-rows.map(e => e.clf_lb_date),
  clf-lb-rows.map(e => e.clf_lb),
  minimize: false,
  end-x: latest-date,
)

#let col-cv = rgb("#0d9488")
#let col-lb = rgb("#d97706")

// ── Document Header ──────────────────────────────────────────────────────────
#text(size: 15pt, weight: "bold")[OpenADMET × Phare Bio — Experiment Progress]
#v(2pt)
#text(size: 8.5pt, fill: rgb("#475569"))[
  Track 1: ADME & RPTEC Regression (`MA-RAE` ↓) · Track 2: `hERG_Tier` Classification (`MCC` ↑) · Timestamps in UTC
]
#v(8pt)

// ── Progress Table ───────────────────────────────────────────────────────────
#table(
  columns: (auto, 1fr, auto, auto, auto, auto, auto),
  inset: (x: 6pt, y: 4.5pt),
  align: (left, left, left, right, right, right, right),
  stroke: (x, y) => (
    bottom: if y == 0 { 1pt + rgb("#334155") } else { 0.4pt + rgb("#e2e8f0") },
    top: if y == 0 { 1pt + rgb("#334155") } else { none },
  ),
  fill: (_, y) => if y == 0 { rgb("#f1f5f9") } else if calc.odd(y) { white } else { rgb("#f8fafc") },
  table.header(
    [*Date (UTC)*],
    [*Experiment*],
    [*CV*],
    [*T1 CV (↓)*],
    [*T1 LB (↓)*],
    [*T2 CV (↑)*],
    [*T2 LB (↑)*],
  ),
  ..experiments.map(e => {
    let reg-cv-cell = if e.reg_cv == best-reg-cv { strong(text(fill: col-cv, fmt(e.reg_cv))) } else { fmt(e.reg_cv) }
    let reg-lb-cell = if e.reg_lb == best-reg-lb { strong(text(fill: col-lb, fmt-lb(e.reg_lb, e.reg_lb_err))) } else { fmt-lb(e.reg_lb, e.reg_lb_err) }
    let clf-cv-cell = if e.clf_cv == best-clf-cv { strong(text(fill: col-cv, fmt(e.clf_cv))) } else { fmt(e.clf_cv) }
    let clf-lb-cell = if e.clf_lb == best-clf-lb { strong(text(fill: col-lb, fmt-lb(e.clf_lb, e.clf_lb_err))) } else { fmt-lb(e.clf_lb, e.clf_lb_err) }
    (
      e.date.display("[month]-[day] [hour]:[minute]"),
      raw(e.name),
      e.cv,
      reg-cv-cell,
      reg-lb-cell,
      clf-cv-cell,
      clf-lb-cell,
    )
  }).flatten()
)

#v(10pt)

// ── Track 1 Plot (MA-RAE ↓) ──────────────────────────────────────────────────
#align(center)[
  #lq.diagram(
    width: 15.6cm,
    height: 5.8cm,
    title: [Track 1 — ADME & RPTEC Regression (`MA-RAE`, lower is better)],
    xlabel: [Date (UTC)],
    ylabel: [MA-RAE (↓)],
    ylim: (0.64, 0.84),
    legend: (
      position: top + right,
      fill: white.transparentize(10%),
      stroke: 0.5pt + rgb("#cbd5e1"),
      radius: 2pt,
    ),
    lq.plot(
      reg-cv-px,
      reg-cv-py,
      step: end,
      mark: none,
      stroke: (paint: col-cv, thickness: 1.6pt),
      label: [Exp CV Pareto],
    ),
    lq.plot(
      reg-cv-rows.map(e => e.date),
      reg-cv-rows.map(e => e.reg_cv),
      stroke: none,
      mark: "o",
      mark-size: 5.5pt,
      color: col-cv,
      label: [Exp CV],
    ),
    lq.plot(
      reg-lb-px,
      reg-lb-py,
      step: end,
      mark: none,
      stroke: (paint: col-lb, thickness: 1.6pt, dash: "dashed"),
      label: [LB Pareto],
    ),
    lq.plot(
      reg-lb-rows.map(e => e.reg_lb_date),
      reg-lb-rows.map(e => e.reg_lb),
      yerr: reg-lb-rows.map(e => e.reg_lb_err),
      stroke: none,
      mark: "d",
      mark-size: 6.5pt,
      color: col-lb,
      label: [Public LB (± SD)],
    ),
  )
]

#v(8pt)

// ── Track 2 Plot (MCC ↑) ─────────────────────────────────────────────────────
#align(center)[
  #lq.diagram(
    width: 15.6cm,
    height: 5.8cm,
    title: [Track 2 — `hERG_Tier` Classification (`MCC`, higher is better)],
    xlabel: [Date (UTC)],
    ylabel: [MCC (↑)],
    ylim: (0.31, 0.59),
    legend: (
      position: left + top,
      fill: white.transparentize(10%),
      stroke: 0.5pt + rgb("#cbd5e1"),
      radius: 2pt,
    ),
    lq.plot(
      clf-cv-px,
      clf-cv-py,
      step: end,
      mark: none,
      stroke: (paint: col-cv, thickness: 1.6pt),
      label: [Exp CV Pareto],
    ),
    lq.plot(
      clf-cv-rows.map(e => e.date),
      clf-cv-rows.map(e => e.clf_cv),
      stroke: none,
      mark: "o",
      mark-size: 5.5pt,
      color: col-cv,
      label: [Exp CV],
    ),
    lq.plot(
      clf-lb-px,
      clf-lb-py,
      step: end,
      mark: none,
      stroke: (paint: col-lb, thickness: 1.6pt, dash: "dashed"),
      label: [LB Pareto],
    ),
    lq.plot(
      clf-lb-rows.map(e => e.clf_lb_date),
      clf-lb-rows.map(e => e.clf_lb),
      yerr: clf-lb-rows.map(e => e.clf_lb_err),
      stroke: none,
      mark: "d",
      mark-size: 6.5pt,
      color: col-lb,
      label: [Public LB (± SD)],
    ),
  )
]

#v(4pt)
#text(size: 7.8pt, fill: rgb("#64748b"))[
  _Note:_ Experiments up to `2026-12-16-autogluon-multifamily-ensemble` use the frozen 5-fold Murcko scaffold split; `2026-12-16-autogluon-abstractmodel-ensemble` and `2026-12-16-protein-similarity-sand-drugclip` use AutoGluon's internal 8-fold CV (~0.03–0.06 MA-RAE easier in absolute terms). `2026-12-22-autoresearch` uses the strictly non-leaking 7-fold pure-novel Taylor–Butina split (`0%` published in val, `Tc < 0.35`, zero outer-val peeking; ~0.045 harder than blind LB).
]
