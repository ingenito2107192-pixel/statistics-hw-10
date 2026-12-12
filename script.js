/* Statistics homework: GBM vs OU, Multinomial -> Poisson, Markov and Chebyshev. No libraries. */
(function () {
  "use strict";

  /* ================= Mathematics ================= */
  function mulberry32(seed) {
    let t = seed >>> 0;
    return function () {
      t = (t + 0x6D2B79F5) >>> 0;
      let r = Math.imul(t ^ (t >>> 15), 1 | t);
      r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
      return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gaussian(rng) {            // Box-Muller
    return Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
  }

  /* Simulate both processes with the SAME shocks */
  function simulate(p) {
    const rng = mulberry32(p.seed), dt = p.T / p.N, keep = Math.min(30, p.M);
    const G = [], O = [];
    const sumG = new Float64Array(p.N + 1), sqG = new Float64Array(p.N + 1);
    const sumO = new Float64Array(p.N + 1), sqO = new Float64Array(p.N + 1);
    const endG = new Float64Array(p.M), endO = new Float64Array(p.M);
    const gDrift = (p.mu - p.sg * p.sg / 2) * dt, gVol = p.sg * Math.sqrt(dt);
    const decay = Math.exp(-p.th * dt);
    const oVol = p.so * Math.sqrt((1 - decay * decay) / (2 * p.th));
    const exact = p.method === "exact";
    let negG = 0, negO = 0;
    for (let j = 0; j < p.M; j++) {
      let s = p.s0, x = p.x0;
      const pg = j < keep ? [s] : null, po = j < keep ? [x] : null;
      for (let k = 0; k <= p.N; k++) {
        if (k > 0) {
          const z = gaussian(rng);
          if (exact) {
            s = s * Math.exp(gDrift + gVol * z);
            x = p.m + (x - p.m) * decay + oVol * z;
          } else {
            s = s + p.mu * s * dt + gVol * s * z;
            x = x + p.th * (p.m - x) * dt + p.so * Math.sqrt(dt) * z;
          }
          if (pg) { pg.push(s); po.push(x); }
        }
        sumG[k] += s; sqG[k] += s * s; sumO[k] += x; sqO[k] += x * x;
      }
      endG[j] = s; endO[j] = x;
      if (s < 0) negG++;
      if (x < 0) negO++;
      if (pg) { G.push(pg); O.push(po); }
    }
    const variance = (sum, sq) => Array.from(sum, (v, k) => Math.max(0, (sq[k] - v * v / p.M) / (p.M - 1)));
    return {
      dt, G, O, endG, endO, negG: negG / p.M, negO: negO / p.M,
      meanG: Array.from(sumG, v => v / p.M), meanO: Array.from(sumO, v => v / p.M),
      varG: variance(sumG, sqG), varO: variance(sumO, sqO)
    };
  }
  const gbmMean = (p, t) => p.s0 * Math.exp(p.mu * t);
  const gbmVar = (p, t) => p.s0 * p.s0 * Math.exp(2 * p.mu * t) * (Math.exp(p.sg * p.sg * t) - 1);
  const ouMean = (p, t) => p.m + (p.x0 - p.m) * Math.exp(-p.th * t);
  const ouVar = (p, t) => p.so * p.so * (1 - Math.exp(-2 * p.th * t)) / (2 * p.th);

  /* Multinomial marginals are binomial: computed with a stable recursion */
  function binomPmf(n, q, K) {
    const out = [Math.exp(n * Math.log1p(-q))];
    for (let x = 1; x <= K; x++) out.push(x > n ? 0 : out[x - 1] * (n - x + 1) / x * q / (1 - q));
    return out;
  }
  function poisPmf(l, K) {
    const out = [Math.exp(-l)];
    for (let x = 1; x <= K; x++) out.push(out[x - 1] * l / x);
    return out;
  }
  /* Total variation between (X1,X2) of the multinomial and the two independent Poissons.
     Uses P(x1,x2) = P(X1=x1) * P(X2=x2 | X1=x1), where the conditional law is binomial. */
  function tvMultinomial(n, l1, l2) {
    const K = 40, p1 = l1 / n, p2 = l2 / n;
    const m1 = binomPmf(n, p1, K), q1 = poisPmf(l1, K), q2 = poisPmf(l2, K);
    let diff = 0, massP = 0, massQ = 0;
    for (let x = 0; x <= K; x++) {
      const m2 = x <= n ? binomPmf(n - x, p2 / (1 - p1), K) : null;
      for (let y = 0; y <= K; y++) {
        const P = m2 ? m1[x] * m2[y] : 0, Q = q1[x] * q2[y];
        diff += Math.abs(P - Q); massP += P; massQ += Q;
      }
    }
    return (diff + Math.max(0, 1 - massP) + Math.max(0, 1 - massQ)) / 2;
  }

  /* Distributions for the inequalities: exact tails */
  function discrete(values, probs) {
    const mean = values.reduce((s, v, i) => s + v * probs[i], 0);
    const sd = Math.sqrt(values.reduce((s, v, i) => s + (v - mean) ** 2 * probs[i], 0));
    const sum = test => values.reduce((s, v, i) => s + (test(v) ? probs[i] : 0), 0);
    return {
      mean, sd,
      upper: a => sum(v => v >= a - 1e-9),
      two: e => sum(v => Math.abs(v - mean) >= e - 1e-9)
    };
  }
  const po = poisPmf(3, 60);
  const DIST = {
    exp: { mean: 1, sd: 1, upper: a => Math.exp(-a), two: e => Math.exp(-(1 + e)) + (e < 1 ? 1 - Math.exp(-(1 - e)) : 0) },
    uni: { mean: 1, sd: 1 / Math.sqrt(3), upper: a => Math.max(0, Math.min(1, (2 - a) / 2)), two: e => Math.max(0, 1 - e) },
    poi: discrete(po.map((_, i) => i), po),
    tm: discrete([0, 4], [0.75, 0.25]),
    tc: discrete([-2, 0, 2], [0.125, 0.75, 0.125])
  };

  if (typeof module !== "undefined") {
    module.exports = { simulate, gbmMean, gbmVar, ouMean, ouVar, binomPmf, poisPmf, tvMultinomial, DIST };
  }
  if (typeof document === "undefined") return;

  /* ================= Drawing ================= */
  const $ = id => document.getElementById(id);
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const fmt = v => {
    const a = Math.abs(v);
    if (a === 0) return "0";
    if (a >= 1e5 || a < 1e-3) return v.toExponential(1);
    return String(Number(v.toPrecision(3)));
  };

  function frame(id, x0, x1, y0, y1, opt) {
    opt = opt || {};
    const c = $(id), dpr = window.devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
    c.width = W * dpr; c.height = H * dpr;
    const g = c.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (y1 <= y0) y1 = y0 + 1;
    const L = 54, R = 12, T = 8, B = 34, w = W - L - R, h = H - T - B;
    const X = v => L + (v - x0) / (x1 - x0) * w, Y = v => T + h - (v - y0) / (y1 - y0) * h;
    g.font = "11px " + css("--font-mono"); g.strokeStyle = css("--line"); g.fillStyle = css("--muted");
    for (let i = 0; i <= 4; i++) {
      const xv = x0 + (x1 - x0) * i / 4, yv = y0 + (y1 - y0) * i / 4;
      g.beginPath(); g.moveTo(L, Y(yv)); g.lineTo(L + w, Y(yv)); g.stroke();
      g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(fmt(opt.logY ? 10 ** yv : yv), L - 6, Y(yv));
      g.textAlign = i === 4 ? "right" : "center"; g.textBaseline = "top";
      g.fillText(fmt(opt.logX ? Math.round(10 ** xv) : xv), X(xv), T + h + 6);
    }
    g.textAlign = "center"; g.fillText(opt.xlabel || "", L + w / 2, T + h + 20);

    const clip = draw => { g.save(); g.beginPath(); g.rect(L, T - 4, w + 4, h + 8); g.clip(); draw(); g.restore(); };
    return {
      line(xs, ys, color, width, dash, alpha) {
        clip(() => {
          g.strokeStyle = color; g.lineWidth = width || 2; g.globalAlpha = alpha || 1; g.setLineDash(dash || []);
          g.beginPath();
          xs.forEach((x, i) => i ? g.lineTo(X(x), Y(ys[i])) : g.moveTo(X(x), Y(ys[i])));
          g.stroke();
        });
      },
      bar(a, b, v, color) {
        clip(() => { g.fillStyle = color; g.globalAlpha = 0.45; g.fillRect(X(a), Y(v), Math.max(1, X(b) - X(a) - 1), Y(y0) - Y(v)); });
      },
      dot(x, y, color, r) {
        clip(() => { g.fillStyle = color; g.beginPath(); g.arc(X(x), Y(y), r || 4, 0, 2 * Math.PI); g.fill(); });
      }
    };
  }

  /* ================= Exercise 1 ================= */
  let sim = null, par = null;

  function readParams() {
    const num = id => Number($(id).value);
    const p = {};
    ["T", "N", "M", "seed", "s0", "mu", "sg", "x0", "m", "th", "so"].forEach(k => { p[k] = num(k); });
    p.method = $("method").value;
    p.N = Math.round(p.N); p.M = Math.round(p.M);
    return p;
  }

  function runSim() {
    $("simerr").textContent = "";
    if (!$("simform").checkValidity()) { $("simerr").textContent = "Some values are out of range. Check the highlighted fields."; $("simform").reportValidity(); return; }
    par = readParams();
    if (par.method === "euler" && par.th * par.T / par.N >= 2) { $("simerr").textContent = "Euler–Maruyama is unstable when θΔt ≥ 2. Use more steps."; return; }
    sim = simulate(par);
    drawSim();
  }

  function hist(id, data, density, color) {
    const sorted = Array.from(data).sort((a, b) => a - b);
    let lo = sorted[0], hi = sorted[Math.floor(0.995 * (sorted.length - 1))];
    if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
    const bins = 40, bw = (hi - lo) / bins, count = new Array(bins).fill(0);
    data.forEach(v => { const i = Math.floor((v - lo) / bw); if (i >= 0 && i < bins) count[i]++; });
    const dens = count.map(c => c / (data.length * bw));
    const xs = Array.from({ length: 201 }, (_, i) => lo + (hi - lo) * i / 200), ys = xs.map(density);
    const top = Math.max(...dens, ...ys.filter(Number.isFinite)) * 1.1;
    const f = frame(id, lo, hi, 0, top, { xlabel: "value at T" });
    dens.forEach((d, i) => f.bar(lo + i * bw, lo + (i + 1) * bw, d, color));
    f.line(xs, ys, color, 2.5);
  }
  const normalPdf = (x, m, v) => v > 0 ? Math.exp(-((x - m) ** 2) / (2 * v)) / Math.sqrt(2 * Math.PI * v) : 0;

  function drawSim() {
    if (!sim) return;
    const p = par, c1 = css("--accent"), c2 = css("--accent2"), muted = css("--muted");
    const t = Array.from({ length: p.N + 1 }, (_, k) => k * sim.dt);
    const all = sim.G.flat().concat(sim.O.flat());
    let lo = Math.min(...all), hi = Math.max(...all);
    const pad = (hi - lo) * 0.05 || 1; lo -= pad; hi += pad;

    const one = frame("cOne", 0, p.T, Math.min(...sim.G[0], ...sim.O[0], p.m) - pad / 2, Math.max(...sim.G[0], ...sim.O[0], p.m) + pad / 2, { xlabel: "time t" });
    one.line([0, p.T], [p.m, p.m], muted, 1.5, [6, 4]);
    one.line(t, sim.G[0], c1, 1.8);
    one.line(t, sim.O[0], c2, 1.8);

    [["cG", sim.G, c1, gbmMean], ["cO", sim.O, c2, ouMean]].forEach(([id, paths, col, mean]) => {
      const f = frame(id, 0, p.T, lo, hi, { xlabel: "time t" });
      paths.forEach(path => f.line(t, path, col, 1, null, 0.35));
      f.line(t, t.map(s => mean(p, s)), css("--ink"), 2.5);
    });

    const vg = t.map(s => gbmVar(p, s)), vo = t.map(s => ouVar(p, s));
    /* log scale: the two variances can differ by orders of magnitude */
    const lg = v => Math.log10(Math.max(v, 1e-12));
    const pos = vg.concat(vo, sim.varG, sim.varO).filter(v => v > 1e-12);
    const top = pos.length ? Math.max(...pos) : 1;
    const bot = Math.max(top / 1e5, pos.length ? Math.min(...vg.slice(1), ...vo.slice(1)) : 0.1);
    const v = frame("cV", 0, p.T, lg(bot), lg(top * 1.5), { logY: true, xlabel: "time t (variance on log scale)" });
    const tt = t.slice(1);
    v.line(tt, sim.varG.slice(1).map(lg), c1, 2);
    v.line(tt, sim.varO.slice(1).map(lg), c2, 2);
    v.line(tt, vg.slice(1).map(lg), c1, 2, [6, 4]);
    v.line(tt, vo.slice(1).map(lg), c2, 2, [6, 4]);

    const sig2 = p.sg * p.sg * p.T, muln = Math.log(p.s0) + (p.mu - p.sg * p.sg / 2) * p.T;
    hist("hG", sim.endG, x => (x > 0 && sig2 > 0) ? normalPdf(Math.log(x), muln, sig2) / x : 0, c1);
    hist("hO", sim.endO, x => normalPdf(x, ouMean(p, p.T), ouVar(p, p.T)), c2);

    const median = arr => { const s = Array.from(arr).sort((a, b) => a - b), n = s.length; return (s[(n - 1) >> 1] + s[n >> 1]) / 2; };
    const rows = [
      ["Mean", sim.meanG[p.N], gbmMean(p, p.T), sim.meanO[p.N], ouMean(p, p.T)],
      ["Variance", sim.varG[p.N], gbmVar(p, p.T), sim.varO[p.N], ouVar(p, p.T)],
      ["Median", median(sim.endG), p.s0 * Math.exp((p.mu - p.sg * p.sg / 2) * p.T), median(sim.endO), ouMean(p, p.T)],
      ["Share of negative values", sim.negG, 0, sim.negO, ouVar(p, p.T) > 0 ? phi(-ouMean(p, p.T) / Math.sqrt(ouVar(p, p.T))) : (ouMean(p, p.T) < 0 ? 1 : 0)]
    ];
    $("simtab").innerHTML = "<thead><tr><th></th><th>GBM sim.</th><th>GBM theory</th><th>OU sim.</th><th>OU theory</th></tr></thead><tbody>" +
      rows.map(r => "<tr><td>" + r[0] + "</td>" + r.slice(1).map(x => "<td>" + fmt(x) + "</td>").join("") + "</tr>").join("") +
      "<tr><td>OU half-life ln 2/θ</td><td></td><td></td><td></td><td>" + fmt(Math.LN2 / p.th) + "</td></tr>" +
      "<tr><td>OU stationary variance σ²/2θ</td><td></td><td></td><td></td><td>" + fmt(p.so * p.so / (2 * p.th)) + "</td></tr></tbody>";
  }
  function phi(z) {                   // standard normal CDF, numerical integration
    if (z < -8) return 0;
    const n = 400, h = (z + 8) / n;
    let s = normalPdf(-8, 0, 1) + normalPdf(z, 0, 1);
    for (let i = 1; i < n; i++) s += (i % 2 ? 4 : 2) * normalPdf(-8 + i * h, 0, 1);
    return s * h / 3;
  }

  /* ================= Exercise 2 ================= */
  function drawPoisson() {
    const l1 = +$("l1").value, l2 = +$("l2").value;
    const n = Math.max(Math.ceil(l1 + l2) + 1, Math.round(10 ** +$("nl").value));
    $("ol1").textContent = l1.toFixed(1); $("ol2").textContent = l2.toFixed(1); $("on").textContent = n;
    const c1 = css("--accent"), c2 = css("--accent2");
    const K = Math.ceil(l1 + 4 * Math.sqrt(l1) + 1);
    const B = binomPmf(n, l1 / n, K), P = poisPmf(l1, K);
    const f = frame("cPm", -0.6, K + 0.6, 0, Math.max(...B, ...P) * 1.1, { xlabel: "x₁" });
    B.forEach((v, x) => f.bar(x - 0.4, x + 0.4, v, c1));
    P.forEach((v, x) => f.dot(x, v, c2));

    const lmin = Math.log10(Math.ceil(l1 + l2) + 1);
    const logs = Array.from({ length: 30 }, (_, i) => lmin + (4 - lmin) * i / 29);
    const ns = logs.map(a => Math.round(10 ** a));
    const tv = ns.map(m => tvMultinomial(m, l1, l2)), bound = ns.map(m => Math.min(1, (l1 + l2) ** 2 / m));
    const g = frame("cTV", lmin, 4, Math.log10(Math.min(...tv)) - 0.2, 0, { logX: true, logY: true, xlabel: "n" });
    g.line(logs, tv.map(Math.log10), c1, 2.5);
    g.line(logs, bound.map(Math.log10), css("--muted"), 2, [6, 4]);
    const now = tvMultinomial(n, l1, l2);
    g.dot(Math.log10(n), Math.log10(now), c2, 5);
    $("tvtext").innerHTML = "n = <b>" + n + "</b>: total variation distance <b>" + fmt(now) + "</b>, Le Cam bound Λ²/n = " + fmt((l1 + l2) ** 2 / n) +
      (((l1 + l2) ** 2 / n) >= 1 ? " (not informative yet)" : "") + ". The distance decays like 1/n (dashed line: the bound).";
  }

  /* ================= Exercise 3 ================= */
  function drawIneq() {
    const d = DIST[$("dist").value], a = +$("a").value, k = +$("k").value;
    $("oa").textContent = a.toFixed(1); $("ok").textContent = k.toFixed(1);
    const c1 = css("--accent"), c2 = css("--accent2");
    const nonneg = $("dist").value !== "tc";
    $("capM").textContent = nonneg ? "Markov: true tail P(X ≥ a) (solid) and E[X]/a (dashed), capped at 1." : "Markov does not apply: this X takes negative values.";
    const as = Array.from({ length: 781 }, (_, i) => 0.2 + 7.8 * i / 780);
    const f = frame("cM", 0.2, 8, 0, 1.05, { xlabel: "a" });
    if (nonneg) {
      f.line(as, as.map(d.upper), c1, 2.5);
      f.line(as, as.map(x => Math.min(1, d.mean / x)), c2, 2, [6, 4]);
      f.dot(a, d.upper(a), c1, 5);
    }
    const ks = Array.from({ length: 701 }, (_, i) => 0.5 + 3.5 * i / 700);
    const h = frame("cC", 0.5, 4, 0, 1.05, { xlabel: "k" });
    h.line(ks, ks.map(x => d.two(x * d.sd)), c1, 2.5);
    h.line(ks, ks.map(x => Math.min(1, 1 / (x * x))), c2, 2, [6, 4]);
    h.dot(k, d.two(k * d.sd), c1, 5);
    const mk = nonneg ? "Markov at a = " + a.toFixed(1) + ": true " + fmt(d.upper(a)) + " ≤ bound " + fmt(Math.min(1, d.mean / a)) + ". " : "";
    $("ineqtext").textContent = mk + "Chebyshev at k = " + k.toFixed(1) + ": true " + fmt(d.two(k * d.sd)) + " ≤ bound " + fmt(Math.min(1, 1 / (k * k))) +
      ". Here μ = " + fmt(d.mean) + " and σ = " + fmt(d.sd) + ".";
  }

  /* ================= Events ================= */
  $("simform").addEventListener("submit", e => { e.preventDefault(); runSim(); });
  $("method").addEventListener("change", runSim);
  $("newseed").addEventListener("click", () => { $("seed").value = Math.floor(Math.random() * 1e6); runSim(); });
  $("far").addEventListener("click", () => { $("x0").value = 160; runSim(); });
  ["l1", "l2", "nl"].forEach(id => $(id).addEventListener("input", drawPoisson));
  ["a", "k"].forEach(id => $(id).addEventListener("input", drawIneq));
  $("dist").addEventListener("change", drawIneq);

  function redraw() { drawSim(); drawPoisson(); drawIneq(); }
  $("theme").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    redraw();
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
  let timer;
  window.addEventListener("resize", () => { clearTimeout(timer); timer = setTimeout(redraw, 150); });

  runSim(); drawPoisson(); drawIneq();
})();
