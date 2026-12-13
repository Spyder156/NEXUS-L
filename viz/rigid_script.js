/* page-specific code for the rigid / friction results page (helpers come from page_template.html) */
const ser = () => ({ a: css("--s1"), b: css("--s2"), c: css("--s3"), ref: css("--ref") });

/* ================================================================== PART A: friction */
(function () {
  const F = D.fric, C = ser();
  setText("[data-f-n]", F.n_eps);
  const near = (xs, xv) => xs.reduce((b, v, j) => Math.abs(v - xv) < Math.abs(xs[b] - xv) ? j : b, 0);
  const two = (id, xs, ys1, ys2, o) => lineChart(document.getElementById(id), Object.assign({
    w: 420, h: 290, margin: { l: 52 }, base: 0,
    series: [{ xs, ys: ys2, color: C.b }, { kind: "dots", xs, ys: ys2, color: C.b }, { xs, ys: ys1, color: C.a }, { kind: "dots", xs, ys: ys1, color: C.a }],
    hover: xv => { const i = near(xs, xv); return { x: xs[i], head: o.head(xs[i]), rows: [{ color: C.a, value: ys1[i].toFixed(3), label: "NEXUS + friction" }, { color: C.b, value: ys2[i].toFixed(3), label: "original NEXUS" }] }; },
  }, o));
  two("f-h", F.horizons, F.re.prox_last, F.re.none_best, { x: [4, 50], y: [0, 0.5], yTicks: [0, 0.1, 0.2, 0.3, 0.4, 0.5], yFmt: v => v.toFixed(1), xTicks: [6, 12, 24, 48], xLabel: "frames ahead (24 per second)", yLabel: "position error", head: x => `${x} frames ahead` });
  two("f-mu", F.mus, F.re48_mu.prox_last, F.re48_mu.none_best, { x: [-0.04, 0.84], y: [0, 0.6], yTicks: [0, 0.2, 0.4, 0.6], yFmt: v => v.toFixed(1), xTicks: F.mus, xFmt: v => v, xLabel: "floor friction μ", yLabel: "error after 48 frames", head: m => `μ = ${m} (${F.n_mu[F.mus.indexOf(m)]} episodes)` });
  const ab = [{ color: C.a, label: "NEXUS + friction" }, { color: C.b, label: "original NEXUS" }];
  legend("f-h-legend", ab); legend("f-mu-legend", ab);
  const P = F.probe; P.mu = P.mu.map(m => Math.round(m * 100) / 100);
  lineChart(document.getElementById("f-probe"), {
    w: 420, h: 290, margin: { l: 52 }, x: [-0.04, 0.84], y: [0, 2.2], yTicks: [0, 0.5, 1, 1.5, 2], yFmt: v => v.toFixed(1), xTicks: P.mu, xFmt: v => v, xLabel: "floor friction μ", yLabel: "slide distance (units)", base: 0,
    series: [{ xs: P.mu, ys: P.truth, color: C.ref, dash: true }, { xs: P.mu, ys: P.none, color: C.b }, { kind: "dots", xs: P.mu, ys: P.none, color: C.b }, { xs: P.mu, ys: P.prox, color: C.a }, { kind: "dots", xs: P.mu, ys: P.prox, color: C.a }],
    hover: xv => { const i = near(P.mu, xv); return { x: P.mu[i], head: `μ = ${P.mu[i]}`, rows: [{ color: C.ref, dash: true, value: P.truth[i].toFixed(3), label: "truth" }, { color: C.a, value: P.prox[i].toFixed(3), label: "NEXUS + friction" }, { color: C.b, value: P.none[i].toFixed(3), label: "original" }] }; },
  });
  legend("f-probe-legend", [{ color: C.ref, kind: "dash", label: "truth (simulator)" }].concat(ab));
  const ep = F.valid_loss.none.map((_, i) => i + 1);
  two("f-loss", ep, F.valid_loss.prox, F.valid_loss.none, { x: [0.5, 12.5], y: [0.8, 1.8], yTicks: [0.8, 1.2, 1.6], yFmt: v => v.toFixed(1), xTicks: [1, 4, 8, 12], xLabel: "epoch", yLabel: "validation loss", base: 0.8, head: e => `epoch ${e}` });
  legend("f-loss-legend", ab);
})();

/* ================================================================== PART B: rigid engine tests */
function poly(ctx, P, pts, fill, stroke, lw = 1.5, dash) {
  ctx.beginPath(); pts.forEach(([x, y], i) => { const [u, v] = P(x, y); i ? ctx.lineTo(u, v) : ctx.moveTo(u, v); }); ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.setLineDash(dash || []); ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); ctx.setLineDash([]); }
}
function rotRect(cx, cy, hx, hy, a) {
  const c = Math.cos(a), s = Math.sin(a);
  return [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]].map(([dx, dy]) => [cx + dx * c - dy * s, cy + dx * s + dy * c]);
}
function alpha(col, a) { return `color-mix(in srgb, ${col} ${Math.round(a * 100)}%, transparent)`; }

(function () {
  const T = D.t1;
  ["b1a", "b1b"].forEach((id, k) => {
    const run = T.runs[k], fr = run.frames;
    makePlayer(id + "-sim", id + "-player", {
      n: fr.length, aspect: 0.95, fps: run.fps,
      draw: (ctx, f, w, h) => {
        const P = view(w, h, [-0.55, 2.25, -0.75, 1.4]);
        ctx.beginPath(); const [cx, cy] = P(0, 0); ctx.arc(cx, cy, T.R * P.s, 0, 7);
        ctx.fillStyle = css("--soft"); ctx.fill(); ctx.strokeStyle = css("--ball-b-edge"); ctx.lineWidth = 1.5; ctx.stroke();
        const th = Math.acos(run.want), L = T.R + T.r + 0.22;
        ctx.setLineDash([5, 4]); ctx.strokeStyle = css("--ref"); ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(cx, cy); const [ex, ey] = P(L * Math.sin(th), L * Math.cos(th)); ctx.lineTo(ex, ey); ctx.stroke(); ctx.setLineDash([]);
        label(ctx, P, L * Math.sin(th) + 0.03, L * Math.cos(th) + 0.03, `theory: cos θ = ${run.want.toFixed(3)}`, "left");
        ctx.strokeStyle = alpha(css("--s1"), 0.35); ctx.lineWidth = 1.5; ctx.beginPath();
        for (let i = 0; i <= f; i++) { const [u, v] = P(fr[i][0], fr[i][1]); i ? ctx.lineTo(u, v) : ctx.moveTo(u, v); } ctx.stroke();
        const [bx, by, phi] = fr[f], [u, v] = P(bx, by);
        ctx.beginPath(); ctx.arc(u, v, T.r * P.s, 0, 7); ctx.fillStyle = css("--s1"); ctx.fill();
        ctx.strokeStyle = css("--surface"); ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(u, v);
        const [mx, my] = P(bx + T.r * Math.cos(phi), by + T.r * Math.sin(phi)); ctx.lineTo(mx, my); ctx.stroke();
        if (f >= run.leave_frame) {
          const [lx, ly] = P(fr[run.leave_frame][0], fr[run.leave_frame][1]);
          ctx.beginPath(); ctx.arc(lx, ly, 5, 0, 7); ctx.fillStyle = css("--s2"); ctx.fill();
          label(ctx, P, -0.5, 1.3, `left the surface at cos θ = ${run.got.toFixed(3)}  (${(100 * (run.got / run.want - 1)).toFixed(2)}%)`, "left", css("--ink"));
        } else label(ctx, P, -0.5, 1.3, `in contact, push ${fr[f][3].toFixed(2)} N`, "left", css("--ink-2"));
      },
    });
  });

  const T3 = D.t3;
  makePlayer("b3-sim", "b3-player", {
    n: T3.runs[0].frames.length, aspect: 0.62, fps: 60,
    draw: (ctx, f, w, h) => {
      const hh = h / 2;
      T3.runs.forEach((run, k) => {
        ctx.save(); ctx.translate(0, k * hh);
        const P = view(w, hh, [-0.3, 2.0, -0.08, 0.72]);
        floorLine(ctx, P, -0.3, 2.0);
        const [x, y, a] = run.frames[f];
        poly(ctx, P, rotRect(x, y, T3.half[0], T3.half[1], a), css("--s1"), css("--surface"), 1.5);
        label(ctx, P, -0.28, 0.64, `μ = ${run.mu.toFixed(2)} ${run.mu > 1 / 3 ? "(above 1/3: should tip)" : "(below 1/3: should not tip)"}`, "left", css("--ink"));
        label(ctx, P, 1.98, 0.64, `tilt ${Math.abs(a * 180 / Math.PI).toFixed(1)}°`, "right");
        ctx.restore();
        if (k) { ctx.strokeStyle = css("--hair"); ctx.beginPath(); ctx.moveTo(0, hh); ctx.lineTo(w, hh); ctx.stroke(); }
      });
    },
  });

  const T7 = D.t7;
  makePlayer("b7-sim", "b7-player", {
    n: T7.runs[0].frames.length, aspect: 0.5, fps: 60,
    draw: (ctx, f, w, h) => {
      const hh = h / 2;
      T7.runs.forEach((run, k) => {
        ctx.save(); ctx.translate(0, k * hh);
        const P = view(w, hh, [-0.2, 1.3, -0.06, 0.36]);
        floorLine(ctx, P, -0.2, 1.3);
        const [xa, xb, va, vb] = run.frames[f];
        poly(ctx, P, rotRect(xa, 0.1, 0.1, 0.1, 0), css("--s1"), css("--surface"));
        poly(ctx, P, rotRect(xb, 0.1, 0.1, 0.1, 0), css("--ball-b"), css("--ball-b-edge"));
        label(ctx, P, xa, 0.25, `A ${va.toFixed(2)}`, "center", css("--ink"));
        label(ctx, P, xb, 0.25, `B ${vb.toFixed(2)}`, "center", css("--ink"));
        label(ctx, P, -0.18, 0.32, `e = ${run.e} (velocities in m/s)`, "left");
        ctx.restore();
        if (k) { ctx.strokeStyle = css("--hair"); ctx.beginPath(); ctx.moveTo(0, hh); ctx.lineTo(w, hh); ctx.stroke(); }
      });
    },
  });

  const T6 = D.t6, C = ser(), cols = [C.a, C.b, C.c];
  const ts = T6.runs[0].y.map((_, i) => i * T6.runs[0].dt);
  const series = [];
  T6.runs.forEach((r, i) => { if (r.e > 0) series.push({ xs: [0, 1.6], ys: [r.e * r.e, r.e * r.e], color: C.ref, dash: true, w: 1 }); });
  T6.runs.forEach((r, i) => series.push({ xs: ts, ys: r.y, color: cols[i] }));
  lineChart(document.getElementById("b6"), {
    w: 420, h: 290, margin: { l: 52 }, x: [0, 1.6], y: [0, 1.05], yTicks: [0, 0.25, 0.5, 0.75, 1], yFmt: v => v.toFixed(2), xTicks: [0, 0.4, 0.8, 1.2, 1.6], xFmt: v => v + " s",
    xLabel: "time", yLabel: "height of the ball's bottom (m)", base: 0, series,
    hover: xv => { const i = Math.max(0, Math.min(ts.length - 1, Math.round(xv / T6.runs[0].dt))); return { x: ts[i], head: `t = ${ts[i].toFixed(2)} s`, rows: T6.runs.map((r, j) => ({ color: cols[j], value: r.y[i].toFixed(3) + " m", label: `e = ${r.e}` })) }; },
  });
  legend("b6-legend", T6.runs.map((r, i) => ({ color: cols[i], label: `e = ${r.e}` })).concat([{ color: C.ref, kind: "dash", label: "theory e² × 1 m" }]));

  const t2 = D.t2;
  const pct = (g, w) => `${(100 * (g / w - 1)).toFixed(1)}%`;
  const rowsT = [
    ["Ball off sphere, sliding", "leaves at cos θ = 2/3", `${T.runs[0].got.toFixed(3)} (${pct(T.runs[0].got, T.runs[0].want)})`],
    ["Ball off sphere, rolling", "leaves at cos θ = 10/17", `${T.runs[1].got.toFixed(3)} (${pct(T.runs[1].got, T.runs[1].want)})`],
    ["Kicked box stops", "v²/2μg", t2.map(r => `${pct(r.got, r.want)} (μ ${r.mu}, 1/${r.h} s)`).join(", ") + "; this is the expected time-step error v₀h/2"],
    ["Tipping", "only if μ > width/height (1/3)", "no tip at 0.25 and 0.30, tips at 0.37 and 0.45"],
    ["Torque on frictionless floor", "spin rate = F·d·t / I", "4.80000 vs 4.80000 rad/s"],
    ["Spin-down, 4 corners", "stops at ω₀ I / (μ m g r)", "0.175 vs 0.170 s (about one time step)"],
    ["Box on box at rest", "no drift", "0.13 mm in 3 s (0.34 mm at video-rate steps)"],
    ["Bounce", "rebound to e² × drop height", "0.255 vs 0.25 (e = 0.5); 1.005 vs 1.0 (e = 1)"],
    ["Two-box collision", "momentum conserved; e = 1 swaps velocities", "0.5/0.5 and 0/1 exactly, momentum 1.000000"],
    ["Finger push at video rate", "same result as a 2.5× smaller step", "203.5 vs 203.7 mm moved, 67.1° vs 66.9° turned"],
  ];
  const tb = document.getElementById("b-table");
  const hr = document.createElement("tr"); ["Test", "Known answer", "Result"].forEach(t => { const th = document.createElement("th"); th.textContent = t; hr.appendChild(th); }); tb.appendChild(hr);
  rowsT.forEach(r => { const tr = document.createElement("tr"); r.forEach(c => { const td = document.createElement("td"); td.textContent = c; tr.appendChild(td); }); tb.appendChild(tr); });
})();

/* ================================================================== PART C: MuJoCo */
(function () {
  const M = D.mj, C = ser();
  let cur = 0, player;
  const foot = (cx, cz, yawDeg, hx, hz) => {
    const t = yawDeg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
    return [[-hx, -hz], [hx, -hz], [hx, hz], [-hx, hz]].map(([a, b]) => [cx + a * c + b * s, -(cz - a * s + b * c)]);
  };
  function bounds(ep) {
    let xs = [], zs = [];
    const add = arr => arr.forEach(fr => fr.forEach((b, k) => { if (k === 0 || ep.with_b) { xs.push(b[0]); zs.push(-b[1]); } }));
    add(ep.truth); add(ep.grid); add(ep.corner);
    ep.finger.forEach(p => { xs.push(p[0]); zs.push(-p[1]); });
    const m = 0.14;
    return [Math.min(...xs) - m, Math.max(...xs) + m, Math.min(...zs) - m, Math.max(...zs) + m];
  }
  const pick = document.getElementById("mj-pick");
  M.episodes.forEach((ep, i) => {
    const b = document.createElement("button"); b.type = "button"; b.id = "mj-ep-" + i;
    b.textContent = `ep ${i + 1} · μ ${ep.mu.toFixed(2)}${ep.with_b ? " · B" : ""}`;
    b.setAttribute("aria-pressed", i === 0 ? "true" : "false");
    b.addEventListener("click", () => { cur = i; pick.querySelectorAll("button").forEach((x, j) => x.setAttribute("aria-pressed", j === i ? "true" : "false")); });
    pick.appendChild(b);
  });
  makePlayer("mj-sim", "mj-player", {
    n: M.episodes[0].truth.length, aspect: 0.62, fps: M.fps,
    draw: (ctx, f, w, h) => {
      const ep = M.episodes[cur], box = bounds(ep);
      const P = view(w, h, box);
      ctx.fillStyle = css("--soft"); ctx.fillRect(0, 0, w, h);
      const models = [["truth", null, css("--ball-b-edge")], ["grid", C.a, C.a], ["corner", C.b, C.b]];
      models.forEach(([key, , col]) => {
        [0, 1].forEach(k => {
          if (k === 1 && !ep.with_b) return;
          ctx.strokeStyle = alpha(col, 0.45); ctx.lineWidth = 1.2; ctx.beginPath();
          for (let i = 0; i <= f; i++) { const [u, v] = P(ep[key][i][k][0], -ep[key][i][k][1]); i ? ctx.lineTo(u, v) : ctx.moveTo(u, v); }
          ctx.stroke();
        });
      });
      [0, 1].forEach(k => {
        if (k === 1 && !ep.with_b) return;
        const [hx, hz] = ep.half[k];
        const tb = ep.truth[f][k];
        poly(ctx, P, foot(tb[0], tb[1], tb[2], hx, hz), alpha(css("--ball-b"), 0.75), css("--ball-b-edge"), 1.2);
        const [lu, lv] = P(tb[0], -tb[1]); ctx.font = "600 13px " + css("--f-body"); ctx.fillStyle = css("--ink"); ctx.textAlign = "center"; ctx.fillText(k ? "B" : "A", lu, lv + 4);
        const g = ep.grid[f][k], c = ep.corner[f][k];
        poly(ctx, P, foot(g[0], g[1], g[2], hx, hz), null, C.a, 2.2);
        poly(ctx, P, foot(c[0], c[1], c[2], hx, hz), null, C.b, 2.2, [6, 4]);
      });
      const [fu, fv] = P(ep.finger[f][0], -ep.finger[f][1]);
      ctx.beginPath(); ctx.arc(fu, fv, Math.max(4, 0.01 * P.s), 0, 7); ctx.fillStyle = css("--ink"); ctx.fill();
      const eA = (key) => { const a = ep[key][f][0], t = ep.truth[f][0]; return [Math.hypot(a[0] - t[0], a[1] - t[1]) * 1000, Math.abs(((a[2] - t[2] + 540) % 360) - 180)]; };
      const [pg, yg] = eA("grid"), [pc, yc] = eA("corner");
      ctx.font = "500 12.5px " + css("--f-mono"); ctx.textAlign = "left"; ctx.fillStyle = css("--ink-2");
      ctx.fillText(`box A error · face grid ${pg.toFixed(0)} mm ${yg.toFixed(0)}° · corners ${pc.toFixed(0)} mm ${yc.toFixed(0)}°`, 10, h - 10);
    },
  });
  const ts = M.err.grid.pos.map((_, i) => i / M.fps);
  const errChart = (id, key, yMax, unit) => lineChart(document.getElementById(id), {
    w: 420, h: 280, margin: { l: 52 }, x: [0, 2], y: [0, yMax], yTicks: [0, yMax / 4, yMax / 2, 3 * yMax / 4, yMax].map(v => Math.round(v)), xTicks: [0, 0.5, 1, 1.5, 2], xFmt: v => v + " s",
    xLabel: "time", yLabel: unit, base: 0,
    series: [{ xs: ts, ys: M.err.grid[key], color: C.a }, { xs: ts, ys: M.err.corner[key], color: C.b }],
    before: (g, X, Y) => { el("line", { x1: X(1.5), x2: X(1.5), y1: Y(0), y2: Y(yMax), stroke: "var(--axis)", "stroke-dasharray": "4 4" }, g); txt(g, X(1.5) + 4, Y(yMax * 0.06), "push ends", { fill: "var(--ink-2)", "font-size": 11.5 }); },
    hover: xv => { const i = Math.max(0, Math.min(ts.length - 1, Math.round(xv * M.fps))); return { x: ts[i], head: `t = ${ts[i].toFixed(2)} s`, rows: [{ color: C.a, value: M.err.grid[key][i].toFixed(1), label: "face grid" }, { color: C.b, value: M.err.corner[key][i].toFixed(1), label: "corners" }] }; },
  });
  const maxP = Math.ceil(Math.max(...M.err.grid.pos, ...M.err.corner.pos) / 20) * 20;
  const maxY = Math.ceil(Math.max(...M.err.grid.yaw, ...M.err.corner.yaw) / 8) * 8;
  errChart("mj-pos", "pos", maxP, "position error (mm)");
  errChart("mj-yaw", "yaw", maxY, "turn error (degrees)");
  const lg = [{ color: C.a, label: "ours, face-grid contacts" }, { color: C.b, label: "ours, corner contacts" }];
  legend("mj-pos-legend", lg); legend("mj-yaw-legend", lg);
})();
