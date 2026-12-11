/* APPAS project page: charts, lazy demo videos, nav highlighting, BibTeX copy. */
(function () {
  "use strict";

  const D = window.APPAS_DATA;
  const C = {
    violet: "#7B3FC4", orange: "#E07B12", teal: "#2A9D8F", base: "#BDB4CC",
    ink: "#1C1A21", ink2: "#4A4654", muted: "#6E6979", grid: "#ECE8F1", line: "#D6D0DF",
  };

  // ------------------------------------------------------------------ charts
  function setupCharts() {
    if (!window.Chart || !D) return;
    Chart.defaults.font.family = '"Inter", system-ui, sans-serif';
    Chart.defaults.font.size = 12;
    Chart.defaults.color = C.muted;
    Chart.defaults.maintainAspectRatio = false;
    Chart.defaults.animation.duration = 700;
    Object.assign(Chart.defaults.plugins.tooltip, {
      backgroundColor: "#fff", titleColor: C.ink, bodyColor: C.ink2, borderColor: C.line, borderWidth: 1,
      padding: 10, cornerRadius: 8, boxPadding: 4, usePointStyle: true,
      titleFont: { weight: "600" }, caretSize: 5,
    });
    Object.assign(Chart.defaults.plugins.legend.labels, {
      usePointStyle: true, pointStyle: "rectRounded", boxWidth: 10, boxHeight: 10, color: C.ink2, padding: 14,
    });
    Chart.defaults.plugins.legend.align = "start";

    const axis = (title, extra) => Object.assign({
      grid: { color: C.grid, drawTicks: false }, border: { display: false },
      ticks: { padding: 6, color: C.muted },
      title: title ? { display: true, text: title, color: C.muted, font: { size: 12 } } : { display: false },
    }, extra || {});
    const noGrid = (title, extra) => axis(title, Object.assign({ grid: { display: false } }, extra || {}));

    // Text drawn next to marks always uses ink colours, never the series colour.
    const valueLabels = (fmt, opts) => ({
      id: "valueLabels",
      afterDatasetsDraw(chart) {
        const { ctx } = chart;
        ctx.save();
        ctx.font = '600 12px "Inter", system-ui, sans-serif';
        ctx.fillStyle = C.ink2;
        chart.data.datasets.forEach((ds, di) => {
          const meta = chart.getDatasetMeta(di);
          if (meta.hidden || (opts && opts.only != null && opts.only !== di)) return;
          meta.data.forEach((el, i) => {
            const text = fmt(ds.data[i], i, di);
            if (text == null) return;
            if (chart.options.indexAxis === "y") {
              ctx.textAlign = "left"; ctx.textBaseline = "middle";
              ctx.fillText(text, el.x + 6, el.y);
            } else {
              ctx.textAlign = "center"; ctx.textBaseline = "bottom";
              ctx.fillText(text, el.x, el.y - 5);
            }
          });
        });
        ctx.restore();
      },
    });

    const make = (id, cfg) => {
      const el = document.getElementById(id);
      if (!el) return;
      // build each chart the first time it scrolls into view, so it animates where people see it
      const io = new IntersectionObserver((entries) => {
        if (entries.some((e) => e.isIntersecting)) { io.disconnect(); new Chart(el, cfg); }
      }, { rootMargin: "0px 0px -10% 0px" });
      io.observe(el);
    };

    // 1. EKF vs odometry ------------------------------------------------------
    const e = D.ekf;
    const pts = (ys) => e.t.map((t, i) => ({ x: t, y: ys[i] }));
    const endLabels = {
      id: "endLabels",
      afterDatasetsDraw(chart) {
        if (chart.width < 560) return;           // legend alone on narrow screens
        const { ctx } = chart;
        ctx.save();
        ctx.font = '600 12px "Inter", system-ui, sans-serif';
        ctx.textBaseline = "middle";
        ctx.textAlign = "left";
        const names = ["Raw odometry", "Calibrated odometry", "EKF"];
        chart.data.datasets.forEach((ds, di) => {
          const meta = chart.getDatasetMeta(di);
          if (meta.hidden) return;
          const last = meta.data[meta.data.length - 1];
          const v = ds.data[ds.data.length - 1].y;
          ctx.fillStyle = C.ink2;
          ctx.fillText(`${names[di]}  ${v.toFixed(1)} cm`, last.x + 10, last.y + (di === 2 ? -2 : 0));
        });
        ctx.restore();
      },
    };
    make("chart-ekf", {
      type: "line",
      data: {
        datasets: [
          { label: "Raw wheel odometry", data: pts(e.raw), borderColor: C.orange, backgroundColor: C.orange },
          { label: "Calibrated odometry", data: pts(e.cal), borderColor: C.teal, backgroundColor: C.teal },
          { label: "EKF (odometry + tag)", data: pts(e.ekf), borderColor: C.violet, backgroundColor: C.violet, borderWidth: 2.5 },
        ],
      },
      options: {
        parsing: true,
        layout: { padding: { right: 8 } },
        elements: { line: { borderWidth: 2, tension: 0 }, point: { radius: 0, hoverRadius: 5, hitRadius: 6, hoverBorderWidth: 2, hoverBorderColor: "#fff" } },
        interaction: { mode: "index", intersect: false },
        scales: {
          x: axis("Time into the run (s)", { type: "linear", min: 0, max: 500, ticks: { stepSize: 100, color: C.muted, padding: 6 } }),
          y: axis("Error vs. overhead tag (cm)", { min: 0, max: 60, ticks: { stepSize: 10, color: C.muted, padding: 6 } }),
        },
        plugins: {
          tooltip: { callbacks: {
            title: (items) => `t = ${Math.round(items[0].parsed.x)} s`,
            label: (it) => ` ${it.dataset.label}: ${it.parsed.y < 1 ? it.parsed.y.toFixed(2) : it.parsed.y.toFixed(1)} cm`,
          } },
        },
      },
      plugins: [endLabels, {
        id: "padForLabels",
        beforeLayout(chart) { chart.options.layout.padding.right = chart.width < 560 ? 8 : 170; },
      }, crosshair()],
    });

    // 2. Navigation final error -----------------------------------------------
    const n = D.nav;
    const tol = {
      id: "tolerance",
      afterDatasetsDraw(chart) {
        const { ctx, chartArea: a, scales: { y } } = chart;
        const yy = y.getPixelForValue(2);
        ctx.save();
        ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.5; ctx.setLineDash([6, 4]);
        ctx.beginPath(); ctx.moveTo(a.left, yy); ctx.lineTo(a.right, yy); ctx.stroke();
        ctx.setLineDash([]);
        ctx.font = '600 12px "Inter", system-ui, sans-serif'; ctx.fillStyle = C.ink2;
        ctx.textAlign = "right"; ctx.textBaseline = "bottom";
        ctx.fillText("stop tolerance 2 cm", a.right, yy - 4);
        ctx.restore();
      },
    };
    make("chart-nav", {
      type: "bar",
      data: {
        labels: n.err_cm.map((_, i) => i + 1),
        datasets: [{ label: "Final position error", data: n.err_cm, backgroundColor: C.violet, hoverBackgroundColor: "#5F2BA3",
          borderRadius: { topLeft: 4, topRight: 4 }, borderSkipped: "bottom", maxBarThickness: 24, categoryPercentage: 0.8, barPercentage: 0.9 }],
      },
      options: {
        scales: {
          x: noGrid("Drive (in order, demos 1–3)", { ticks: { color: C.muted, autoSkip: true, maxRotation: 0 } }),
          y: axis("Final error (cm)", { min: 0, max: 2.5, ticks: { stepSize: 0.5, color: C.muted, padding: 6 } }),
        },
        plugins: {
          legend: { display: false },
          tooltip: { displayColors: false, callbacks: {
            title: (it) => `Drive ${it[0].label}`,
            label: (it) => [
              `Position error: ${n.err_cm[it.dataIndex].toFixed(1)} cm`,
              `Heading error: ${n.head_deg[it.dataIndex].toFixed(1)}°`,
              `Time: ${n.time_s[it.dataIndex].toFixed(1)} s`,
              `Driven / planned: ${n.driven_m[it.dataIndex].toFixed(2)} / ${n.planned_m[it.dataIndex].toFixed(2)} m`,
            ],
          } },
        },
      },
      plugins: [tol],
    });

    // 3. Hand-eye calibration -------------------------------------------------
    const h = D.handeye;
    make("chart-handeye", {
      type: "bar",
      data: {
        labels: h.labels,
        datasets: [
          { label: "Camera mount only", data: h.before, backgroundColor: C.base },
          { label: "+ joint offsets", data: h.after, backgroundColor: C.violet },
        ],
      },
      options: {
        datasets: { bar: { borderRadius: { topLeft: 4, topRight: 4 }, borderSkipped: "bottom", maxBarThickness: 48, categoryPercentage: 0.62, barPercentage: 0.86 } },
        layout: { padding: { top: 18 } },
        scales: { x: noGrid(null, { ticks: { color: C.ink2, font: { weight: "500" } } }), y: axis(null, { min: 0, max: 12, ticks: { stepSize: 3, color: C.muted, padding: 6 } }) },
        plugins: { tooltip: { callbacks: { label: (it) => ` ${it.dataset.label}: ${it.parsed.y} ${it.dataIndex === 0 ? "px" : "mm"}` } } },
      },
      plugins: [valueLabels((v, i) => `${v}${i === 0 ? " px" : " mm"}`)],
    });

    // 4. Grasp tuning ---------------------------------------------------------
    const g = D.tuning;
    const pct = g.success.map((s, i) => Math.round((100 * s) / g.attempts[i]));
    make("chart-tuning", {
      type: "bar",
      data: {
        labels: g.labels,
        datasets: [{ label: "Grasp success", data: pct, backgroundColor: pct.map((_, i) => (i === pct.length - 1 ? C.violet : C.base)),
          borderRadius: { topLeft: 4, topRight: 4 }, borderSkipped: "bottom", maxBarThickness: 56 }],
      },
      options: {
        layout: { padding: { top: 20 } },
        scales: {
          x: noGrid(null, { ticks: { color: C.ink2, font: { weight: "500" } } }),
          y: axis("Bolt grasp success (%)", { min: 0, max: 100, ticks: { stepSize: 25, color: C.muted, padding: 6 } }),
        },
        plugins: {
          legend: { display: false },
          tooltip: { displayColors: false, callbacks: { label: (it) => `${g.success[it.dataIndex]} of ${g.attempts[it.dataIndex]} grasps (${it.parsed.y}%)` } },
        },
      },
      plugins: [valueLabels((v, i) => `${v}%  (${g.success[i]}/${g.attempts[i]})`)],
    });

    // 5. Failure causes -------------------------------------------------------
    const f = D.fail;
    make("chart-fail", {
      type: "bar",
      data: {
        labels: f.labels,
        datasets: [{ label: "Missed grasps", data: f.count, backgroundColor: C.orange,
          borderRadius: { topRight: 4, bottomRight: 4 }, borderSkipped: "left", maxBarThickness: 22 }],
      },
      options: {
        indexAxis: "y",
        layout: { padding: { right: 24 } },
        scales: {
          x: axis("Missed grasps", { min: 0, max: 4, ticks: { stepSize: 1, color: C.muted, padding: 6 } }),
          y: noGrid(null, { ticks: { color: C.ink2, font: { weight: "500" } } }),
        },
        plugins: {
          legend: { display: false },
          tooltip: { displayColors: false, callbacks: { label: (it) => `${it.parsed.x} missed grasp${it.parsed.x === 1 ? "" : "s"}` } },
        },
      },
      plugins: [valueLabels((v) => String(v))],
    });

    // 6. Time breakdown -------------------------------------------------------
    const cy = D.cycles;
    const demos = Object.keys(cy);
    const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`;
    const totals = {
      id: "totals",
      afterDatasetsDraw(chart) {
        const { ctx } = chart;
        const meta = chart.getDatasetMeta(chart.data.datasets.length - 1);
        ctx.save();
        ctx.font = '600 12px "Inter", system-ui, sans-serif'; ctx.fillStyle = C.ink2;
        ctx.textAlign = "left"; ctx.textBaseline = "middle";
        meta.data.forEach((el, i) => ctx.fillText(mmss(cy[demos[i]].duration_s), el.x + 6, el.y));
        ctx.restore();
      },
    };
    make("chart-time", {
      type: "bar",
      data: {
        labels: demos.map((d) => [d, `${cy[d].picked} picks`]),
        datasets: [
          { label: "Grasping and sorting", data: demos.map((d) => cy[d].grasp_s), backgroundColor: C.violet, borderRadius: 0 },
          { label: "Driving", data: demos.map((d) => cy[d].drive_s), backgroundColor: C.orange, borderRadius: { topRight: 4, bottomRight: 4 } },
        ],
      },
      options: {
        indexAxis: "y",
        datasets: { bar: { maxBarThickness: 24, borderSkipped: false, borderColor: "#fff", borderWidth: { right: 2 } } },
        layout: { padding: { right: 36 } },
        scales: {
          x: axis("Seconds, dock to dock", { stacked: true, min: 0, max: 540, ticks: { stepSize: 60, maxRotation: 0, autoSkip: true, color: C.muted, padding: 6 } }),
          y: noGrid(null, { stacked: true, ticks: { color: C.ink2, font: { weight: "500" } } }),
        },
        plugins: {
          tooltip: { mode: "index", callbacks: {
            title: (items) => { const d = demos[items[0].dataIndex]; return `${d} (${cy[d].picked} picks)`; },
            label: (it) => {
              const d = cy[demos[it.dataIndex]];
              return ` ${it.dataset.label}: ${Math.round(it.parsed.x)} s (${Math.round((100 * it.parsed.x) / d.duration_s)}%)`;
            },
            footer: (items) => {
              const d = cy[demos[items[0].dataIndex]];
              return `Total ${mmss(d.duration_s)} · ${d.distance_m.toFixed(1)} m driven`;
            },
          } },
        },
      },
      plugins: [totals],
    });
  }

  // 7. Demo 3: parts on the floor over time ---------------------------------
  function setupDemo3() {
    const g = D && D.demo3;
    const el = document.getElementById("chart-demo3");
    if (!g || !el || !window.Chart) return;
    const steps = g.steps.map(([t, n], i) => ({ x: i === 0 ? 0 : t, y: n }));
    const countAt = (t) => steps.reduce((n, p) => (p.x <= t ? p.y : n), steps[0].y);
    // explicit corners: each count holds until the next change
    const line = steps.flatMap((p, i) => (i === 0 ? [p] : [{ x: p.x, y: steps[i - 1].y }, p]));
    const added = g.added.map((a) => ({ x: a.t, y: countAt(a.t + 1), n: a.n }));
    const picks = g.picks.map((t) => ({ x: t, y: countAt(t) }));
    const labels = {
      id: "demo3Labels",
      afterDatasetsDraw(chart) {
        const { ctx, chartArea: a, scales: { x } } = chart;
        ctx.save();
        ctx.font = '600 12px "Inter", system-ui, sans-serif';
        ctx.fillStyle = C.ink2; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
        const meta = chart.getDatasetMeta(1);
        if (!meta.hidden) meta.data.forEach((pt, i) => {
          ctx.textAlign = pt.x - a.left < 40 ? "left" : "center";
          ctx.fillText(`+${added[i].n} dropped`, pt.x - (pt.x - a.left < 40 ? 6 : 0), pt.y - 12);
        });
        // return to the dock
        const xe = x.getPixelForValue(g.end);
        ctx.strokeStyle = C.ink2; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(xe, a.top + 14); ctx.lineTo(xe, a.bottom); ctx.stroke();
        ctx.setLineDash([]); ctx.textAlign = "right"; ctx.textBaseline = "top";
        ctx.fillText("back at the dock", xe - 6, a.top);
        ctx.restore();
      },
    };
    const io = new IntersectionObserver((entries) => {
      if (!entries.some((e) => e.isIntersecting)) return;
      io.disconnect();
      new Chart(el, {
        type: "line",
        data: {
          datasets: [
            { label: "Parts on the floor", data: line, borderColor: C.violet, tension: 0, backgroundColor: "rgba(123,63,196,.10)",
              fill: true, borderWidth: 2, pointRadius: 0, pointHitRadius: 0, order: 3 },
            { label: "Part(s) dropped mid-run", type: "scatter", data: added, backgroundColor: C.orange, borderColor: "#fff", borderWidth: 2,
              pointStyle: "triangle", pointRadius: 9, pointHoverRadius: 11, order: 1 },
            { label: "Bolt picked", type: "scatter", data: picks, backgroundColor: C.teal, borderColor: "#fff", borderWidth: 2,
              pointRadius: 6, pointHoverRadius: 8, order: 2 },
          ],
        },
        options: {
          layout: { padding: { top: 8 } },
          interaction: { mode: "nearest", intersect: true },
          scales: {
            x: { type: "linear", min: 0, max: 520, grid: { color: C.grid, drawTicks: false }, border: { display: false },
              ticks: { stepSize: 60, color: C.muted, padding: 6 }, title: { display: true, text: "Seconds since leaving the dock", color: C.muted } },
            y: { min: 0, max: 4.5, grid: { color: C.grid, drawTicks: false }, border: { display: false },
              ticks: { stepSize: 1, color: C.muted, padding: 6, callback: (v) => (Number.isInteger(v) ? v : "") },
              title: { display: true, text: "Parts on the floor", color: C.muted } },
          },
          plugins: {
            legend: { labels: {
              sort: (a, b) => a.datasetIndex - b.datasetIndex,
              generateLabels: (chart) => Chart.defaults.plugins.legend.labels.generateLabels(chart)
                .map((l) => (l.datasetIndex === 0 ? { ...l, fillStyle: C.violet } : l)),
            } },
            tooltip: { callbacks: {
              title: (it) => `${Math.round(it[0].parsed.x)} s`,
              label: (it) => (it.datasetIndex === 1 ? ` ${added[it.dataIndex].n} new part${added[it.dataIndex].n > 1 ? "s" : ""} dropped mid-run`
                : it.datasetIndex === 2 ? " Bolt picked" : ` ${it.parsed.y} part(s) on the floor`),
            } },
          },
        },
        plugins: [labels],
      });
    }, { rootMargin: "0px 0px -10% 0px" });
    io.observe(el);
  }

  // vertical hover line for line charts
  function crosshair() {
    return {
      id: "crosshair",
      afterDraw(chart) {
        const act = chart.tooltip && chart.tooltip.getActiveElements();
        if (!act || !act.length) return;
        const { ctx, chartArea: a } = chart;
        const x = act[0].element.x;
        ctx.save();
        ctx.strokeStyle = "rgba(28,26,33,.25)"; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x, a.top); ctx.lineTo(x, a.bottom); ctx.stroke();
        ctx.restore();
      },
    };
  }

  // ------------------------------------------------------------------ videos
  function setupVideos() {
    const vids = document.querySelectorAll("video.lazy-video");
    if (!("IntersectionObserver" in window)) {
      vids.forEach((v) => { v.src = v.dataset.src; });
      return;
    }
    const io = new IntersectionObserver((entries) => {
      entries.forEach(({ target: v, isIntersecting, intersectionRatio }) => {
        if (isIntersecting && intersectionRatio >= 0.35) {
          if (!v.src) { v.src = v.dataset.src; v.preload = "auto"; }
          if (!v.dataset.userPaused) v.play().catch(() => {});
        } else if (!v.paused) {
          v.dataset.autoPaused = "1";
          v.pause();
        }
      });
    }, { threshold: [0, 0.35, 0.6] });
    vids.forEach((v) => {
      io.observe(v);
      // respect a viewer who pauses a demo themselves
      v.addEventListener("pause", () => { if (!v.dataset.autoPaused) v.dataset.userPaused = "1"; delete v.dataset.autoPaused; });
      v.addEventListener("play", () => { delete v.dataset.userPaused; });
    });
  }

  // ------------------------------------------------------------------ nav highlight
  function setupNav() {
    const links = [...document.querySelectorAll(".toplinks a")];
    const map = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
    const groups = { perception: "localization", sorting: "localization", conclusion: "results", team: "citation" };
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (!e.isIntersecting) return;
        const id = map.has(e.target.id) ? e.target.id : groups[e.target.id];
        links.forEach((a) => a.classList.toggle("active", a === map.get(id)));
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    document.querySelectorAll("main section[id]").forEach((s) => io.observe(s));
  }

  // ------------------------------------------------------------------ copy
  function setupCopy() {
    document.querySelectorAll("[data-copy]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const text = document.getElementById(btn.dataset.copy).innerText;
        try { await navigator.clipboard.writeText(text); btn.textContent = "Copied"; }
        catch (_) { btn.textContent = "Select and copy"; }
        setTimeout(() => { btn.textContent = "Copy"; }, 1600);
      });
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    // some browsers ignore the autoplay attribute until the video is in view; nudge the teaser
    const teaser = document.querySelector(".teaser video");
    if (teaser) teaser.play().catch(() => {});
    setupCharts();
    setupDemo3();
    setupVideos();
    setupNav();
    setupCopy();
  });
})();
