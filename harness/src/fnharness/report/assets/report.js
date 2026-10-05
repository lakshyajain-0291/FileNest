/* FileNest Fault Lab: tabs, charts, fan-out trees and insertion paths.
   Reads the JSON in #fn-data (built by fnharness.report). Charts use ECharts
   (global `echarts`) and take every color from the CSS tokens, so they are
   redrawn whenever the light/dark theme changes. Data-derived text is
   inserted with textContent, or escaped before it reaches a tooltip. */
(function () {
  "use strict";

  var DATA = JSON.parse(document.getElementById("fn-data").textContent);
  var RUNS = {};
  DATA.runs.forEach(function (r) { RUNS[r.token] = r; });
  var REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var CROSS = "path://M2,0L5,3L8,0L10,2L7,5L10,8L8,10L5,7L2,10L0,8L3,5L0,2Z";
  var OUTCOMES = ["exact", "incomplete", "silent", "failed"];
  var OUTCOME_LABEL = {
    exact: "Exact answer",
    incomplete: "Incomplete, reported",
    silent: "Complete but inexact",
    failed: "Error"
  };
  var OUTCOME_SYMBOL = { exact: "circle", incomplete: "triangle", silent: "diamond", failed: CROSS };

  /* ---------- tokens and formatting ---------- */
  function css(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }
  function theme() {
    return {
      bg: css("--bg"), plane: css("--plane"), ink: css("--ink"), ink2: css("--ink-2"),
      muted: css("--muted"), rule: css("--rule"), grid: css("--grid"), axis: css("--axis"),
      band: css("--band"), server: css("--m-server"), laptop: css("--m-laptop"),
      cat: ["--c1", "--c2", "--c3", "--c4", "--c5"].map(css), other: css("--c-other"),
      ok: css("--ok"), warn: css("--warn"), serious: css("--serious"), crit: css("--crit"),
      font: css("--font-body"), mono: css("--font-mono")
    };
  }
  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function fmtMs(v) {
    if (v == null) return "–";
    return (v >= 100 ? Math.round(v).toLocaleString("en-US") : v.toFixed(1)) + " ms";
  }
  function fmtPct(v) { return v == null ? "–" : (v * 100).toFixed(1) + "%"; }
  function fmtS(v) { return (v < 10 ? v.toFixed(1) : Math.round(v).toLocaleString("en-US")) + " s"; }
  function outcomeColor(T, o) {
    return { exact: T.ok, incomplete: T.warn, silent: T.serious, failed: T.crit }[o] || T.other;
  }
  function machineColor(T, m) {
    return m === "server" ? T.server : m === "laptop" ? T.laptop : T.other;
  }
  function catColor(T, list, name) {
    var i = (DATA.cats[list] || []).indexOf(name);
    return i >= 0 && i < T.cat.length ? T.cat[i] : T.other;
  }
  function machines(run) {
    var out = {};
    run.peers.forEach(function (p) { out[p[0]] = p[1]; });
    return out;
  }
  function naturalPeer(a, b) {
    var ma = /^(\D*)(\d*)$/.exec(a) || [a, a, ""], mb = /^(\D*)(\d*)$/.exec(b) || [b, b, ""];
    return ma[1] === mb[1] ? (+ma[2]) - (+mb[2]) : ma[1] < mb[1] ? -1 : 1;
  }
  function row(color, label, value) {
    var key = color ? '<span style="display:inline-block;width:12px;height:2px;margin-right:6px;vertical-align:middle;background:' + color + '"></span>' : "";
    return '<div style="display:flex;justify-content:space-between;gap:16px"><span>' + key + esc(label) +
      '</span><strong style="font-variant-numeric:tabular-nums">' + esc(value) + "</strong></div>";
  }

  /* ---------- shared option parts ---------- */
  function base(T) {
    return {
      animation: !REDUCED,
      animationDuration: 300,
      textStyle: { fontFamily: T.font, color: T.ink2, fontSize: 12 },
      tooltip: {
        confine: true,
        backgroundColor: T.bg,
        borderColor: T.rule,
        borderWidth: 1,
        padding: [8, 10],
        textStyle: { color: T.ink, fontSize: 12, fontFamily: T.font },
        extraCssText: "box-shadow:none;border-radius:4px;max-width:340px;white-space:normal;"
      },
      legend: {
        type: "scroll", top: 0, left: 0, right: 0, itemWidth: 14, itemHeight: 8, itemGap: 14,
        textStyle: { color: T.ink2, fontSize: 12 }, inactiveColor: T.axis,
        pageIconColor: T.ink2, pageIconInactiveColor: T.axis, pageTextStyle: { color: T.ink2 }
      }
    };
  }
  function valueAxis(T, extra) {
    return Object.assign({
      type: "value",
      axisLine: { show: false }, axisTick: { show: false },
      splitLine: { lineStyle: { color: T.grid, width: 1 } },
      axisLabel: { color: T.muted, fontSize: 11 },
      nameTextStyle: { color: T.muted, fontSize: 11 }
    }, extra || {});
  }
  function categoryAxis(T, data, extra) {
    return Object.assign({
      type: "category", data: data,
      axisLine: { lineStyle: { color: T.axis } }, axisTick: { show: false },
      axisLabel: { color: T.muted, fontSize: 11 },
      nameTextStyle: { color: T.muted, fontSize: 11 }
    }, extra || {});
  }
  function timeAxis(T, run, gridIndex, labels) {
    return {
      type: "value", gridIndex: gridIndex, min: 0, max: run.duration,
      axisLine: { lineStyle: { color: T.axis } }, axisTick: { show: labels, lineStyle: { color: T.axis } },
      splitLine: { show: false },
      axisLabel: { show: labels, color: T.muted, fontSize: 11, formatter: function (v) { return Math.round(v) + " s"; } },
      axisPointer: { show: true, type: "line", lineStyle: { color: T.axis }, label: { show: false } }
    };
  }
  function gridTitle(T, text, left, top) {
    return { type: "text", left: left, top: top, silent: true,
      style: { text: text, fill: T.ink2, font: "500 12px " + T.font } };
  }

  /* ---------- per-run charts ---------- */
  function timeline(T, run) {
    var mOf = machines(run);
    var lanes = [];
    run.down.forEach(function (d) { if (lanes.indexOf(d[0]) < 0) lanes.push(d[0]); });
    lanes.sort(function (a, b) {
      return mOf[a] === mOf[b] ? naturalPeer(a, b) : (mOf[a] < mOf[b] ? -1 : 1);
    });
    var L = 52, R = 18, top = 52, grids = [], xs = [], ys = [], series = [], titles = [];
    function grid(h, y, title) {
      titles.push(gridTitle(T, title, L, top - 18));
      grids.push({ left: L, right: R, top: top, height: h });
      var i = grids.length - 1;
      xs.push(timeAxis(T, run, i, false));
      ys.push(Object.assign(y, { gridIndex: i }));
      top += h + 34;
      return i;
    }
    var phases = [];
    run.phases.forEach(function (p) { if (phases.indexOf(p[0]) < 0) phases.push(p[0]); });
    if (phases.length) {
      var gp = grid(phases.length * 13 + 4, categoryAxis(T, phases, {
        inverse: true, axisLine: { show: false }, axisLabel: { color: T.muted, fontSize: 10 }
      }), "Scenario phases");
      series.push({
        type: "custom", name: "Phase", xAxisIndex: gp, yAxisIndex: gp, encode: { x: [1, 2], y: 0 },
        data: run.phases.map(function (p) { return [phases.indexOf(p[0]), p[1], p[2], p[0]]; }),
        renderItem: function (params, api) {
          var a = api.coord([api.value(1), api.value(0)]), b = api.coord([api.value(2), api.value(0)]);
          var h = api.size([0, 1])[1] * 0.5, cs = params.coordSys;
          var shape = echarts.graphic.clipRectByRect(
            { x: a[0], y: a[1] - h / 2, width: Math.max(2, b[0] - a[0]), height: h },
            { x: cs.x, y: cs.y, width: cs.width, height: cs.height });
          return shape && { type: "rect", shape: shape, style: { fill: T.axis } };
        },
        tooltip: { formatter: function (p) { return "<strong>" + esc(p.value[3]) + "</strong>" + row(null, "from", fmtS(p.value[1])) + row(null, "to", fmtS(p.value[2])); } }
      });
    }
    if (lanes.length) {
      var g0 = grid(lanes.length * 16 + 6, categoryAxis(T, lanes, {
        inverse: true, axisLine: { show: false },
        axisLabel: {
          color: T.ink2, fontSize: 11, fontFamily: T.mono,
          formatter: function (v) { return "{" + (mOf[v] === "laptop" ? "l" : mOf[v] === "server" ? "s" : "o") + "|●} " + v; },
          rich: { l: { color: T.laptop, fontSize: 9 }, s: { color: T.server, fontSize: 9 }, o: { color: T.other, fontSize: 9 } }
        },
        splitLine: { show: true, lineStyle: { color: T.grid } }
      }), "Peers down (crash × to restart ▲)");
      series.push({
        type: "custom", name: "Down", xAxisIndex: g0, yAxisIndex: g0, color: T.crit,
        encode: { x: [1, 2], y: 0 },
        data: run.down.map(function (d) {
          return [lanes.indexOf(d[0]), d[1], d[2] == null ? run.duration : d[2], d[0], d[2] == null ? 1 : 0];
        }),
        renderItem: function (params, api) {
          var a = api.coord([api.value(1), api.value(0)]), b = api.coord([api.value(2), api.value(0)]);
          var h = api.size([0, 1])[1] * 0.56;
          var cs = params.coordSys;
          var shape = echarts.graphic.clipRectByRect(
            { x: a[0], y: a[1] - h / 2, width: Math.max(1, b[0] - a[0]), height: h },
            { x: cs.x, y: cs.y, width: cs.width, height: cs.height });
          return shape && { type: "rect", shape: shape, style: { fill: T.crit, opacity: 0.28 } };
        },
        tooltip: { formatter: function (p) {
          var v = p.value;
          return "<strong>" + esc(v[3]) + "</strong> down" + row(null, "from", fmtS(v[1])) +
            row(null, "until", v[4] ? "end of run" : fmtS(v[2]));
        } }
      });
      [["crash", "Crash", CROSS, T.crit], ["restart", "Restart", "triangle", T.ok]].forEach(function (f) {
        series.push({
          type: "scatter", name: f[1], xAxisIndex: g0, yAxisIndex: g0, symbol: f[2], symbolSize: 9,
          color: f[3], itemStyle: { borderColor: T.bg, borderWidth: 1 },
          data: run.faults.filter(function (x) { return x[2] === f[0]; }).map(function (x) { return [x[0], x[1]]; }),
          tooltip: { formatter: function (p) { return esc(f[1]) + " of <strong>" + esc(p.value[1]) + "</strong> at " + fmtS(p.value[0]); } }
        });
      });
      var g1 = grid(64, valueAxis(T, { minInterval: 1, min: 0, splitNumber: 2 }), "Peers down at once");
      series.push({
        type: "line", name: "Peers down", xAxisIndex: g1, yAxisIndex: g1, step: "end", showSymbol: false,
        color: T.ink2, lineStyle: { width: 2 }, areaStyle: { color: T.crit, opacity: 0.1 },
        data: run.downSteps,
        tooltip: { formatter: function (p) { return row(null, "Peers down", p.value[1]); } }
      });
    }
    var s = run.searches;
    var g2 = grid(118, valueAxis(T, { min: 0, max: 1, splitNumber: 2 }), "Search recall vs brute force, by outcome");
    OUTCOMES.forEach(function (o, oi) {
      var data = [];
      for (var i = 0; i < s.t.length; i++) {
        if (s.o[i] === oi) data.push([s.t[i], s.recall[i] == null ? 0 : s.recall[i], i]);
      }
      var spec = {
        type: "scatter", name: OUTCOME_LABEL[o], xAxisIndex: g2, yAxisIndex: g2,
        symbol: OUTCOME_SYMBOL[o], symbolSize: o === "exact" ? 6 : 9, color: outcomeColor(T, o),
        itemStyle: { opacity: o === "exact" ? 0.65 : 0.95, borderColor: T.bg, borderWidth: o === "exact" ? 0 : 1 },
        data: data,
        tooltip: { formatter: function (p) { return searchTip(T, run, p.value[2]); } }
      };
      series.push(spec);
    });
    var g3 = grid(128, valueAxis(T, { type: "log", name: "ms", nameLocation: "end", nameGap: 6 }), "Call latency (log scale)");
    var latency = [{ kind: "search", t: [], ms: [] }];
    for (var j = 0; j < s.t.length; j++) {
      if (s.o[j] !== 3) { latency[0].t.push(s.t[j]); latency[0].ms.push(s.ms[j]); }
    }
    var failed = [];
    Object.keys(run.ops).forEach(function (k) {
      var c = run.ops[k], ok = { kind: k, t: [], ms: [] };
      for (var i = 0; i < c.t.length; i++) {
        if (c.ok[i]) { ok.t.push(c.t[i]); ok.ms.push(c.ms[i]); } else failed.push([c.t[i], Math.max(c.ms[i], 0.1), k]);
      }
      latency.push(ok);
    });
    for (var f = 0; f < s.t.length; f++) if (s.o[f] === 3) failed.push([s.t[f], Math.max(s.ms[f], 0.1), "search"]);
    latency.sort(function (a, b) { return DATA.cats.ops.indexOf(a.kind) - DATA.cats.ops.indexOf(b.kind); });
    latency.forEach(function (c, ci) {
      if (!c.t.length) return;
      var spec = {
        type: "scatter", name: c.kind, xAxisIndex: g3, yAxisIndex: g3, symbolSize: 5,
        color: catColor(T, "ops", c.kind), itemStyle: { opacity: 0.6 },
        data: c.t.map(function (t, i) { return [t, Math.max(c.ms[i], 0.1)]; }),
        tooltip: { formatter: function (p) { return esc(c.kind) + " call at " + fmtS(p.value[0]) + row(null, "latency", fmtMs(p.value[1])); } }
      };
      series.push(spec);
    });
    if (failed.length) {
      series.push({
        type: "scatter", name: "Failed call", xAxisIndex: g3, yAxisIndex: g3, symbol: CROSS, symbolSize: 9,
        color: T.crit, data: failed,
        tooltip: { formatter: function (p) { return "Failed " + esc(p.value[2]) + " call at " + fmtS(p.value[0]) + row(null, "after", fmtMs(p.value[1])); } }
      });
    }
    xs[xs.length - 1] = timeAxis(T, run, grids.length - 1, true);
    var idx = xs.map(function (_, i) { return i; });
    var opt = base(T);
    opt.grid = grids; opt.xAxis = xs; opt.yAxis = ys; opt.series = series;
    opt.legend.data = series.map(function (x) { return x.name; }).filter(function (n) { return n !== "Phase"; });
    opt.graphic = titles;
    opt.tooltip.trigger = "item";
    opt.axisPointer = { link: [{ xAxisIndex: "all" }] };
    opt.dataZoom = [{
      type: "slider", xAxisIndex: idx, height: 18, bottom: 6, left: L, right: R, filterMode: "none",
      borderColor: T.rule, fillerColor: T.band, backgroundColor: "transparent",
      textStyle: { color: T.muted, fontSize: 10 }, labelFormatter: function (v) { return Math.round(v) + " s"; },
      handleStyle: { color: T.bg, borderColor: T.axis }, moveHandleStyle: { color: T.axis },
      dataBackground: { lineStyle: { color: T.axis }, areaStyle: { color: T.band } },
      selectedDataBackground: { lineStyle: { color: T.ink2 }, areaStyle: { color: T.band } }
    }];
    return { option: opt, height: top + 34 };
  }

  function searchTip(T, run, i) {
    var s = run.searches, o = OUTCOMES[s.o[i]];
    return "<strong>" + esc(s.q[i] || "search") + "</strong>" +
      row(outcomeColor(T, o), OUTCOME_LABEL[o], s.recall[i] == null ? "–" : "recall " + s.recall[i].toFixed(3)) +
      row(null, "client", s.peer[i]) + row(null, "started", fmtS(s.t[i])) +
      row(null, "latency", fmtMs(s.ms[i])) + row(null, "peers down", s.down[i]);
  }

  function cdf(T, run) {
    var kinds = DATA.cats.ops.filter(function (k) { return run.cdf[k]; });
    if (!kinds.length) return null;
    var opt = base(T);
    opt.grid = { left: 48, right: 64, top: 34, bottom: 36 };
    opt.xAxis = valueAxis(T, { type: "log", name: "latency (ms)", nameLocation: "middle", nameGap: 24,
      splitLine: { show: true, lineStyle: { color: T.grid } }, axisLine: { show: true, lineStyle: { color: T.axis } } });
    opt.yAxis = valueAxis(T, { min: 0, max: 1, interval: 0.25,
      axisLabel: { color: T.muted, fontSize: 11, formatter: function (v) { return v * 100 + "%"; } } });
    opt.tooltip.trigger = "axis";
    opt.tooltip.formatter = function (ps) {
      return ps.map(function (p) {
        return row(p.color, p.seriesName, fmtPct(p.value[1]) + " ≤ " + fmtMs(p.value[0]));
      }).join("");
    };
    opt.series = kinds.map(function (k) {
      return { type: "line", name: k, step: "end", showSymbol: false, color: catColor(T, "ops", k),
        lineStyle: { width: 2 }, data: run.cdf[k],
        endLabel: { show: true, formatter: k, color: T.ink2, fontSize: 11 } };
    });
    return { option: opt, height: 300 };
  }

  function recall(T, run) {
    var rows = run.recallByDown;
    if (!rows.length) return null;
    var opt = base(T);
    opt.grid = { left: 44, right: 12, top: 34, bottom: 52 };
    opt.xAxis = categoryAxis(T, rows.map(function (r) { return r[0]; }), {
      name: "peers down when the search started", nameLocation: "middle", nameGap: 36,
      axisLabel: { color: T.muted, fontSize: 11, formatter: function (v, i) { return v + "\n{n|" + rows[i][1] + " searches}"; },
        rich: { n: { color: T.muted, fontSize: 10 } } }
    });
    opt.yAxis = valueAxis(T, { min: 0, max: 1, interval: 0.25 });
    opt.tooltip.trigger = "axis";
    opt.tooltip.axisPointer = { type: "shadow", shadowStyle: { color: T.band } };
    opt.tooltip.formatter = function (ps) {
      var r = rows[ps[0].dataIndex];
      return "<strong>" + r[0] + " peers down</strong> · " + r[1] + " searches" +
        row(ps[0].color, "mean recall", r[2] == null ? "–" : r[2].toFixed(3)) +
        row(ps[1].color, "complete", fmtPct(r[3])) + row(ps[2].color, "exact", fmtPct(r[4]));
    };
    opt.series = [["Mean recall", 2], ["Complete", 3], ["Exact", 4]].map(function (s, i) {
      return { type: "bar", name: s[0], color: T.cat[i], barMaxWidth: 18, barGap: "15%",
        itemStyle: { borderRadius: [3, 3, 0, 0] }, data: rows.map(function (r) { return r[s[1]]; }) };
    });
    return { option: opt, height: 300 };
  }

  function load(T, run) {
    var rows = run.load.slice().sort(function (a, b) { return (b[2] || 0) - (a[2] || 0) || naturalPeer(a[0], b[0]); });
    if (!rows.length) return null;
    var names = rows.map(function (r) { return r[0]; });
    var mOf = machines(run);
    var ms = [];
    rows.forEach(function (r) { if (ms.indexOf(mOf[r[0]]) < 0) ms.push(mOf[r[0]]); });
    ms.sort();
    var opt = base(T);
    opt.grid = [{ left: 50, right: 12, top: 52, height: 110 }, { left: 50, right: 12, top: 210, height: 130 }];
    opt.graphic = [gridTitle(T, "Hosted tagging-vector nodes", 50, 34), gridTitle(T, "Hosted leaf entries", 50, 192)];
    opt.xAxis = [0, 1].map(function (g) {
      return categoryAxis(T, names, { gridIndex: g, axisLabel: { show: g === 1, color: T.muted, fontSize: 10, rotate: 90, interval: 0, fontFamily: T.mono } });
    });
    opt.yAxis = [0, 1].map(function (g) { return valueAxis(T, { gridIndex: g, splitNumber: 3 }); });
    opt.tooltip.trigger = "axis";
    opt.tooltip.axisPointer = { type: "shadow", shadowStyle: { color: T.band } };
    opt.tooltip.formatter = function (ps) {
      var r = rows[ps[0].dataIndex];
      return "<strong>" + esc(r[0]) + "</strong> · " + esc(mOf[r[0]]) + row(null, "hosted nodes", r[1] == null ? "–" : r[1]) +
        row(null, "hosted entries", r[2] == null ? "–" : r[2]) + row(null, "root vectors", r[3] == null ? "–" : r[3]) +
        row(null, "connected peers", r[4] == null ? "–" : r[4]);
    };
    opt.series = [];
    [0, 1].forEach(function (g) {
      ms.forEach(function (m) {
        opt.series.push({ type: "bar", name: m, stack: "g" + g, xAxisIndex: g, yAxisIndex: g,
          color: machineColor(T, m), barMaxWidth: 14, itemStyle: { borderRadius: [2, 2, 0, 0] },
          data: rows.map(function (r) { return mOf[r[0]] === m ? r[g + 1] : "-"; }) });
      });
    });
    opt.legend.data = ms;
    return { option: opt, height: 400 };
  }

  function connected(T, run) {
    var ms = Object.keys(run.connected).sort();
    if (!ms.length) return null;
    var opt = base(T);
    opt.grid = { left: 44, right: 16, top: 52, bottom: 34 };
    opt.xAxis = timeAxis(T, run, 0, true);
    opt.yAxis = valueAxis(T, { name: "peers", nameLocation: "end", nameGap: 8, minInterval: 1 });
    opt.series = [];
    ms.forEach(function (m) {
      var pts = run.connected[m], color = machineColor(T, m);
      opt.series.push({
        type: "custom", name: m + " range", silent: true, z: 1, data: [[pts[0][0], pts[0][1]]],
        tooltip: { show: false },
        renderItem: function (params, api) {
          var upper = pts.map(function (p) { return api.coord([p[0], p[3]]); });
          var lower = pts.map(function (p) { return api.coord([p[0], p[1]]); }).reverse();
          return { type: "polygon", shape: { points: upper.concat(lower) }, style: { fill: color, opacity: 0.16 } };
        }
      });
      opt.series.push({ type: "line", name: m, showSymbol: false, color: color, lineStyle: { width: 2 }, z: 2,
        data: pts.map(function (p) { return [p[0], p[2]]; }) });
    });
    opt.legend.data = ms;
    opt.tooltip.trigger = "axis";
    opt.tooltip.formatter = function (ps) {
      var out = "<strong>" + fmtS(ps[0].value[0]) + "</strong>";
      ps.forEach(function (p) {
        if (ms.indexOf(p.seriesName) < 0) return;
        var pt = run.connected[p.seriesName][p.dataIndex];
        out += row(p.color, p.seriesName + " median (min–max)", pt[2] + " (" + pt[1] + "–" + pt[3] + ")");
      });
      return out;
    };
    return { option: opt, height: 260 };
  }

  function stackedOverTime(T, run, series, list, extra) {
    var keys = Object.keys(series).sort(function (a, b) {
      var ia = DATA.cats[list].indexOf(a), ib = DATA.cats[list].indexOf(b);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
    });
    if (!keys.length) return null;
    var n = series[keys[0]].length, w = run.bucket;
    var labels = [];
    for (var b = 0; b < n; b++) labels.push(Math.round(b * w) + " s");
    var opt = base(T);
    opt.grid = { left: 44, right: 16, top: 52, bottom: 34 };
    opt.xAxis = categoryAxis(T, labels, { axisTick: { show: false } });
    opt.yAxis = valueAxis(T, { name: "per " + w + " s", nameLocation: "end", nameGap: 8, minInterval: 1 });
    opt.tooltip.trigger = "axis";
    opt.tooltip.axisPointer = { type: "shadow", shadowStyle: { color: T.band } };
    opt.tooltip.formatter = function (ps) {
      var i = ps[0].dataIndex;
      return "<strong>" + fmtS(i * w) + " – " + fmtS((i + 1) * w) + "</strong>" +
        ps.filter(function (p) { return p.value; }).map(function (p) { return row(p.color, p.seriesName, p.value); }).join("");
    };
    opt.series = keys.map(function (k, i) {
      var s = { type: "bar", name: k, stack: "all", color: catColor(T, list, k), barMaxWidth: 24, barCategoryGap: "12%",
        data: series[k] };
      if (i === 0 && extra) Object.assign(s, extra(n, w));
      return s;
    });
    return { option: opt, height: 280 };
  }

  function logs(T, run) { return stackedOverTime(T, run, run.logs, "logs"); }

  function failovers(T, run) {
    var crashes = run.faults.filter(function (f) { return f[2] === "crash"; });
    return stackedOverTime(T, run, run.failovers, "protos", function (n, w) {
      return { markLine: { silent: true, symbol: "none", label: { show: false },
        lineStyle: { color: T.crit, type: "solid", width: 1, opacity: 0.55 },
        data: crashes.map(function (f) { return { xAxis: Math.min(n - 1, Math.floor(f[0] / w)) }; }) } };
    });
  }

  function visited(T, run) {
    var rows = run.visited;
    if (!rows.length) return null;
    var opt = base(T);
    opt.grid = { left: 44, right: 12, top: 24, bottom: 44 };
    var labels = rows.map(function (r) { return r[1] - r[0] === 1 ? String(r[0]) : r[0] + "–" + (r[1] - 1); });
    opt.xAxis = categoryAxis(T, labels, { name: "nodes evaluated per query", nameLocation: "middle", nameGap: 28 });
    opt.yAxis = valueAxis(T, { name: "queries", nameLocation: "end", nameGap: 8, minInterval: 1 });
    opt.tooltip.trigger = "axis";
    opt.tooltip.axisPointer = { type: "shadow", shadowStyle: { color: T.band } };
    opt.tooltip.formatter = function (ps) {
      var r = rows[ps[0].dataIndex];
      var share = run.hierarchy ? " (" + fmtPct(r[0] / run.hierarchy) + "–" + fmtPct((r[1] - 1) / run.hierarchy) + " of " + run.hierarchy + ")" : "";
      return "<strong>" + esc(labels[ps[0].dataIndex]) + " nodes</strong>" + esc(share) + row(null, "queries", r[2]);
    };
    delete opt.legend;
    opt.series = [{ type: "bar", name: "queries", color: T.cat[0], barMaxWidth: 24, barCategoryGap: "12%",
      itemStyle: { borderRadius: [3, 3, 0, 0] }, data: rows.map(function (r) { return r[2]; }) }];
    return { option: opt, height: 260 };
  }

  function tradeoff(T, run) {
    var s = run.searches, groups = run.queryGroups;
    var symbols = ["circle", "triangle", "diamond", "rect", "pin"];
    var series = groups.map(function (g, gi) {
      var data = [];
      for (var i = 0; i < s.t.length; i++) {
        if (s.g[i] === gi && s.v[i] != null && s.recall[i] != null) data.push([s.v[i], s.recall[i], i]);
      }
      return { type: "scatter", name: g, data: data, symbol: symbols[gi % symbols.length], symbolSize: 7,
        color: gi < T.cat.length ? T.cat[gi] : T.other, itemStyle: { opacity: 0.7, borderColor: T.bg, borderWidth: 1 },
        tooltip: { formatter: function (p) { return searchTip(T, run, p.value[2]) + row(null, "nodes visited", p.value[0]); } } };
    }).filter(function (x) { return x.data.length; });
    if (!series.length) return null;
    var opt = base(T);
    opt.grid = { left: 44, right: 16, top: 52, bottom: 44 };
    opt.xAxis = valueAxis(T, { name: "nodes evaluated per query", nameLocation: "middle", nameGap: 28,
      min: 0, axisLine: { show: true, lineStyle: { color: T.axis } }, splitLine: { show: false } });
    opt.yAxis = valueAxis(T, { min: 0, max: 1, interval: 0.25 });
    opt.tooltip.trigger = "item";
    opt.series = series;
    if (series.length < 2) delete opt.legend;
    return { option: opt, height: 260 };
  }

  function hops(T, run) {
    var rows = run.hops;
    if (!rows.length) return null;
    var opt = base(T);
    opt.grid = { left: 44, right: 12, top: 52, bottom: 44 };
    opt.xAxis = categoryAxis(T, rows.map(function (r) { return r[0]; }), { name: "INDEX deliveries per insertion", nameLocation: "middle", nameGap: 28 });
    opt.yAxis = valueAxis(T, { name: "insertions", nameLocation: "end", nameGap: 8, minInterval: 1 });
    opt.tooltip.trigger = "axis";
    opt.tooltip.axisPointer = { type: "shadow", shadowStyle: { color: T.band } };
    opt.series = [["First replica acknowledged", 1], ["After a failover", 2]].map(function (s, i) {
      return { type: "bar", name: s[0], stack: "h", color: T.cat[i], barMaxWidth: 24,
        data: rows.map(function (r) { return r[s[1]]; }) };
    });
    return { option: opt, height: 260 };
  }

  /* ---------- fan-out tree ---------- */
  function countLeaves(n) {
    return n.c.length ? n.c.reduce(function (a, c) { return a + countLeaves(c); }, 0) : 1;
  }
  function treeNode(T, mOf, n) {
    var bad = n.ok === 0, hollow = n.h === 0;
    var color = bad ? T.crit : machineColor(T, mOf[n.p]);
    var label;
    if (n.d === 0) label = "client " + n.p;
    else if (bad) label = "d" + n.d + " " + n.k + " · no replica";
    else if (n.x == null) label = n.p + " · d" + n.d + " · not traced";
    else if (hollow) label = n.p + " · d" + n.d + " · no state";
    else if (n.n === 0) label = n.p + " · " + (n.r || 0) + (n.r === 1 ? " match" : " matches");
    else label = n.p + " · " + n.x + "/" + n.n;
    return {
      name: label, raw: n,
      symbol: n.f ? "diamond" : "circle", symbolSize: n.d === 0 ? 11 : n.f ? 11 : 8,
      itemStyle: { color: hollow ? T.bg : color, borderColor: color, borderWidth: hollow ? 2 : 1 },
      children: n.c.map(function (c) { return treeNode(T, mOf, c); })
    };
  }
  function treeTip(mOf, n) {
    var out = "<strong>" + (n.d === 0 ? "client " : "") + esc(n.p || "no replica") + "</strong>" + (n.p ? " · " + esc(mOf[n.p] || "") : "");
    if (n.d > 0) out += row(null, "depth · key", n.d + " · " + n.k);
    if (n.x != null) out += row(null, n.d === 0 ? "roots explored" : "children explored", n.x + " of " + n.n) + row(null, "pruned", n.n - n.x);
    if (n.r) out += row(null, "matches", n.r);
    if (n.d > 0) out += row(null, "at", fmtMs(n.t) + " after begin");
    if (n.a) out += row(null, "send attempts", n.a);
    if (n.f) out += row(null, "failed over from", n.f.join(", "));
    if (n.h === 0) out += "<div>The peer held no state for this node and answered as an empty subtree.</div>";
    if (n.ok === 0) out += "<div>No replica acknowledged; its credit went back as a failed branch.</div>";
    return out;
  }
  function tree(T, run, el) {
    var sel = document.getElementById(el.dataset.select);
    var item = run.trees[+(sel ? sel.value : 0)];
    if (!item) return null;
    var mOf = machines(run);
    var leaves = countLeaves(item.tree);
    var big = item.stats.nodes > 160;
    var shown = big ? item.tree.c.reduce(function (a, c) { return a + Math.max(1, c.c.length); }, 0) : leaves;
    var opt = base(T);
    opt.tooltip.trigger = "item";
    opt.tooltip.formatter = function (p) { return treeTip(mOf, p.data.raw); };
    opt.series = [{
      type: "tree", data: [treeNode(T, mOf, item.tree)], orient: "LR",
      top: 10, bottom: 10, left: 92, right: 168, edgeShape: "polyline", edgeForkPosition: "50%",
      initialTreeDepth: big ? 2 : -1, expandAndCollapse: true, roam: false,
      lineStyle: { color: T.axis, width: 1, curveness: 0 },
      label: { position: "left", verticalAlign: "middle", align: "right", fontSize: 11, color: T.ink2, fontFamily: T.mono },
      leaves: { label: { position: "right", verticalAlign: "middle", align: "left" } },
      emphasis: { focus: "descendant" },
      animationDuration: REDUCED ? 0 : 250, animationDurationUpdate: REDUCED ? 0 : 250
    }];
    return { option: opt, height: Math.min(2400, Math.max(240, shown * 21 + 24)) };
  }
  function treeSummary(run, i, out) {
    var item = run.trees[i];
    out.textContent = "";
    if (!item) return;
    var st = item.stats;
    var parts = [
      ["client", item.client], ["nodes evaluated", st.nodes + (run.hierarchy ? " of " + run.hierarchy : "")],
      ["leaves", st.leaves], ["matches", st.matches], ["pruned", st.pruned],
      ["unreachable", st.unreachable], ["failovers", st.failovers]
    ];
    if (item.tree.complete != null) parts.push(["search", item.tree.complete ? "complete" : "incomplete"]);
    if (item.tree.ms != null) parts.push(["took", fmtMs(item.tree.ms)]);
    if (item.recall != null) parts.push(["recall", item.recall.toFixed(3)]);
    parts.forEach(function (p) {
      var span = document.createElement("span");
      var b = document.createElement("strong");
      b.textContent = String(p[1]);
      span.append(p[0] + " ", b);
      out.append(span);
    });
  }

  /* ---------- insertion path ---------- */
  function pathText(s) {
    var k = s.k ? " " + s.k : "";
    switch (s.e) {
      case "begin": return s.p + " began indexing: INDEX to the replicas of root" + k + (s.create ? " (a new root)" : "");
      case "apply": return s.p + " applied it at depth " + s.d + k + (s.from ? ", sent by " + s.from : "") +
        (s.adopted ? "; adopted the sender's state" : "") + (s.create ? "; created the node" : "");
      case "forward": return s.p + " forwarded to " + s.to + " for depth " + s.d + k + (s.a ? " after " + s.a + " attempts" : "") + (s.create ? " (new node)" : "");
      case "failover": return s.p + " got no acknowledgment from " + (s.to || "a replica") + " for" + k + " (attempt " + s.attempt + ") and tried the next replica";
      case "stored": return s.p + " stored the entry at leaf" + k;
      case "done": return s.p + " received the leaf's notice: indexed in " + fmtMs(s.ms);
      case "fail": return s.p + " gave up at depth " + s.d + k;
      default: return s.p + " " + s.e;
    }
  }
  function drawPath(run, i, list, summary) {
    var item = run.paths[i];
    list.textContent = "";
    summary.textContent = "";
    if (!item) return;
    var mOf = machines(run);
    [["CID", item.cid], ["origin", item.origin], ["INDEX deliveries", item.hops], ["failovers", item.failovers],
     ["result", item.ok ? "indexed" + (item.ms != null ? " in " + fmtMs(item.ms) : "") : "not acknowledged"]].forEach(function (p) {
      var span = document.createElement("span"), b = document.createElement("strong");
      b.textContent = String(p[1]);
      span.append(p[0] + " ", b);
      summary.append(span);
    });
    item.steps.forEach(function (s) {
      var li = document.createElement("li");
      li.className = (s.e === "fail" || s.e === "failover") ? "bad" : "m-" + (mOf[s.p] || "other");
      var when = document.createElement("span");
      when.className = "when";
      when.textContent = "+" + fmtMs(s.t);
      var what = document.createElement("span");
      what.className = "what";
      what.textContent = pathText(s);
      if (s.err) {
        var err = document.createElement("span");
        err.className = "err";
        err.textContent = s.err;
        what.append(err);
      }
      li.append(when, what);
      list.append(li);
    });
  }

  /* ---------- comparison ---------- */
  function cmpCdf(T, group) {
    var opt = base(T);
    opt.grid = { left: 48, right: 24, top: 34, bottom: 36 };
    opt.xAxis = valueAxis(T, { type: "log", name: "search latency (ms)", nameLocation: "middle", nameGap: 24,
      axisLine: { show: true, lineStyle: { color: T.axis } } });
    opt.yAxis = valueAxis(T, { min: 0, max: 1, interval: 0.25,
      axisLabel: { color: T.muted, fontSize: 11, formatter: function (v) { return v * 100 + "%"; } } });
    opt.tooltip.trigger = "axis";
    opt.tooltip.formatter = function (ps) {
      return ps.map(function (p) { return row(p.color, p.seriesName, fmtPct(p.value[1]) + " ≤ " + fmtMs(p.value[0])); }).join("");
    };
    opt.series = group.runs.map(function (tok, i) {
      return { type: "line", name: DATA.labels[tok], step: "end", showSymbol: false,
        color: i < T.cat.length ? T.cat[i] : T.other, lineStyle: { width: 2 }, data: RUNS[tok].cdf.search || [] };
    });
    return { option: opt, height: 300 };
  }
  function cmpRecall(T, group) {
    var opt = base(T);
    opt.grid = { left: 44, right: 24, top: 34, bottom: 40 };
    opt.xAxis = valueAxis(T, { name: "peers down when the search started", nameLocation: "middle", nameGap: 26,
      minInterval: 1, min: 0, max: function (v) { return Math.max(1, v.max + 1); },
      axisLine: { show: true, lineStyle: { color: T.axis } }, splitLine: { show: false } });
    opt.yAxis = valueAxis(T, { min: 0, max: 1, interval: 0.25,
      axisLabel: { color: T.muted, fontSize: 11, formatter: function (v) { return v * 100 + "%"; } } });
    opt.tooltip.trigger = "item";
    opt.tooltip.formatter = function (p) {
      var r = p.data.raw;
      return "<strong>" + esc(p.seriesName) + "</strong> · " + r[0] + " peers down" + row(null, "searches", r[1]) +
        row(null, "exact", fmtPct(r[4])) + row(null, "complete", fmtPct(r[3])) + row(null, "mean recall", r[2] == null ? "–" : r[2].toFixed(3));
    };
    opt.series = group.runs.map(function (tok, i) {
      return { type: "line", name: DATA.labels[tok], symbol: "circle", symbolSize: 8,
        color: i < T.cat.length ? T.cat[i] : T.other, lineStyle: { width: 2 },
        itemStyle: { borderColor: T.bg, borderWidth: 2 },
        data: RUNS[tok].recallByDown.map(function (r) { return { value: [r[0], r[4]], raw: r }; }) };
    });
    return { option: opt, height: 300 };
  }

  var BUILDERS = {
    timeline: timeline, cdf: cdf, recall: recall, load: load, connected: connected,
    logs: logs, failovers: failovers, visited: visited, tradeoff: tradeoff, hops: hops, tree: tree
  };
  var EMPTY = {
    cdf: "No successful calls to plot.", recall: "No searches in this run.",
    load: "No status samples from live peers.", connected: "No connected-peer counts in the status samples.",
    logs: "No warnings or errors in the peer logs.", failovers: "No replica failovers in the traces.",
    visited: "No traced queries.", tradeoff: "No search could be matched to a traced query.", hops: "No traced insertions.", tree: "No traced query to show."
  };

  /* ---------- chart registry, theme and resize ---------- */
  var registry = [];
  function draw(entry) {
    if (typeof echarts === "undefined") {
      entry.el.textContent = "Charts need the ECharts library from cdnjs.cloudflare.com, which did not load.";
      entry.el.className = "plot-msg";
      return;
    }
    var spec = entry.build(theme());
    if (entry.chart) { entry.chart.dispose(); entry.chart = null; }
    if (!spec) {
      entry.el.textContent = entry.empty;
      entry.el.className = "plot-msg";
      return;
    }
    entry.el.style.height = spec.height + "px";
    entry.chart = echarts.init(entry.el, null, { renderer: "canvas" });
    entry.chart.setOption(spec.option);
  }
  function drawTab(id) {
    registry.forEach(function (e) { if (e.tab === id && !e.drawn) { e.drawn = true; draw(e); } });
  }
  function redrawAll() {
    registry.forEach(function (e) { if (e.drawn) draw(e); });
  }
  var resizer = typeof ResizeObserver === "function" ? new ResizeObserver(function (entries) {
    entries.forEach(function (en) {
      registry.forEach(function (e) { if (e.el === en.target && e.chart) e.chart.resize(); });
    });
  }) : null;

  document.querySelectorAll(".plot[data-chart]").forEach(function (el) {
    var kind = el.dataset.chart, tab = el.closest("section.tab").id;
    var entry = { el: el, tab: tab, empty: EMPTY[kind] || "Nothing to plot.", drawn: false, chart: null };
    if (kind === "cmp-cdf" || kind === "cmp-recall") {
      var group = DATA.groups[+el.dataset.group];
      entry.build = function (T) { return (kind === "cmp-cdf" ? cmpCdf : cmpRecall)(T, group); };
    } else {
      var run = RUNS[el.dataset.run];
      entry.build = function (T) { return BUILDERS[kind](T, run, el); };
    }
    registry.push(entry);
    if (resizer) resizer.observe(el);
  });

  document.querySelectorAll("select[data-trees]").forEach(function (sel) {
    var run = RUNS[sel.dataset.trees];
    var out = document.getElementById(sel.dataset.summary);
    var plot = registry.filter(function (e) { return e.el.dataset.select === sel.id; })[0];
    treeSummary(run, +sel.value, out);
    sel.addEventListener("change", function () {
      treeSummary(run, +sel.value, out);
      if (plot && plot.drawn) draw(plot);
    });
  });
  document.querySelectorAll("select[data-paths]").forEach(function (sel) {
    var run = RUNS[sel.dataset.paths];
    var list = document.getElementById(sel.dataset.list), summary = document.getElementById(sel.dataset.summary);
    drawPath(run, +sel.value, list, summary);
    sel.addEventListener("change", function () { drawPath(run, +sel.value, list, summary); });
  });

  var media = window.matchMedia("(prefers-color-scheme: dark)");
  if (media.addEventListener) media.addEventListener("change", redrawAll);
  new MutationObserver(redrawAll).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  /* ---------- tabs and deep links (#overview, #<run>, #<run>-timeline, #compare) ---------- */
  var panels = Array.prototype.slice.call(document.querySelectorAll("main > section.tab"));
  var links = Array.prototype.slice.call(document.querySelectorAll(".tabs a[data-tab]"));
  function show(id) {
    panels.forEach(function (p) { p.hidden = p.id !== id; });
    links.forEach(function (a) {
      if (a.dataset.tab === id) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current");
    });
    drawTab(id);
  }
  function route(scroll) {
    var id = location.hash.slice(1);
    var target = id ? document.getElementById(id) : null;
    var panel = target ? (target.classList.contains("tab") ? target : target.closest("section.tab")) : null;
    panel = panel || panels[0];
    show(panel.id);
    if (!scroll) return;
    if (target && target !== panel) target.scrollIntoView({ block: "start" });
    else if (window.scrollY > panel.offsetTop) panel.scrollIntoView({ block: "start" });
  }
  window.addEventListener("hashchange", function () { route(true); });
  route(true);
})();
