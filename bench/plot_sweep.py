"""plot_sweep.py : turns bench_sweep.csv into charts and a summary table for a write-up.

Usage:
    python plot_sweep.py sweep.csv                    # PNGs + summary.md next to the CSV
    python plot_sweep.py sweep.csv --out charts --dark --label "Ryzen 9 9900X"

The ceiling ("what the hardware could do") is computed per data point, not fixed up front:

    ceiling = FLOP per cycle per core  x  clock measured during that run  x  cores used

    FLOP per cycle per core  comes from the FMA microbenchmark rows (kernel = fma_peak):
                             measured GFLOP/s / (measured GHz x cores used), per thread count.
                             Falls back to the spec value 64 (2 FMA pipes x 16 FP32 lanes x 2 FLOP)
                             only when the CSV has no FMA rows.
    clock                    eff_ghz_avg of that row. Rows too short to measure a clock use the
                             FMA run's own clock for that thread count (or 5.6 GHz max boost
                             when nothing was measured).
    cores used               min(threads, --cores); SMT threads share their core's FMA units.

Each chart footnote says which of these were used. Writes (square shapes only):
    overview.png            all panels
    throughput.png          GFLOP/s for MiniTensor, OpenBLAS and the ceiling (log scale)
    pct_of_ceiling.png      MiniTensor and OpenBLAS as % of the ceiling
    pct_of_openblas.png     MiniTensor GFLOP/s / OpenBLAS GFLOP/s   (needs openblas rows)
    speedup.png             N-thread / 1-thread, MiniTensor and OpenBLAS
    clock.png               measured clock per run                   (needs eff_ghz columns)
    pow2_penalty.png        each power of 2 vs its non-power-of-2 neighbours
    summary.md              every number, the FMA results, method and references

Needs: pip install matplotlib
"""
import argparse
import csv
import os
import textwrap
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullLocator  # noqa: E402

# Categorical slots in fixed order (light, dark). Thread counts take slots in ascending order.
SLOTS = [("#257de0", "#338ced"), ("#f47230", "#e76624"), ("#00b894", "#00a888"), ("#6a4ce2", "#9887ef")]
THEME = {
    False: dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e7e7e7"),
    True: dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#303030"),
}
X_TICKS = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
SPEC_FLOP_PER_CYCLE = 64.0  # 2 FMA pipes x 16 FP32 lanes (512 bit) x 2 FLOP (multiply + add)
SPEC_MAX_BOOST_GHZ = 5.6

REFERENCES = [
    ("AMD Ryzen 9 9900X product page (12 cores / 24 threads, 4.4 GHz base, up to 5.6 GHz max boost, AVX-512)",
     "https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-9-9900x.html"),
    ("AMD, Hot Chips 2024, \"Zen 5\" (Cohen & Subramony): full 512b AVX-512 FP datapath, 4 FP pipes; "
     "\"Granite Ridge\" desktop SoC: 512b datapath for FP",
     "https://www.hc2024.hotchips.org/assets/program/conference/day2/24_HC2024.AMD.Cohen.Subramony.final.pdf"),
    ("AMD, Software Optimization Guide for the AMD Zen5 Microarchitecture, pub. 58455 rev 1.00 (Aug 2024): "
     "instruction latency/throughput tables",
     "https://docs.amd.com/v/u/en-US/58455_1.00"),
    ("A. Yee, \"Zen5's AVX512 Teardown\" (numberworld.org): desktop Zen 5 does 2 x 512-bit FMA per cycle; "
     "heavy AVX-512 clocks drop well below max boost (thermal-based, no fixed AVX offset)",
     "https://www.numberworld.org/blogs/2024_8_7_zen5_avx512_teardown"),
    ("OpenBLAS, optimized BLAS library (reference sgemm)", "https://github.com/OpenMathLib/OpenBLAS"),
]


# ----------------------------------------------------------------------------- data

def fnum(v):
    v = (v or "").strip()
    return float(v) if v else None


def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for key in ("m", "k", "n", "threads", "reps"):
                r[key] = int(r[key])
            for key in ("median_ms", "min_ms", "max_ms", "gflops_median", "gflops_best"):
                r[key] = float(r[key])
            r["ghz"] = fnum(r.get("eff_ghz_avg"))
            rows.append(r)
    return rows


def is_pow2(x):
    return x > 0 and (x & (x - 1)) == 0


class Data:
    def __init__(self, rows, cores):
        self.cores = cores
        self.gf = defaultdict(lambda: defaultdict(dict))   # kernel -> threads -> {N: GFLOP/s}
        self.ghz = defaultdict(lambda: defaultdict(dict))  # kernel -> threads -> {N: GHz}
        self.fma = {}                                      # threads -> (GFLOP/s best, GHz or None)
        for r in rows:
            if r["kernel"] == "fma_peak":
                self.fma[r["threads"]] = (r["gflops_best"], r["ghz"])
                continue
            if not (r["m"] == r["k"] == r["n"]):
                continue
            self.gf[r["kernel"]][r["threads"]][r["n"]] = r["gflops_median"]
            if r["ghz"]:
                self.ghz[r["kernel"]][r["threads"]][r["n"]] = r["ghz"]
        self.threads = sorted(self.gf["optimized"])
        self.has_blas = bool(self.gf["openblas"])
        self.methods = set()

    def used(self, tc):
        return min(tc, self.cores)

    def flop_per_cycle(self, tc):
        """Per core, measured by the FMA microbenchmark when possible."""
        if tc in self.fma and self.fma[tc][1]:
            return self.fma[tc][0] / (self.fma[tc][1] * self.used(tc)), "measured"
        return SPEC_FLOP_PER_CYCLE, "spec"

    def ceiling(self, kernel, tc, n):
        """GFLOP/s the cores could reach at the clock they actually ran at for this point."""
        fpc, src = self.flop_per_cycle(tc)
        ghz = self.ghz[kernel][tc].get(n)
        if ghz and (src == "measured" or tc not in self.fma):
            self.methods.add(f"{src}-fpc x run-clock")
            return fpc * ghz * self.used(tc)
        if tc in self.fma:  # no clock for this short run: the FMA run at this thread count is the ceiling
            self.methods.add("fma-peak (no run clock)")
            return self.fma[tc][0]
        self.methods.add("spec x max-boost")
        return SPEC_FLOP_PER_CYCLE * SPEC_MAX_BOOST_GHZ * self.used(tc)

    def method_note(self):
        parts = []
        meas = [tc for tc in self.threads if self.flop_per_cycle(tc)[1] == "measured"]
        if "measured-fpc x run-clock" in self.methods:
            fpcs = ", ".join(f"{self.flop_per_cycle(tc)[0]:.1f} ({tc}t)" for tc in meas)
            parts.append(f"FLOP/cycle/core measured by FMA microbenchmark: {fpcs}")
        if "spec-fpc x run-clock" in self.methods or "spec x max-boost" in self.methods:
            parts.append(f"spec FLOP/cycle/core = {SPEC_FLOP_PER_CYCLE:g} (2 FMA pipes x 16 FP32 lanes x 2; AMD Hot Chips 2024, Zen5 SOG 58455)")
        if any("run-clock" in m for m in self.methods):
            parts.append("x clock measured during each run (Windows performance counters)")
        if "fma-peak (no run clock)" in self.methods:
            fma = ", ".join(f"{self.fma[tc][0]:,.0f} GFLOP/s ({tc}t)" for tc in sorted(self.fma))
            parts.append(f"where no clock could be paired, the measured FMA microbenchmark peak at that thread count: {fma}")
        if "spec x max-boost" in self.methods:
            parts.append(f"no clock measured: {SPEC_MAX_BOOST_GHZ} GHz max boost (AMD spec page)")
        if any("run-clock" in m or "max-boost" in m for m in self.methods):
            parts.append("x cores used (SMT threads share a core's FMA units)")
        return "Ceiling = " + "; ".join(parts) + ". Full method and references in summary.md."


# ----------------------------------------------------------------------------- drawing helpers

def size_axis(ax, t, xs):
    ax.set_xscale("log", base=2)
    ticks = [x for x in X_TICKS if min(xs) <= x <= max(xs)]
    if len(ticks) < 2:  # few sizes, or none near a power of 2: label the sizes themselves
        ticks = sorted(set(xs))
        if len(ticks) > 8:
            ticks = ticks[:: (len(ticks) + 7) // 8]
    elif max(xs) not in ticks and max(xs) > ticks[-1] * 1.5:
        ticks.append(max(xs))
    ax.set_xticks(ticks)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.set_xlim(min(xs) / 1.25, max(xs) * 2.3)  # room for end labels
    ax.set_xlabel("Matrix size N  (N x N times N x N, log scale)", color=t["muted"])


def style(ax, t, title, ylabel, subtitle=None):
    ax.set_facecolor(t["surface"])
    ax.set_title(title, loc="left", color=t["text"], fontsize=12.5, fontweight="bold", pad=22 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=t["muted"], fontsize=9, va="bottom")
    ax.set_ylabel(ylabel, color=t["muted"])
    ax.grid(True, axis="y", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], labelsize=9)


def series(ax, pts, color, t, label=None, kind="ours", label_dy=0):
    """kind: ours = solid, line through non-power-of-2 sizes, powers of 2 as filled dots off the line;
    blas = dashed, no markers; ceiling = thin dotted."""
    pts = sorted(pts)
    if not pts:
        return
    if kind == "ours":
        trend = [p for p in pts if not is_pow2(p[0])]
        if len(trend) < 2:
            trend = pts
        ax.plot([x for x, _ in trend], [y for _, y in trend], color=color, linewidth=2, zorder=3)
        for x, y in pts:
            ax.plot(x, y, marker="o", markersize=6.5 if is_pow2(x) else 5.5, color=color,
                    markerfacecolor=color if is_pow2(x) else t["surface"], markeredgewidth=1.6, zorder=4)
        end = trend[-1]
    elif kind == "blas":
        ax.plot([x for x, _ in pts], [y for _, y in pts], color=color, linewidth=1.8, linestyle="--",
                alpha=0.9, zorder=2)
        end = pts[-1]
    else:
        ax.plot([x for x, _ in pts], [y for _, y in pts], color=color, linewidth=1.2, linestyle=":",
                alpha=0.9, zorder=1, marker="_" if len(pts) == 1 else None, markersize=14)
        end = pts[-1]
    if label:
        ax._end_labels = getattr(ax, "_end_labels", []) + [(end, label, t["text"] if kind == "ours" else t["muted"])]


def place_labels(ax, min_gap_pt=12):
    """Draws the end-of-line labels collected by series(), pushed apart so they never overlap."""
    items = getattr(ax, "_end_labels", [])
    if not items:
        return
    ax.figure.canvas.draw()  # final limits / transforms
    disp = [(ax.transData.transform(e)[1], e, lab, col) for e, lab, col in items]
    disp.sort(key=lambda d: d[0])
    min_gap_px = min_gap_pt * ax.figure.dpi / 72
    placed = []
    for y, e, lab, col in disp:
        if placed and y - placed[-1] < min_gap_px:
            y = placed[-1] + min_gap_px
        placed.append(y)
        dy = y - ax.transData.transform(e)[1]
        ax.annotate(lab, e, xytext=(7, dy * 72 / ax.figure.dpi), textcoords="offset points", va="center",
                    color=col, fontsize=9)
    ax._end_labels = []


def style_key(ax, t, loc, blas=False, ceiling=False, pow2=True):
    h = []
    h.append(Line2D([], [], color=t["muted"], linewidth=2, marker="o", markerfacecolor=t["surface"],
                    markeredgewidth=1.6, markersize=5.5, label="MiniTensor"))
    if pow2:
        h.append(Line2D([], [], color=t["muted"], linestyle="", marker="o", markersize=6.5,
                        label="MiniTensor, power-of-2 size"))
    if blas:
        h.append(Line2D([], [], color=t["muted"], linewidth=1.8, linestyle="--", label="OpenBLAS"))
    if ceiling:
        h.append(Line2D([], [], color=t["muted"], linewidth=1.2, linestyle=":", label="ceiling at measured clock"))
    leg = ax.legend(handles=h, loc=loc, frameon=False, fontsize=8.5)
    for txt in leg.get_texts():
        txt.set_color(t["muted"])


def name(tc):
    return "1 thread" if tc == 1 else f"{tc} threads"


def pts_of(dct):
    return list(dct.items())


# ----------------------------------------------------------------------------- panels

def panel_throughput(ax, d, colors, t):
    style(ax, t, "Throughput vs what the cores could do", "GFLOP/s (median, log scale)",
          "Dotted: ceiling at the clock each run actually ran at")
    xs = sorted({x for tc in d.threads for x in d.gf["optimized"][tc]} | set(d.gf["naive"][1]))
    size_axis(ax, t, xs)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    for tc in d.threads:
        ours = d.gf["optimized"][tc]
        series(ax, [(n, d.ceiling("optimized", tc, n)) for n in ours], colors[tc], t, kind="ceiling")
        if d.has_blas:
            series(ax, pts_of(d.gf["openblas"][tc]), colors[tc], t, kind="blas")
        series(ax, pts_of(ours), colors[tc], t, name(tc))
    if d.gf["naive"][1]:
        series(ax, pts_of(d.gf["naive"][1]), t["muted"], t, "naive", kind="blas")
    style_key(ax, t, "lower right", blas=d.has_blas, ceiling=True)


def panel_pct_ceiling(ax, d, colors, t):
    style(ax, t, "Share of the ceiling reached", "% of ceiling at measured clock",
          "How much of the cores' FMA throughput each run turned into matmul work")
    xs = sorted({x for tc in d.threads for x in d.gf["optimized"][tc]})
    size_axis(ax, t, xs)
    top = 0
    for tc in d.threads:
        ours = [(n, 100 * g / d.ceiling("optimized", tc, n)) for n, g in d.gf["optimized"][tc].items()]
        top = max([top] + [y for _, y in ours])
        if d.has_blas:
            blas = [(n, 100 * g / d.ceiling("openblas", tc, n)) for n, g in d.gf["openblas"][tc].items()]
            top = max([top] + [y for _, y in blas])
            series(ax, blas, colors[tc], t, kind="blas")
        series(ax, ours, colors[tc], t, name(tc))
    ax.set_ylim(0, 100 if top > 75 else top * 1.3)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    style_key(ax, t, "upper left", blas=d.has_blas)


def panel_pct_blas(ax, d, colors, t):
    style(ax, t, "MiniTensor relative to OpenBLAS", "MiniTensor GFLOP/s as % of OpenBLAS",
          "Same sizes, same thread count; 100% = as fast as OpenBLAS")
    xs = sorted({x for tc in d.threads for x in d.gf["optimized"][tc]})
    size_axis(ax, t, xs)
    top = 100
    for tc in d.threads:
        b = d.gf["openblas"][tc]
        p = [(n, 100 * g / b[n]) for n, g in d.gf["optimized"][tc].items() if n in b]
        top = max([top] + [y for _, y in p])
        series(ax, p, colors[tc], t, name(tc))
    ax.axhline(100, color=t["muted"], linewidth=1, linestyle=":", zorder=1)
    ax.set_ylim(0, top * 1.1)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    style_key(ax, t, "lower right")


def panel_speedup(ax, d, colors, t):
    style(ax, t, "Speedup over 1 thread", "x faster than 1 thread", "Below 1.0 the extra cores make it slower")
    one = d.gf["optimized"].get(1)
    if not one or len(d.threads) < 2:
        ax.text(0.5, 0.5, "needs a 1-thread run and at least one other", transform=ax.transAxes,
                ha="center", color=t["muted"])
        return
    size_axis(ax, t, sorted(one))
    top = 1
    for tc in d.threads:
        if tc == 1:
            continue
        ideal = d.used(tc)
        if d.has_blas and 1 in d.gf["openblas"]:
            b1, bt = d.gf["openblas"][1], d.gf["openblas"][tc]
            bp = [(n, bt[n] / b1[n]) for n in bt if n in b1]
            top = max([top] + [y for _, y in bp])
            series(ax, bp, colors[tc], t, kind="blas")
        p = [(n, g / one[n]) for n, g in d.gf["optimized"][tc].items() if n in one]
        top = max([top, ideal] + [y for _, y in p])
        series(ax, p, colors[tc], t, name(tc))
        ax.axhline(ideal, color=colors[tc], linewidth=1, linestyle=":", alpha=0.7, zorder=1)
        ax.annotate(f"perfect scaling on {ideal} cores", (min(one), ideal), xytext=(0, -3),
                    textcoords="offset points", va="top", color=t["muted"], fontsize=8.5)
    ax.axhline(1.0, color=t["muted"], linewidth=1, linestyle=":", zorder=1)
    ax.set_ylim(0, top * 1.12)
    style_key(ax, t, "lower right", blas=d.has_blas)


def panel_clock(ax, d, colors, t):
    style(ax, t, "Clock speed during each run", "effective GHz (busiest cores)",
          "Measured while the matmul ran; dashed = max boost on AMD's spec page")
    xs = sorted({x for tc in d.threads for x in d.ghz["optimized"][tc]})
    if not xs:
        ax.text(0.5, 0.5, "no clock columns in this CSV", transform=ax.transAxes, ha="center", color=t["muted"])
        return
    size_axis(ax, t, xs)
    lo = SPEC_MAX_BOOST_GHZ
    for tc in d.threads:
        p = pts_of(d.ghz["optimized"][tc])
        if p:
            lo = min([lo] + [y for _, y in p])
            series(ax, p, colors[tc], t, name(tc))
        if tc in d.fma and d.fma[tc][1]:
            ax.axhline(d.fma[tc][1], color=colors[tc], linewidth=1, linestyle=":", alpha=0.7)
    ax.axhline(SPEC_MAX_BOOST_GHZ, color=t["muted"], linewidth=1, linestyle="--")
    ax.set_ylim(max(0, lo - 0.8), SPEC_MAX_BOOST_GHZ + 0.3)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    if d.fma:
        ax.text(0.99, 0.02, "dotted: clock during the FMA peak test", transform=ax.transAxes,
                ha="right", va="bottom", color=t["muted"], fontsize=8)


def panel_pow2(ax, d, colors, t):
    style(ax, t, "Power-of-2 sizes vs their neighbours", "GFLOP/s vs nearby sizes",
          "MiniTensor at each power of 2 vs the mean of non-power-of-2 sizes within 5%")
    groups = []
    for p in X_TICKS:
        per_tc = {}
        for tc in d.threads:
            g = d.gf["optimized"][tc]
            nb = [s for s in g if not is_pow2(s) and abs(s - p) <= 0.05 * p]
            if p in g and nb:
                per_tc[tc] = g[p] / (sum(g[s] for s in nb) / len(nb))
        if per_tc:
            groups.append((p, per_tc))
    if not groups:
        ax.text(0.5, 0.5, "no power-of-2 sizes with neighbours", transform=ax.transAxes, ha="center", color=t["muted"])
        return
    width = 0.8 / max(1, len(d.threads))
    lo, hi = 1, 1
    for gi, (p, per_tc) in enumerate(groups):
        for ti, tc in enumerate(d.threads):
            if tc not in per_tc:
                continue
            x = gi + (ti - (len(d.threads) - 1) / 2) * width
            v = per_tc[tc]
            lo, hi = min(lo, v), max(hi, v)
            ax.plot([x, x], [1, v], color=colors[tc], linewidth=2, zorder=2)
            ax.plot(x, v, marker="o", markersize=7, color=colors[tc], zorder=3)
            if abs(v - 1) >= 0.15:
                ax.annotate(f"{(v - 1) * 100:+.0f}%", (x, v), xytext=(0, 9 if v > 1 else -10),
                            textcoords="offset points", ha="center", va="center", color=t["text"], fontsize=7.5)
    ax.axhline(1.0, color=t["muted"], linewidth=1, zorder=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([str(p) for p, _ in groups])
    ax.set_xlabel("Power-of-2 size N", color=t["muted"])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(min(0.4, lo - 0.15), max(1.6, hi + 0.15))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{(v - 1) * 100:+.0f}%"))
    ax.text(0.99, 0.97, "above 0 = faster than neighbours, below = slower", transform=ax.transAxes,
            ha="right", va="top", color=t["muted"], fontsize=8)
    h = [Line2D([], [], marker="o", linestyle="", color=colors[tc], markersize=7, label=name(tc)) for tc in d.threads]
    leg = ax.legend(handles=h, loc="lower left", frameon=False, fontsize=8.5)
    for txt in leg.get_texts():
        txt.set_color(t["text"])


# ----------------------------------------------------------------------------- summary

def write_summary(path, d, label):
    L = [f"# Matmul sweep summary{': ' + label if label else ''}", ""]
    if d.fma:
        L += ["## FMA peak microbenchmark", "",
              "16 independent 512-bit FMA chains per thread, no memory traffic; best of 5 runs.", "",
              "| threads | GFLOP/s | clock GHz | FLOP/cycle per core |", "|---|---|---|---|"]
        for tc in sorted(d.fma):
            g, ghz = d.fma[tc]
            fpc = f"{g / (ghz * d.used(tc)):.1f}" if ghz else "-"
            L.append(f"| {tc} | {g:,.1f} | {ghz:.2f} |  {fpc} |" if ghz else f"| {tc} | {g:,.1f} | - | - |")
        L += ["", f"Spec value for comparison: {SPEC_FLOP_PER_CYCLE:g} FLOP/cycle per core "
              "(2 FMA pipes x 16 FP32 lanes x 2 FLOP).", ""]
    L += ["## Results", "", d.method_note(), ""]
    cols = ["MiniTensor", "OpenBLAS", "ceiling", "% ceiling", "% of OpenBLAS", "GHz"] if d.has_blas else \
        ["MiniTensor", "ceiling", "% ceiling", "GHz"]
    head = "| N | naive |" + "".join(f" {c} {tc}t |" for tc in d.threads for c in cols)
    L += [head, "|" + "---|" * (head.count("|") - 1)]
    for n in sorted({x for tc in d.threads for x in d.gf["optimized"][tc]}):
        nv = d.gf["naive"][1].get(n)
        row = f"| {n}{' *' if is_pow2(n) else ''} | {nv:.2f} |" if nv else f"| {n}{' *' if is_pow2(n) else ''} | - |"
        for tc in d.threads:
            g = d.gf["optimized"][tc].get(n)
            b = d.gf["openblas"][tc].get(n) if d.has_blas else None
            c = d.ceiling("optimized", tc, n) if g else None
            ghz = d.ghz["optimized"][tc].get(n)
            cells = [f"{g:,.1f}" if g else "-"]
            if d.has_blas:
                cells.append(f"{b:,.1f}" if b else "-")
            cells += [f"{c:,.0f}" if c else "-", f"{100 * g / c:.0f}%" if g and c else "-"]
            if d.has_blas:
                cells.append(f"{100 * g / b:.0f}%" if g and b else "-")
            cells.append(f"{ghz:.2f}" if ghz else "-")
            row += "".join(f" {x} |" for x in cells)
        L.append(row)
    L += ["", "GFLOP/s are medians. * = power of 2.", "", "## References", ""]
    L += [f"{i}. {text}. {url}" for i, (text, url) in enumerate(REFERENCES, 1)]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--out", default=None, help="output folder (default: next to the CSV)")
    p.add_argument("--dark", action="store_true", help="dark background version")
    p.add_argument("--cores", type=int, default=12, help="physical cores on the chip")
    p.add_argument("--label", default="", help="CPU name etc., added to the overview title")
    a = p.parse_args()

    rows = load(a.csv)
    out = a.out or os.path.dirname(os.path.abspath(a.csv))
    os.makedirs(out, exist_ok=True)
    t = THEME[a.dark]
    sfx = "_dark" if a.dark else ""
    for r in rows:
        if "FAIL" in r["check"]:
            print(f"WARNING: {r['m']}x{r['k']}x{r['n']} {r['kernel']} t={r['threads']} failed correctness ({r['check']})")

    d = Data(rows, a.cores)
    if not d.threads:
        kinds = sorted({r["kernel"] for r in rows})
        print(f"Nothing to plot: no square 'optimized' rows in {a.csv} (kernels found: {', '.join(kinds) or 'none'}).")
        if d.fma:
            for tc, (g, ghz) in sorted(d.fma.items()):
                print(f"  FMA peak {tc} threads: {g:,.1f} GFLOP/s" + (f" at {ghz:.2f} GHz" if ghz else ""))
        return
    sizes = sorted({n for tc in d.threads for n in d.gf["optimized"][tc]})
    if len(sizes) < 3 or len(d.threads) < 2:
        print(f"Note: this CSV only has sizes {sizes} at threads {d.threads}. If you expected a full sweep, "
              "the file was probably overwritten by a later run (use --csv <name> to keep runs apart).")
    if len(d.threads) > len(SLOTS):
        print(f"Only the first {len(SLOTS)} thread counts are plotted: {d.threads[:len(SLOTS)]}")
        d.threads = d.threads[: len(SLOTS)]
    colors = {tc: SLOTS[i][1 if a.dark else 0] for i, tc in enumerate(d.threads)}

    panels = [("throughput", panel_throughput, True), ("pct_of_ceiling", panel_pct_ceiling, True)]
    if d.has_blas:
        panels.append(("pct_of_openblas", panel_pct_blas, False))
    if 1 in d.threads and len(d.threads) > 1:
        panels.append(("speedup", panel_speedup, False))
    if any(d.ghz["optimized"][tc] for tc in d.threads):
        panels.append(("clock", panel_clock, False))
    if any(p in d.gf["optimized"][tc] and any(not is_pow2(s) and abs(s - p) <= 0.05 * p for s in d.gf["optimized"][tc])
           for tc in d.threads for p in X_TICKS):
        panels.append(("pow2_penalty", panel_pow2, False))

    for _ in range(2):  # first pass fills d.methods so footnotes are complete
        for fname, fn, needs_note in panels:
            fig, ax = plt.subplots(figsize=(10, 6), facecolor=t["surface"])
            fn(ax, d, colors, t)
            if needs_note:
                fig.text(0.01, 0.01, textwrap.fill(d.method_note(), 165), color=t["muted"], fontsize=7.5,
                         va="bottom", ha="left")
                fig.tight_layout(rect=(0, 0.08, 1, 1))
            else:
                fig.tight_layout()
            place_labels(ax)
            fig.savefig(os.path.join(out, f"{fname}{sfx}.png"), dpi=200, facecolor=t["surface"])
            plt.close(fig)

    nrows = (len(panels) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(17, 5.6 * nrows), facecolor=t["surface"])
    for ax, (_, fn, _) in zip(axes.flat, panels):
        fn(ax, d, colors, t)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    fig.suptitle("MiniTensor FP32 matmul" + (f" on {a.label}" if a.label else ""), x=0.01, ha="left",
                 color=t["text"], fontsize=16, fontweight="bold")
    fig.text(0.01, 0.005, textwrap.fill(d.method_note(), 260), color=t["muted"], fontsize=8.5, va="bottom", ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97), h_pad=3, w_pad=3)
    for ax in list(axes.flat)[:len(panels)]:
        place_labels(ax)
    fig.savefig(os.path.join(out, f"overview{sfx}.png"), dpi=150, facecolor=t["surface"])
    plt.close(fig)

    write_summary(os.path.join(out, "summary.md"), d, a.label)
    print("wrote", ", ".join([f"{f}{sfx}.png" for f, _, _ in panels] + [f"overview{sfx}.png", "summary.md"]), "to", out)


if __name__ == "__main__":
    main()
