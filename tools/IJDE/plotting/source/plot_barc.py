"""Redraw BARC supplementary figures from the accompanying aggregate CSVs.

Called by rebuild.py. Inputs retain the original four-field cohorts.
"""
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

WIDTH_MM = 180.34
WIDTH = WIDTH_MM / 25.4 * 72  # Layout coordinates below are in PDF points.
NAVY, TEAL, RUST = "#17334A", "#007C79", "#B75322"
MUTED, RULE, LINK = "#435D70", "#D4E0E5", "#A6B8C2"
# Colour, shape and fill. The date symbols are shared by S4a and S5.
PRIMARY = (NAVY, "o", True)
COMMON = (TEAL, "D", False)
GLOBAL = (RUST, "^", True)
QUOTA = (TEAL, "s", True)

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 8.2, "text.color": NAVY, "axes.labelcolor": NAVY,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.8,
    "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
    "axes.linewidth": 0.65, "axes.edgecolor": MUTED, "axes.labelsize": 8.4,
    "figure.facecolor": "white", "axes.facecolor": "none",
    "svg.hashsalt": "barc", "savefig.bbox": None,
}


def read_table(data, name):
    with (data / f"{name}.csv").open(encoding="utf-8-sig", newline="") as infile:
        return list(csv.DictReader(infile))


def signed(x, places=1):
    return f"{x:+.{places}f}".replace("-", "−")


def three(x):
    return x.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)


def contrast(row, score):
    # Prefer the printed contrast. Where absent, subtract the printed means.
    diff = Decimal(row[f"rho_cs_{score}"]) - Decimal(row[f"rho_ba_{score}"])
    reported = row[f"reported_delta_{score}"]
    value = Decimal(reported) if reported else diff
    assert abs(value - diff) <= Decimal("0.0001") and three(diff) == three(value)
    return value


def check_data(scores, windows, intervals):
    assert (len(scores), len(windows), len(intervals)) == (5, 6, 8)
    assert [(r["window"], r["dates"]) for r in windows] == [
        (w, d) for w in ("W0", "W1", "W2") for d in ("Primary", "Common")]
    for row, key in zip(scores, ("neg_ndvi", "ba_abs", "cs_abs", "ba_signed", "cs_signed")):
        assert [int(row[k]) for k in ("fields", "pixels", "selected", "targets")] == [4, 1988, 397, 396]
        for index, date in enumerate(("primary", "common")):
            assert row[f"rho_{date}"] == windows[index][f"rho_{key}"]
        for rule in ("global", "quota"):
            hits = Decimal(row[f"{rule}_hits"])
            pct = (100 * hits / Decimal(row["targets"])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            assert pct == Decimal(row[f"{rule}_recall_pct"])
    assert len({r["field"] for r in intervals}) == 4
    assert sum(int(r["pixels"]) for r in intervals[::2]) == 1988
    assert sum(int(r["within_field_targets"]) for r in intervals[::2]) == 396
    for first, second in zip(intervals[::2], intervals[1::2]):
        assert (first["block_m"], second["block_m"]) == ("50", "100")
        for key in ("field", "pixels", "recall_delta_pp"):
            assert first[key] == second[key]
        for r in (first, second):
            assert int(r["within_field_targets"]) == int(r["within_field_selected"]) == int(r["pixels"]) // 5
            assert float(r["ci95_lower_pp"]) <= float(r["recall_delta_pp"]) <= float(r["ci95_upper_pp"])
            assert int(r["bootstrap_replicates"]) == 2000


def layout(height, n, left, right, bottom, top, gap=0):
    fig, axes = plt.subplots(1, n, figsize=(WIDTH / 72, height / 72), dpi=300, squeeze=False)
    w = (WIDTH - left - right - gap * (n - 1)) / n
    fig.subplots_adjust(left=left / WIDTH, right=1 - right / WIDTH, bottom=bottom / height,
                        top=1 - top / height, wspace=gap / w)
    for ax in axes[0]:
        ax.set_yticks([])
        ax.tick_params(axis="x", length=3, width=0.65, pad=3)
    return fig, tuple(axes[0])


def at(ax, x, y, text, *, size=8.2, color=NAVY, bold=False, align="left", header=False):
    # x is measured from the left page edge. y is either a data row or a top margin.
    fig = ax.figure
    if header:
        trans = fig.transFigure
        y = 1 - y / (fig.get_figheight() * 72)
    else:
        trans = blended_transform_factory(fig.transFigure, ax.transData)
    artist = ax.text(x / WIDTH, y, text, va="center", ha=align, color=color, fontsize=size,
                     fontweight="bold" if bold else "normal", transform=trans, clip_on=False)
    return artist


def heading(ax, x, y, text, size=8.5, **kwargs):
    return at(ax, x, y, text, bold=True, size=size, header=True, **kwargs)


def symbol(style, size=5):
    color, shape, filled = style
    return dict(marker=shape, markersize=size, markerfacecolor=color if filled else "white",
                markeredgecolor=color, markeredgewidth=0.8 if filled else 1.15, linestyle="none")


def key(ax, x, y, style, label):
    fig = ax.figure
    mark = Line2D([x / WIDTH], [1 - y / (fig.get_figheight() * 72)],
                  transform=fig.transFigure, **symbol(style, 4.6))
    fig.add_artist(mark)
    at(ax, x + 7, y, label, size=8.0, header=True)


def rule(ax, y, strong=False):
    trans = blended_transform_factory(ax.figure.transFigure, ax.transData)
    ax.plot([8 / WIDTH, 1 - 8 / WIDTH], [y, y], color=LINK if strong else RULE, lw=0.7 if strong else 0.55,
            transform=trans, clip_on=False, zorder=0, solid_capstyle="butt")


def linked_pair(ax, y, values, styles, labels):
    assert values[0] < values[1]
    ax.plot(values, [y, y], color=LINK, linewidth=1.6, solid_capstyle="round", zorder=1)
    for x, style, text, gap in zip(values, styles, labels, (-6.5, 6.5)):
        ax.plot(x, y, **symbol(style, 4.6), zorder=2)
        ax.annotate(text, (x, y), xytext=(gap, 0), textcoords="offset points",
                    va="center", ha="right" if gap < 0 else "left",
                    color=style[0], fontsize=8.0)


def s4(rows):
    fig, (a, b) = layout(205, 2, left=107, right=10, bottom=35, top=42, gap=28)
    titles = ("(a)  Association with lower yield", "(b)  Pooled low-yield target hits")
    styles = [(PRIMARY, COMMON), (GLOBAL, QUOTA)]
    labels = [("Primary dates", "Common dates"), ("Global ranking", "Field quotas")]
    for ax, title, pair, names in zip((a, b), titles, styles, labels):
        ax.set_ylim(4.5, -0.5)
        left = WIDTH * ax.get_position().x0
        heading(ax, left, 11, title, 9)
        key(ax, left + 3, 29, pair[0], names[0])
        key(ax, left + 96, 29, pair[1], names[1])
    a.set_xlim(0.30, 0.70)
    a.set_xticks([0.30, 0.40, 0.50, 0.60, 0.70])
    a.set_xlabel("Equal-field mean Spearman ρ", labelpad=5)
    b.set_xlim(120, 240)
    b.set_xticks([120, 140, 160, 180, 200, 220, 240])
    b.set_xlabel("Hits out of 396 targets (397 selected)", labelpad=5)
    heading(a, 9, 29, "Score")
    for i, row in enumerate(rows):
        rule(a, i - 0.5, strong=i == 0)
        at(a, 9, i, row["score"])
        rho = [row[k] for k in ("rho_primary", "rho_common")]
        hits = [row[k] for k in ("global_hits", "quota_hits")]
        linked_pair(a, i, list(map(float, rho)), styles[0], rho)
        linked_pair(b, i, list(map(int, hits)), styles[1], hits)
    return fig


def s5(rows):
    fig, (a, b) = layout(204, 2, left=189, right=46, bottom=36, top=26, gap=52)
    for x, label in ((9, "Window"), (69, "Dates"), (119, "Fields"), (152, "Pixels")):
        heading(a, x, 13, label, 8.25)
    for ax, title in ((a, "(a)  Absolute deviation"), (b, "(b)  Signed deficit")):
        ax.set_ylim(5.5, -0.5)
        ax.set_xlim(-0.11, 0.11)
        ax.set_xticks([-0.10, 0, 0.10], ["−0.10", "0", "+0.10"])
        ax.axvline(0, lw=0.8, color=MUTED, zorder=1)
        heading(ax, WIDTH * ax.get_position().x0, 13, title, 8.9)
    fig.text((a.get_position().x0 + b.get_position().x1) / 2, 10 / 204,
             "Difference in equal-field mean Spearman ρ (CS − BA)",
             ha="center", va="center", fontsize=8.4)
    for i, row in enumerate(rows):
        if i % 2 == 0:
            rule(a, i - 0.5, strong=i == 0)
            window = {"W0": "Full season", "W1": "Pre-harvest", "W2": "Extended"}[row["window"]]
            at(a, 9, i + 0.25, row["window"], bold=True)
            at(a, 9, i + 0.75, window, size=7.6, color=MUTED)
        style = PRIMARY if row["dates"] == "Primary" else COMMON
        at(a, 69, i, row["dates"], color=style[0])
        at(a, 131, i, row["fields"], align="center")
        at(a, 174, i, f'{int(row["pixels"]):,}', align="right")
        for ax, score in ((a, "abs"), (b, "signed")):
            diff = contrast(row, score)
            ax.hlines(i, 0, float(diff), colors=style[0], lw=1.65, zorder=2)
            ax.plot(float(diff), i, **symbol(style, 4.9), zorder=3)
            at(ax, WIDTH * ax.get_position().x1 + 36, i, signed(three(diff), 3),
               align="right", color=style[0], size=8.0)
    return fig


def s6(rows):
    fig, (ax,) = layout(219, 1, left=145, right=126, bottom=36, top=27)
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(-12, 19)
    ax.set_xticks([-10, -5, 0, 5, 10, 15])
    ax.set_xlabel("Recall difference in percentage points (CS signed deficit − (−NDVI))", labelpad=5)
    for x in (-10, -5, 5, 10, 15):
        ax.axvline(x, color=RULE, lw=0.45, ls=(0, (2.5, 3)), zorder=0)
    ax.axvline(0, lw=0.95, color=MUTED, zorder=1)
    heading(ax, 9, 13, "Field")
    heading(ax, 115, 13, "Block size", align="center")
    heading(ax, 151, 13, "Higher for −NDVI", size=8.1, color=MUTED)
    heading(ax, 379, 13, "Higher for signed CS", size=8.1, align="right", color=MUTED)
    heading(ax, 411, 13, "Δ (pp)", align="center")
    heading(ax, 470, 13, "95% CI (pp)", align="center")
    for i, r in enumerate(rows):
        group = i // 2
        if i % 2 == 0:
            rule(ax, group - 0.5, strong=i == 0)
            at(ax, 9, group, r["field"], size=8.2)
        y = group + (-0.185 if i % 2 == 0 else 0.185)
        style = PRIMARY if r["block_m"] == "50" else QUOTA
        point, lo, hi = [float(r[k]) for k in ("recall_delta_pp", "ci95_lower_pp", "ci95_upper_pp")]
        ax.hlines(y, lo, hi, colors=style[0], linewidth=1.4, zorder=2)
        ax.vlines([lo, hi], y - 0.065, y + 0.065, colors=style[0], linewidth=1, zorder=2)
        ax.plot(point, y, **symbol(style, 4.7), zorder=3)
        at(ax, 128, y, r["block_m"] + " m", align="right", color=style[0])
        at(ax, 421, y, signed(point), align="right", color=style[0])
        at(ax, 470, y, f"[{signed(lo)}, {signed(hi)}]", align="center", color=style[0])
    return fig


def save(fig, out, stem, audit):
    fig.canvas.draw()
    if len(fig.axes) == 2:
        aa, bb = [ax.get_window_extent() for ax in fig.axes]
        assert aa.x1 < bb.x0 and abs(aa.width - bb.width) < 0.1
        assert max(abs(aa.y0 - bb.y0), abs(aa.y1 - bb.y1)) < 0.1
        heads = [next(t for t in ax.texts if t.get_text().startswith(("(a)", "(b)"))) for ax in fig.axes]
        assert abs(heads[0].get_window_extent().y0 - heads[1].get_window_extent().y0) < 0.1
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        qa = out / "qa"
        qa.mkdir(exist_ok=True)
        require_matplotlib_panel_alignment(
            fig, json_out=qa / f"{stem}.alignment.json", overlay_svg=qa / f"{stem}.alignment.svg",
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    for folder in ("figures", "svg", "preview"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figures" / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "svg" / f"{stem}.svg", metadata={"Date": None})
    fig.savefig(out / "preview" / f"{stem}.png", dpi=600)
    plt.close(fig)


def render(stem, data, output, audit=False):
    source, draw, n_rows = {
        "FigS4": ("S4", s4, 5), "FigS5": ("S5", s5, 6), "FigS6": ("S6", s6, 8)
    }[stem]
    rows = read_table(data, source)
    if len(rows) != n_rows:
        raise ValueError(f"{source}.csv requires {n_rows} input rows for this layout")
    expected = {"S4": ("S5", "S6"), "S5": ("S4", "S6"), "S6": ("S4", "S5")}
    if all((data / (name + ".csv")).is_file() for name in expected[source]):
        check_data(*[read_table(data, name) for name in ("S4", "S5", "S6")])
    with mpl.rc_context(STYLE):
        save(draw(rows), output, stem, audit)
