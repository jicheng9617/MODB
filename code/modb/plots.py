import csv
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple


COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b"]


def _read_rows(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _mean(vals: Iterable[float]) -> float:
    vals = list(vals)
    return sum(vals) / float(len(vals)) if vals else 0.0


def write_line_plot(csv_path: str, out_path: str, y_col: str, title: str) -> None:
    rows = _read_rows(csv_path)
    grouped: Dict[Tuple[str, int], List[float]] = defaultdict(list)
    for row in rows:
        if int(row["stopped"]) != 1:
            continue
        grouped[(row["method"], int(row["W_requested"]))].append(float(row[y_col]))
    series: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    for (method, width), vals in grouped.items():
        series[method].append((width, _mean(vals)))
    for method in series:
        series[method].sort()

    xs = sorted({x for pts in series.values() for x, _ in pts})
    ys = [y for pts in series.values() for _, y in pts]
    if not xs or not ys:
        return
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = 0.0, max(ys) * 1.08
    if ymax <= 0:
        ymax = 1.0

    width_px, height_px = 900, 520
    left, right, top, bottom = 80, 30, 50, 70
    plot_w = width_px - left - right
    plot_h = height_px - top - bottom

    def sx(x: float) -> float:
        if xmax == xmin:
            return left + plot_w / 2
        return left + (x - xmin) / (xmax - xmin) * plot_w

    def sy(y: float) -> float:
        return top + plot_h - (y - ymin) / (ymax - ymin) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" viewBox="0 0 {width_px} {height_px}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width_px/2}" y="28" text-anchor="middle" font-family="Arial" font-size="20">{title}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#333"/>',
        f'<text x="{width_px/2}" y="{height_px-20}" text-anchor="middle" font-family="Arial" font-size="15">Pareto width W</text>',
        f'<text x="18" y="{height_px/2}" transform="rotate(-90 18,{height_px/2})" text-anchor="middle" font-family="Arial" font-size="15">{y_col}</text>',
    ]
    for x in xs:
        px = sx(x)
        parts.append(f'<line x1="{px:.1f}" y1="{top+plot_h}" x2="{px:.1f}" y2="{top+plot_h+5}" stroke="#333"/>')
        parts.append(f'<text x="{px:.1f}" y="{top+plot_h+22}" text-anchor="middle" font-family="Arial" font-size="12">{x}</text>')
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = ymin + frac * (ymax - ymin)
        py = sy(y)
        parts.append(f'<line x1="{left-5}" y1="{py:.1f}" x2="{left}" y2="{py:.1f}" stroke="#333"/>')
        parts.append(f'<text x="{left-8}" y="{py+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{y:.1f}</text>')
        parts.append(f'<line x1="{left}" y1="{py:.1f}" x2="{left+plot_w}" y2="{py:.1f}" stroke="#eee"/>')

    for idx, (method, pts) in enumerate(sorted(series.items())):
        color = COLORS[idx % len(COLORS)]
        points = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{points}"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="{color}"/>')
        ly = top + 18 + idx * 20
        parts.append(f'<rect x="{left+plot_w-190}" y="{ly-10}" width="12" height="12" fill="{color}"/>')
        parts.append(f'<text x="{left+plot_w-172}" y="{ly}" font-family="Arial" font-size="12">{method}</text>')
    parts.append("</svg>")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def write_heatmap(counts, out_path: str, title: str) -> None:
    k = len(counts)
    d = len(counts[0][0])
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    values = []
    for obj in range(d):
        row = []
        for i, j in pairs:
            row.append(counts[i][j][obj] + counts[j][i][obj])
        values.append(row)
    vmax = max([v for row in values for v in row] + [1])
    cell_w, cell_h = 18, 28
    left, top = 80, 55
    width_px = left + cell_w * len(pairs) + 30
    height_px = top + cell_h * d + 80

    def color(v: int) -> str:
        t = v / float(vmax)
        r = int(245 - 190 * t)
        g = int(248 - 120 * t)
        b = int(255 - 30 * t)
        return f"#{r:02x}{g:02x}{b:02x}"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" viewBox="0 0 {width_px} {height_px}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width_px/2}" y="26" text-anchor="middle" font-family="Arial" font-size="18">{title}</text>',
    ]
    for obj in range(d):
        y = top + obj * cell_h
        parts.append(f'<text x="{left-10}" y="{y+18}" text-anchor="end" font-family="Arial" font-size="12">d{obj}</text>')
        for col, (i, j) in enumerate(pairs):
            x = left + col * cell_w
            v = values[obj][col]
            parts.append(f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{color(v)}" stroke="#fff"/>')
    for col, (i, j) in enumerate(pairs):
        if col % max(1, len(pairs) // 20) == 0:
            x = left + col * cell_w + cell_w / 2
            parts.append(f'<text x="{x}" y="{top+d*cell_h+12}" transform="rotate(60 {x},{top+d*cell_h+12})" font-family="Arial" font-size="9">{i}-{j}</text>')
    parts.append(f'<text x="{left}" y="{height_px-20}" font-family="Arial" font-size="12">Max cell count: {vmax}</text>')
    parts.append("</svg>")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
