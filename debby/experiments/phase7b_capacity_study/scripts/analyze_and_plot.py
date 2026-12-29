#!/usr/bin/env python3
"""Phase 7B statistical analysis & pure-Python SVG+PNG publication graph generator.
Uses only Python stdlib + Pillow (DejaVuSans fonts) so it is 100% reproducible with
zero extra pip installs. Emits both crisp vector .svg and 2x-supersampled .png."""

import csv
import json
import math
import os
import sys
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
T_CRIT_2 = 4.302652729911275  # t_{0.025, df=2} for 3 seeds

# Colorblind-safe Okabe-Ito inspired palette
C_KHL     = "#0072B2"
C_KHL_P7A = "#56B4E9"
C_ROPE    = "#D55E00"
C_ROPE_P7 = "#E69F00"
C_GREEN   = "#009E73"
C_PURPLE  = "#CC79A7"
C_DARK    = "#22252A"
C_MUTED   = "#667085"
C_GRID    = "#E5E7EB"
C_BG      = "#FFFFFF"
C_RED     = "#B42318"
C_GRAY    = "#98A2B3"


def hex_rgba(h, a=255):
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)


def xml_esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


class Canvas:
    """Simultaneous SVG + 2x-supersampled Pillow raster canvas."""
    def __init__(self, w, h, scale=2):
        self.w, self.h, self.s = w, h, scale
        self.img = Image.new("RGBA", (w * scale, h * scale), (255, 255, 255, 255))
        self.draw = ImageDraw.Draw(self.img, "RGBA")
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
            '<style>text{font-family:DejaVu Sans,Arial,sans-serif;}</style>',
        ]
        self._fonts = {}

    def font(self, size, bold=False):
        key = (int(round(size * self.s)), bold)
        if key not in self._fonts:
            self._fonts[key] = ImageFont.truetype(FONT_BOLD if bold else FONT_REG, max(8, key[0]))
        return self._fonts[key]

    def rect(self, x, y, w, h, fill=None, stroke=None, sw=1.0, alpha=1.0):
        if fill is not None:
            self.draw.rectangle([x*self.s, y*self.s, (x+w)*self.s, (y+h)*self.s],
                                fill=hex_rgba(fill, int(255*alpha)),
                                outline=hex_rgba(stroke) if stroke else None,
                                width=max(1, int(round(sw*self.s))) if stroke else 0)
        elif stroke is not None:
            self.draw.rectangle([x*self.s, y*self.s, (x+w)*self.s, (y+h)*self.s],
                                outline=hex_rgba(stroke), width=max(1, int(round(sw*self.s))))
        fa = f'fill="{fill}" fill-opacity="{alpha:.3f}"' if fill else 'fill="none"'
        sa = f'stroke="{stroke}" stroke-width="{sw:.2f}"' if stroke else 'stroke="none"'
        self.svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" {fa} {sa}/>')

    def line(self, x1, y1, x2, y2, color=C_DARK, sw=1.2, dash=None, alpha=1.0):
        if dash is None:
            self.draw.line([(x1*self.s, y1*self.s), (x2*self.s, y2*self.s)],
                           fill=hex_rgba(color, int(255*alpha)), width=max(1, int(round(sw*self.s))))
        else:
            dx, dy = x2 - x1, y2 - y1
            dist = math.hypot(dx, dy)
            if dist > 1e-6:
                on, off = dash
                pos = 0.0
                while pos < dist:
                    end = min(dist, pos + on)
                    p1 = (x1 + dx * pos / dist, y1 + dy * pos / dist)
                    p2 = (x1 + dx * end / dist, y1 + dy * end / dist)
                    self.draw.line([(p1[0]*self.s, p1[1]*self.s), (p2[0]*self.s, p2[1]*self.s)],
                                   fill=hex_rgba(color, int(255*alpha)), width=max(1, int(round(sw*self.s))))
                    pos += on + off
        da = f'stroke-dasharray="{dash[0]},{dash[1]}"' if dash else ""
        op = f'stroke-opacity="{alpha:.3f}"' if alpha < 0.999 else ""
        self.svg.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                        f'stroke="{color}" stroke-width="{sw:.2f}" {da} {op}/>')

    def polyline(self, pts, color=C_DARK, sw=2.0, dash=None):
        if len(pts) < 2:
            return
        for i in range(len(pts) - 1):
            self.line(pts[i][0], pts[i][1], pts[i+1][0], pts[i+1][1], color=color, sw=sw, dash=dash)

    def polygon(self, pts, fill=C_KHL, alpha=0.18):
        if len(pts) < 3:
            return
        ov = Image.new("RGBA", self.img.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov, "RGBA")
        od.polygon([(x*self.s, y*self.s) for x, y in pts], fill=hex_rgba(fill, int(255*alpha)))
        self.img = Image.alpha_composite(self.img, ov)
        self.draw = ImageDraw.Draw(self.img, "RGBA")
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.svg.append(f'<polygon points="{pstr}" fill="{fill}" fill-opacity="{alpha:.3f}" stroke="none"/>')

    def marker(self, x, y, kind="circle", r=3.8, fill=C_KHL, stroke="#FFFFFF"):
        if kind == "circle":
            self.draw.ellipse([(x-r)*self.s, (y-r)*self.s, (x+r)*self.s, (y+r)*self.s],
                              fill=hex_rgba(fill), outline=hex_rgba(stroke), width=max(1, int(1.0*self.s)))
            self.svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1"/>')
        elif kind == "square":
            self.rect(x-r, y-r, 2*r, 2*r, fill=fill, stroke=stroke, sw=1.0)
        elif kind == "diamond":
            pts = [(x, y-r*1.2), (x+r*1.15, y), (x, y+r*1.2), (x-r*1.15, y)]
            self.draw.polygon([(px*self.s, py*self.s) for px, py in pts], fill=hex_rgba(fill), outline=hex_rgba(stroke))
            pstr = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
            self.svg.append(f'<polygon points="{pstr}" fill="{fill}" stroke="{stroke}" stroke-width="1"/>')
        else:  # triangle
            pts = [(x, y-r*1.25), (x+r*1.15, y+r*0.9), (x-r*1.15, y+r*0.9)]
            self.draw.polygon([(px*self.s, py*self.s) for px, py in pts], fill=hex_rgba(fill), outline=hex_rgba(stroke))
            pstr = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
            self.svg.append(f'<polygon points="{pstr}" fill="{fill}" stroke="{stroke}" stroke-width="1"/>')

    def text(self, x, y, s, size=11, color=C_DARK, bold=False, anchor="start", valign="middle", rot=0):
        f = self.font(size, bold)
        s = str(s)
        bb = self.draw.textbbox((0, 0), s, font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        if rot == 0:
            dx = 0 if anchor == "start" else (-tw/2 if anchor == "middle" else -tw)
            dy = -th/2 - bb[1] if valign == "middle" else (-bb[1] if valign == "top" else -th - bb[1])
            self.draw.text((x*self.s + dx, y*self.s + dy), s, font=f, fill=hex_rgba(color))
            self.svg.append(f'<text x="{x:.1f}" y="{y + size*0.34:.1f}" font-size="{size}" '
                            f'font-weight="{"bold" if bold else "normal"}" fill="{color}" text-anchor="{anchor}">{xml_esc(s)}</text>')
        else:
            pad = 8
            tmp = Image.new("RGBA", (tw + 2*pad, th + 2*pad), (0, 0, 0, 0))
            ImageDraw.Draw(tmp, "RGBA").text((pad - bb[0], pad - bb[1]), s, font=f, fill=hex_rgba(color))
            rt = tmp.rotate(rot, expand=True)
            self.img.alpha_composite(rt, (int(x*self.s - rt.width/2), int(y*self.s - rt.height/2)))
            self.svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
                            f'font-weight="{"bold" if bold else "normal"}" fill="{color}" '
                            f'text-anchor="middle" transform="rotate({-rot} {x:.1f} {y:.1f})">{xml_esc(s)}</text>')

    def save(self, stem):
        self.svg.append("</svg>")
        svg_path = os.path.join(FIG, stem + ".svg")
        png_path = os.path.join(FIG, stem + ".png")
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.svg))
        out = self.img.convert("RGB")
        out.save(png_path, "PNG", optimize=True)


def draw_axes(cv, x, y, w, h, title, xlabel, ylabel, xticks, yticks, xmap, ymap,
              yfmt=lambda v: f"{v:g}", xfmt=lambda v: f"{v:g}", subtitle=None):
    cv.rect(x, y, w, h, fill="#FAFBFC", stroke="#D0D5DD", sw=0.8)
    for yv in yticks:
        py = ymap(yv)
        if y <= py <= y + h:
            cv.line(x, py, x + w, py, color=C_GRID, sw=0.8)
            cv.text(x - 7, py, yfmt(yv), size=9.5, color=C_MUTED, anchor="end")
    for xv in xticks:
        px = xmap(xv)
        if x <= px <= x + w:
            cv.line(px, y, px, y + h, color=C_GRID, sw=0.8)
            cv.text(px, y + h + 13, xfmt(xv), size=9.5, color=C_MUTED, anchor="middle")
    cv.rect(x, y, w, h, fill=None, stroke="#475467", sw=1.0)
    cv.text(x + w / 2, y - 16 if subtitle else y - 12, title, size=11.5, color=C_DARK, bold=True, anchor="middle")
    if subtitle:
        cv.text(x + w / 2, y - 4, subtitle, size=8.8, color=C_MUTED, anchor="middle")
    if xlabel:
        cv.text(x + w / 2, y + h + 30, xlabel, size=10, color=C_DARK, anchor="middle")
    if ylabel:
        cv.text(x - 42, y + h / 2, ylabel, size=10, color=C_DARK, rot=90)


def draw_legend(cv, x, y, items, cols=1, col_w=170, row_h=16, fs=9.0):
    rows = (len(items) + cols - 1) // cols
    bw = cols * col_w + 14
    bh = rows * row_h + 8
    cv.rect(x, y, bw, bh, fill="#FFFFFF", stroke="#D0D5DD", sw=0.8, alpha=0.92)
    for i, (label, color, dash, kind) in enumerate(items):
        c, r = i % cols, i // cols
        lx = x + 9 + c * col_w
        ly = y + 11 + r * row_h
        cv.line(lx, ly, lx + 20, ly, color=color, sw=2.1, dash=dash)
        if kind:
            cv.marker(lx + 10, ly, kind=kind, r=3.1, fill=color)
        cv.text(lx + 26, ly, label, size=fs, color=C_DARK, anchor="start")


def mean_std_ci(vals):
    n = len(vals)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mu = sum(vals) / n
    if n == 1:
        return (mu, 0.0, 0.0)
    var = sum((v - mu) ** 2 for v in vals) / (n - 1)
    sd = math.sqrt(max(0.0, var))
    ci = (T_CRIT_2 if n == 3 else 1.96) * sd / math.sqrt(n)
    return (mu, sd, ci)


def load_csv(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def plot_series_ci(cv, xs, ys, cis, xmap, ymap, color, dash=None, kind="circle", band=True, ylo=0.0, yhi=100.0):
    if not xs:
        return
    if band and any(c > 0 for c in cis):
        upper = [(xmap(x), ymap(min(yhi, y + c))) for x, y, c in zip(xs, ys, cis)]
        lower = [(xmap(x), ymap(max(ylo, y - c))) for x, y, c in zip(xs, ys, cis)][::-1]
        cv.polygon(upper + lower, fill=color, alpha=0.14)
    pts = [(xmap(x), ymap(y)) for x, y in zip(xs, ys)]
    cv.polyline(pts, color=color, sw=2.1, dash=dash)
    for x, y in zip(xs, ys):
        cv.marker(xmap(x), ymap(y), kind=kind, r=3.3, fill=color)


def main():
    expA = load_csv("exp_a_saturation.csv")
    expB = load_csv("exp_b_training_curve.csv")
    expC = load_csv("exp_c_interference.csv")
    expD = load_csv("exp_d_distance_grid.csv")
    expF = load_csv("exp_f_failure_probe.csv")
    expG = load_csv("exp_g_arch_scaling.csv")

    summary = {"regimes": {}, "expA": {}, "expD": {}, "expG": {}, "expC": {}}

    # Helper to aggregate expA/B/D/G rows
    def agg(rows, key_fn, val_col="acc_pct"):
        g = defaultdict(list)
        for r in rows:
            g[key_fn(r)].append(float(r[val_col]))
        return {k: mean_std_ci(v) + (len(v), v) for k, v in g.items()}

    # ---------------- FIG 1: Capacity Saturation Curve ----------------
    a_acc = agg(expA, lambda r: (r["tag"], int(r["step"]), r["mode"], int(r["n_pass"])))
    a_cf  = agg(expA, lambda r: (r["tag"], int(r["step"]), r["mode"], int(r["n_pass"])), "false_cross_fact_pct")
    cv = Canvas(1280, 520)
    cv.text(640, 22, "Experiment A — KHL-v3 vs RoPE Passcode Saturation Curve (3 Seeds, Held-Out Fact Pairs)",
            size=14, bold=True, anchor="middle")
    cv.text(640, 40, "Mean accuracy and 95% t-interval across 3 seeds; chance = 1.56% (64 vals). L=512 is strictly in-window for RoPE (train gap <=512); L=1024 spans N=4..128.",
            size=9.2, color=C_MUTED, anchor="middle")

    # Left panel: Accuracy vs N
    px, py, pw, ph = 72, 86, 540, 365
    xmap1 = lambda n: px + (n / 132.0) * pw
    ymap1 = lambda v: py + ph - (v / 105.0) * ph
    draw_axes(cv, px, py, pw, ph, "Exact Retrieval Accuracy vs Passcode Count",
              "Simultaneous Passcodes (N)", "Exact Retrieval Accuracy (%)",
              [4, 16, 32, 48, 64, 96, 128], [0, 20, 40, 60, 80, 90, 100], xmap1, ymap1)
    for thr, lbl, col in [(98, "98% reliable", C_GREEN), (90, "90% strong", C_MUTED), (50, "50% failure", C_RED)]:
        cv.line(px, ymap1(thr), px + pw, ymap1(thr), color=col, sw=0.9, dash=(4, 4), alpha=0.7)
        cv.text(px + pw - 4, ymap1(thr) - 7, lbl, size=7.8, color=col, anchor="end")

    series1 = [
        ("khl3_high_cap", 7600, "fixed_L1024", "KHL-v3 high_cap @7.6K (L=1024)",      C_KHL,     None,   "circle"),
        ("rope_high_cap", 7600, "fixed_L512",  "RoPE high_cap @7.6K (L=512 in-win)",  C_ROPE,    (6, 3), "square"),
        ("rope_high_cap", 7600, "fixed_L1024", "RoPE high_cap @7.6K (L=1024)",        C_ROPE_P7, (2, 3), "triangle"),
        ("khl3_low_cap",  5200, "fixed_L512",  "KHL-v3 low_cap @5.2K (2-12p, L=512)", C_KHL_P7A, (3, 3), "diamond"),
    ]
    for tag, stp, mode, lbl, col, dash, mk in series1:
        ns = sorted(k[3] for k in a_acc if k[0] == tag and k[1] == stp and k[2] == mode)
        if not ns:
            continue
        ys = [a_acc[(tag, stp, mode, n)][0] for n in ns]
        cs = [a_acc[(tag, stp, mode, n)][2] for n in ns]
        plot_series_ci(cv, ns, ys, cs, xmap1, ymap1, col, dash=dash, kind=mk, yhi=100.0)
    # Save ALL expA (tag, step, mode) series to summary_stats.json
    for (tag, stp, mode) in sorted(set((k[0], k[1], k[2]) for k in a_acc)):
        ns = sorted(k[3] for k in a_acc if k[:3] == (tag, stp, mode))
        summary["expA"][f"{tag}_s{stp}_{mode}"] = {
            str(n): {
                "mean": round(a_acc[(tag, stp, mode, n)][0], 3),
                "std": round(a_acc[(tag, stp, mode, n)][1], 3),
                "ci95": round(a_acc[(tag, stp, mode, n)][2], 3),
                "seeds": a_acc[(tag, stp, mode, n)][4],
                "cross_fact_mean": round(a_cf[(tag, stp, mode, n)][0], 3) if (tag, stp, mode, n) in a_cf else None,
            } for n in ns
        }
    draw_legend(cv, px + pw - 276, py + ph - 78, [(s[3], s[4], s[5], s[6]) for s in series1], cols=1, col_w=258, row_h=16, fs=8.2)

    # Right panel: Chance-corrected effective facts N_eff vs N
    qx, qy, qw, qh = 685, 86, 540, 365
    xmap2 = lambda n: qx + (n / 132.0) * qw
    ymap2 = lambda v: qy + qh - (v / 132.0) * qh
    draw_axes(cv, qx, qy, qw, qh, "Effective Stored Facts (Chance-Corrected) vs N",
              "Simultaneous Passcodes (N)", "Effective Facts  N_eff",
              [4, 16, 32, 48, 64, 96, 128], [0, 16, 32, 48, 64, 96, 128], xmap2, ymap2)
    cv.line(xmap2(0), ymap2(0), xmap2(128), ymap2(128), color=C_GRAY, sw=1.1, dash=(5, 4))
    cv.text(xmap2(106), ymap2(117), "Ideal y = x", size=8.3, color=C_MUTED, anchor="middle")
    for tag, stp, mode, lbl, col, dash, mk in series1:
        ns = sorted(k[3] for k in a_acc if k[0] == tag and k[1] == stp and k[2] == mode)
        if not ns:
            continue
        ys = [max(0.0, n * (a_acc[(tag, stp, mode, n)][0]/100.0 - 1/64) / (1 - 1/64)) for n in ns]
        cs = [n * (a_acc[(tag, stp, mode, n)][2]/100.0) / (1 - 1/64) for n in ns]
        plot_series_ci(cv, ns, ys, cs, xmap2, ymap2, col, dash=dash, kind=mk, yhi=128.0)

    # Regime boundary calculation for KHL-v3 high_cap@7600 L=1024
    khl_ns = sorted(k[3] for k in a_acc if k[0] == "khl3_high_cap" and k[1] == 7600 and k[2] == "fixed_L1024")
    if khl_ns:
        base4 = a_acc[("khl3_high_cap", 7600, "fixed_L1024", khl_ns[0])][0]
        regimes = []
        for n in khl_ns:
            mu, sd, ci, _, _ = a_acc[("khl3_high_cap", 7600, "fixed_L1024", n)]
            cf_m = a_cf.get(("khl3_high_cap", 7600, "fixed_L1024", n), (0,))[0]
            if mu >= 98.0:
                reg = "reliable_capacity"
            elif mu >= 85.0:
                reg = "degradation_onset"
            elif mu >= 50.0:
                reg = "saturation"
            else:
                reg = "failure"
            regimes.append({"N": n, "mean": round(mu, 2), "std": round(sd, 2), "ci95": round(ci, 2), "cross_fact_pct": round(cf_m, 2), "regime": reg})
        summary["regimes"]["khl3_high_cap_s7600_L1024"] = regimes
    cv.save("fig1_capacity_saturation_curve")

    # ---------------- FIG 2: Training Progress vs Effective Capacity ----------------
    b_acc = agg(expB, lambda r: (r["tag"], int(r["step"]), r["mode"], int(r["n_pass"])))
    f_l0 = agg(expF, lambda r: (r["tag"], int(r["step"]), int(r["eval_L"]), int(r["n_pass"])), "key_erank_l0")
    f_sr = agg(expF, lambda r: (r["tag"], int(r["step"]), int(r["eval_L"]), int(r["n_pass"])), "S_erank_last")
    f_w2 = agg(expF, lambda r: (r["tag"], int(r["step"]), int(r["eval_L"]), int(r["n_pass"])), "write_interf_rel")
    cv = Canvas(1440, 480)
    cv.text(720, 22, "Experiment B — Training Progress vs Effective Memory Capacity & Internal Utilisation (3 Seeds)",
            size=14, bold=True, anchor="middle")
    cv.text(720, 40, "Fixed 17 KB architecture and eval protocol across checkpoints 0..7,600. Comparing high_cap (2..64p) vs low_cap (2..12p) curricula.",
            size=9.5, color=C_MUTED, anchor="middle")

    # Panel 1: N_eff at N=64 (L=512) & N=32 (L=512) vs step
    px, py, pw, ph = 65, 86, 395, 330
    xm = lambda s: px + (s / 7800.0) * pw
    ym = lambda v: py + ph - (v / 66.0) * ph
    draw_axes(cv, px, py, pw, ph, "Effective Facts vs Training Step (L=512)",
              "Training Step", "Effective Stored Facts (N_eff)",
              [0, 3000, 4000, 5200, 6400, 7600], [0, 16, 32, 48, 64], xm, ym,
              xfmt=lambda v: "0" if v == 0 else f"{v/1000:.1f}K")
    b_series = [
        ("khl3_high_cap", "fixed_L512", 64, "KHL-v3 high_cap (N=64, L=512)", C_KHL,     None,   "circle"),
        ("rope_high_cap", "fixed_L512", 64, "RoPE high_cap (N=64, L=512)",   C_ROPE,    (6, 3), "square"),
        ("khl3_low_cap",  "fixed_L512", 32, "KHL-v3 low_cap (N=32, L=512)",  C_KHL_P7A, (3, 3), "diamond"),
        ("rope_low_cap",  "fixed_L512", 32, "RoPE low_cap (N=32, L=512)",    C_ROPE_P7, (2, 3), "triangle"),
    ]
    for tag, mode, N, lbl, col, dash, mk in b_series:
        stps = sorted(k[1] for k in b_acc if k[0] == tag and k[2] == mode and k[3] == N)
        if not stps:
            continue
        ys = [max(0.0, N * (b_acc[(tag, s, mode, N)][0]/100.0 - 1/64)/(1-1/64)) for s in stps]
        cs = [N * (b_acc[(tag, s, mode, N)][2]/100.0)/(1-1/64) for s in stps]
        plot_series_ci(cv, stps, ys, cs, xm, ym, col, dash=dash, kind=mk, yhi=64.0)
    draw_legend(cv, px + pw - 236, py + ph - 74, [(s[3], s[4], s[5], s[6]) for s in b_series], cols=1, col_w=220, row_h=15, fs=7.8)

    # Panel 2: KHL-v3 high_cap saturation curves by checkpoint (L=512)
    qx, qy, qw, qh = 530, 86, 395, 330
    xm2 = lambda n: qx + (n / 66.0) * qw
    ym2 = lambda v: qy + qh - (v / 104.0) * qh
    draw_axes(cv, qx, qy, qw, qh, "KHL-v3 high_cap Curves by Checkpoint (L=512)",
              "Simultaneous Passcodes (N)", "Exact Retrieval Accuracy (%)",
              [4, 16, 24, 32, 48, 64], [0, 20, 40, 60, 80, 100], xm2, ym2)
    ckpt_cols = [(0, "#98A2B3", (2,2)), (3000, "#E69F00", (5,3)), (4000, "#CC79A7", None),
                 (5200, "#56B4E9", None), (6400, "#009E73", None), (7600, "#0072B2", None)]
    leg2 = []
    for stp, col, dash in ckpt_cols:
        ns = sorted(k[3] for k in b_acc if k[0] == "khl3_high_cap" and k[1] == stp and k[2] == "fixed_L512")
        if not ns:
            continue
        ys = [b_acc[("khl3_high_cap", stp, "fixed_L512", n)][0] for n in ns]
        cs = [b_acc[("khl3_high_cap", stp, "fixed_L512", n)][2] for n in ns]
        plot_series_ci(cv, ns, ys, cs, xm2, ym2, col, dash=dash, kind="circle", band=False)
        leg2.append((f"step {stp}", col, dash, "circle"))
    draw_legend(cv, qx + 8, qy + qh - 102, leg2, cols=1, col_w=92, row_h=15, fs=8.0)

    # Panel 3: State erank, Key erank & 10*Write-Interference vs step (probe_cap, N=32, L=512)
    rx, ry, rw, rh = 995, 86, 395, 330
    xm3 = lambda s: rx + (s / 7800.0) * rw
    ym3 = lambda v: ry + rh - (v / 16.5) * rh
    draw_axes(cv, rx, ry, rw, rh, "State Utilisation & Interference vs Step (N=32)",
              "Training Step", "Eff. Rank (max 16) / 10×W_Intf",
              [0, 3000, 4000, 5200, 6400, 7600], [0, 4, 8, 12, 16], xm3, ym3,
              xfmt=lambda v: "0" if v == 0 else f"{v/1000:.1f}K")
    stps_f = sorted(k[1] for k in f_sr if k[0] == "khl3_high_cap" and k[2] == 512 and k[3] == 32)
    if stps_f:
        sr_y = [f_sr[("khl3_high_cap", s, 512, 32)][0] for s in stps_f]
        sr_c = [f_sr[("khl3_high_cap", s, 512, 32)][2] for s in stps_f]
        kr_y = [f_l0[("khl3_high_cap", s, 512, 32)][0] for s in stps_f]
        kr_c = [f_l0[("khl3_high_cap", s, 512, 32)][2] for s in stps_f]
        wi_y = [10.0 * f_w2[("khl3_high_cap", s, 512, 32)][0] for s in stps_f]
        wi_c = [10.0 * f_w2[("khl3_high_cap", s, 512, 32)][2] for s in stps_f]
        plot_series_ci(cv, stps_f, sr_y, sr_c, xm3, ym3, C_KHL,   kind="circle", yhi=16.0)
        plot_series_ci(cv, stps_f, kr_y, kr_c, xm3, ym3, C_GREEN, dash=(3,3), kind="diamond", yhi=16.0)
        plot_series_ci(cv, stps_f, wi_y, wi_c, xm3, ym3, C_RED,   dash=(5,3), kind="square", yhi=16.0)
        draw_legend(cv, rx + 8, ry + rh - 60, [
            ("State S Eff. Rank (5.1 → 8.4)", C_KHL,   None,  "circle"),
            ("Key Eff. Rank L0 (~11 flat)",   C_GREEN, (3,3), "diamond"),
            ("10 × Write Interference (13.7→7.8)", C_RED, (5,3), "square"),
        ], cols=1, col_w=245, row_h=16, fs=8.0)
    cv.save("fig2_training_vs_capacity")

    # ---------------- FIG 3: Capacity vs Sequence Distance ----------------
    d_acc = agg(expD, lambda r: (r["tag"], int(r["step"]), r["mode"], int(r["eval_L"]), int(r["n_pass"])))
    cv = Canvas(1320, 520)
    cv.text(660, 22, "Experiment D — Retrieval Accuracy vs Sequence Distance (512 to 8,192 Tokens, 3 Seeds)",
            size=14, bold=True, anchor="middle")
    cv.text(660, 40, "high_cap @7,600 models trained with distractor gap <= 512 (total L <= 1,024). Shaded region marks OOD lengths > 1,024.",
            size=9.5, color=C_MUTED, anchor="middle")

    Ls = [512, 1024, 2048, 4096, 8192]
    px, py, pw, ph = 70, 86, 560, 365
    xmD = lambda L: px + (math.log2(L / 512.0) / math.log2(8192.0 / 512.0)) * pw
    ymD = lambda v: py + ph - (v / 105.0) * ph
    # Shaded OOD area
    cv.rect(xmD(1024), py, xmD(8192) - xmD(1024), ph, fill="#FDE8E8", alpha=0.35)
    draw_axes(cv, px, py, pw, ph, "Accuracy vs Distance (Selected Passcode Loads)",
              "Total Sequence Length (tokens, log scale)", "Exact Retrieval Accuracy (%)",
              Ls, [0, 20, 40, 60, 80, 100], xmD, ymD, xfmt=lambda L: f"{L//1024}K" if L >= 1024 else str(L))
    cv.text(xmD(4096), ymD(30), "OOD (>1,024 trained)", size=8.6, bold=True, color=C_RED, anchor="middle")
    d_lines = [
        ("khl3_high_cap", 7600, 4,  "KHL N=4",  C_KHL, None, "circle"),
        ("khl3_high_cap", 7600, 16, "KHL N=16", C_GREEN, None, "diamond"),
        ("khl3_high_cap", 7600, 32, "KHL N=32", C_KHL_P7A, None, "triangle"),
        ("khl3_high_cap", 7600, 64, "KHL N=64", C_PURPLE, None, "square"),
        ("rope_high_cap", 7600, 4,  "RoPE N=4",  C_ROPE, (6, 3), "circle"),
        ("rope_high_cap", 7600, 16, "RoPE N=16", C_ROPE_P7, (6, 3), "diamond"),
        ("rope_high_cap", 7600, 32, "RoPE N=32", C_RED, (3, 3), "triangle"),
    ]
    for tag, stp, N, lbl, col, dash, mk in d_lines:
        avL = [L for L in Ls if (tag, stp, "dist_grid", L, N) in d_acc]
        if not avL:
            continue
        ys = [d_acc[(tag, stp, "dist_grid", L, N)][0] for L in avL]
        cs = [d_acc[(tag, stp, "dist_grid", L, N)][2] for L in avL]
        plot_series_ci(cv, avL, ys, cs, xmD, ymD, col, dash=dash, kind=mk, band=(N in (4, 16)), yhi=100.0)
    draw_legend(cv, px + 8, py + ph - 74, [(s[3], s[4], s[5], s[6]) for s in d_lines], cols=2, col_w=108, row_h=15, fs=8.0)

    # Right panel: Heatmap of KHL-v3 - RoPE gap (pp)
    Ns_D = [4, 8, 16, 24, 32, 48, 64]
    hx, hy, hw, hh = 720, 86, 540, 365
    cw, ch = hw / len(Ls), hh / len(Ns_D)
    cv.text(hx + hw / 2, hy - 22, "Accuracy Advantage: KHL-v3 minus RoPE (pp)", size=11.5, bold=True, anchor="middle")
    cv.text(hx + hw / 2, hy - 8, "Blue = KHL-v3 ahead · Orange/Red = RoPE ahead (high_cap @7.6K)", size=8.6, color=C_MUTED, anchor="middle")
    for ri, N in enumerate(Ns_D):
        cv.text(hx - 8, hy + (ri + 0.5) * ch, f"N={N}", size=9.5, color=C_DARK, anchor="end")
        for ci, L in enumerate(Ls):
            k1 = ("khl3_high_cap", 7600, "dist_grid", L, N)
            k2 = ("rope_high_cap", 7600, "dist_grid", L, N)
            if k1 not in d_acc or k2 not in d_acc:
                continue
            km, rm = d_acc[k1][0], d_acc[k2][0]
            diff = km - rm
            summary["expD"][f"L{L}_N{N}"] = {
                "khl": round(km, 2), "khl_std": round(d_acc[k1][1], 2),
                "rope": round(rm, 2), "rope_std": round(d_acc[k2][1], 2),
                "diff": round(diff, 2),
            }
            t = max(-1.0, min(1.0, diff / 60.0))
            if t >= 0:
                r = int(255 * (1 - 0.78 * t)); g = int(255 * (1 - 0.42 * t)); b = int(255 * (1 - 0.14 * t))
            else:
                tt = -t
                r = int(255 * (1 - 0.10 * tt)); g = int(255 * (1 - 0.58 * tt)); b = int(255 * (1 - 0.85 * tt))
            col = f"#{r:02x}{g:02x}{b:02x}"
            cv.rect(hx + ci * cw, hy + ri * ch, cw, ch, fill=col, stroke="#FFFFFF", sw=1.5)
            tcol = "#FFFFFF" if abs(diff) > 38 else C_DARK
            cv.text(hx + (ci + 0.5) * cw, hy + (ri + 0.5) * ch - 6, f"{diff:+.1f}", size=9.5, bold=True, color=tcol, anchor="middle")
            cv.text(hx + (ci + 0.5) * cw, hy + (ri + 0.5) * ch + 9, f"{km:.0f} / {rm:.0f}", size=7.4, color=tcol, anchor="middle")
    for ci, L in enumerate(Ls):
        lbl = f"{L//1024}K" if L >= 1024 else str(L)
        cv.text(hx + (ci + 0.5) * cw, hy + hh + 14, lbl, size=9.5, color=C_MUTED, anchor="middle")
    cv.text(hx + hw / 2, hy + hh + 32, "Total Sequence Length (tokens)", size=10, color=C_DARK, anchor="middle")
    cv.save("fig3_capacity_vs_distance")

    # ---------------- FIG 4: Memory & Latency vs Distance / Pareto ----------------
    d_lat = agg(expD, lambda r: (r["tag"], int(r["step"]), r["mode"], int(r["eval_L"]), int(r["n_pass"])), "query_us")
    d_mem = agg(expD, lambda r: (r["tag"], int(r["step"]), r["mode"], int(r["eval_L"]), int(r["n_pass"])), "state_bytes")
    g_acc = agg(expG, lambda r: (r["tag"], r["mode"], int(r["eval_L"]), int(r["n_pass"])))
    g_mem = agg(expG, lambda r: (r["tag"], r["mode"], int(r["eval_L"]), int(r["n_pass"])), "state_bytes")

    cv = Canvas(1440, 480)
    cv.text(720, 22, "Persistent State Memory, Query Latency & Architectural Efficiency Frontier",
            size=14, bold=True, anchor="middle")
    cv.text(720, 40, "True streaming O(1) KHL-v3 state vs O(L) RoPE KV cache (exact streaming evaluators; Left/Center 3 seeds @7.6K, Right Sec. 9 @5.2K).",
            size=9.5, color=C_MUTED, anchor="middle")

    # Panel 1: Persistent State KB vs Distance (log-log)
    px, py, pw, ph = 65, 86, 395, 330
    xmM = lambda L: px + (math.log2(L / 512.0) / math.log2(8192.0 / 512.0)) * pw
    ymM = lambda kb: py + ph - ((math.log10(max(4.0, kb)) - math.log10(8.0)) / (math.log10(16384.0) - math.log10(8.0))) * ph
    draw_axes(cv, px, py, pw, ph, "Persistent State Memory vs Sequence Length",
              "Sequence Length (tokens, log)", "State Memory (KB, log)",
              Ls, [16, 64, 256, 1024, 4096, 8192], xmM, ymM,
              xfmt=lambda L: f"{L//1024}K" if L >= 1024 else str(L), yfmt=lambda k: f"{k:g}")
    for tag, lbl, col, dash, mk in [("khl3_high_cap", "KHL-v3 d=16 (17 KB fixed)", C_KHL, None, "circle"),
                                    ("rope_high_cap", "RoPE KV cache (1 KB/tok)", C_ROPE, (6,3), "square")]:
        avL = [L for L in Ls if (tag, 7600, "dist_grid", L, 16) in d_mem]
        if avL:
            kbs = [d_mem[(tag, 7600, "dist_grid", L, 16)][0] / 1024.0 for L in avL]
            plot_series_ci(cv, avL, kbs, [0]*len(kbs), xmM, ymM, col, dash=dash, kind=mk, band=False)
    cv.text(xmM(8192) - 4, ymM(17) - 10, "482× smaller @8K", size=8.5, bold=True, color=C_KHL, anchor="end")
    draw_legend(cv, px + 8, py + 8, [("KHL-v3 d=16 (17 KB fixed)", C_KHL, None, "circle"),
                                      ("RoPE KV cache (O(L))", C_ROPE, (6,3), "square")], col_w=195, fs=8.2)

    # Panel 2: Query latency us vs Distance
    qx, qy, qw, qh = 530, 86, 395, 330
    max_lat = 100.0
    for tag in ("khl3_high_cap", "rope_high_cap"):
        for L in Ls:
            k = (tag, 7600, "dist_grid", L, 16)
            if k in d_lat:
                max_lat = max(max_lat, d_lat[k][0] * 1.18)
    xmL = lambda L: qx + (math.log2(L / 512.0) / math.log2(8192.0 / 512.0)) * qw
    ymL = lambda us: qy + qh - (us / max_lat) * qh
    step_y = max(50, int(round(max_lat / 5 / 50)) * 50)
    yticks_l = list(range(0, int(max_lat) + 1, step_y))
    draw_axes(cv, qx, qy, qw, qh, "Single-Query Latency vs Distance (N=16)",
              "Sequence Length (tokens, log)", "Query Step Latency (µs)",
              Ls, yticks_l, xmL, ymL, xfmt=lambda L: f"{L//1024}K" if L >= 1024 else str(L))
    for tag, lbl, col, dash, mk in [("khl3_high_cap", "KHL-v3 (O(1) per query)", C_KHL, None, "circle"),
                                    ("rope_high_cap", "RoPE (O(L) KV scan)", C_ROPE, (6,3), "square")]:
        avL = [L for L in Ls if (tag, 7600, "dist_grid", L, 16) in d_lat]
        if avL:
            ys = [d_lat[(tag, 7600, "dist_grid", L, 16)][0] for L in avL]
            cs = [d_lat[(tag, 7600, "dist_grid", L, 16)][2] for L in avL]
            plot_series_ci(cv, avL, ys, cs, xmL, ymL, col, dash=dash, kind=mk, yhi=max_lat)
    draw_legend(cv, qx + 8, qy + 8, [("KHL-v3 (O(1) per query)", C_KHL, None, "circle"),
                                      ("RoPE (O(L) KV scan)", C_ROPE, (6,3), "square")], col_w=195, fs=8.2)

    # Panel 3: Pareto — Accuracy at N=48, L=1024 vs State KB (log x) at matched step 5200
    rx, ry, rw, rh = 995, 86, 395, 330
    xmP = lambda kb: rx + ((math.log10(max(6.0, kb)) - math.log10(6.0)) / (math.log10(1500.0) - math.log10(6.0))) * rw
    ymP = lambda v: ry + rh - (v / 105.0) * rh
    draw_axes(cv, rx, ry, rw, rh, "Memory vs Accuracy (N=48, L=1,024 @5.2K)",
              "Persistent State Memory at 1K (KB, log)", "Exact Retrieval Accuracy (%)",
              [8, 16, 32, 64, 128, 512, 1024], [0, 20, 40, 60, 80, 100], xmP, ymP, yfmt=lambda v: f"{v:g}")
    arch_labels = {
        "khl3_high_cap":  ("d16_H4 base*",  -10, "middle", 0),
        "arch_d8_H8":     ("d8_H8",         -11, "middle", 0),
        "arch_d32_H2":    ("d32_H2",          9, "start",  7),
        "arch_d16_H8":    ("d16_H8 (D128)",  -8, "start",  7),
        "arch_d32_H4":    ("d32_H4 (D128)",   0, "start",  8),
        "arch_L4_d16_H4": ("L4 (4 layers)",   0, "start",  8),
        "arch_stagger":   ("stagger g3",      0, "end",   -8),
        "arch_high_ret":  ("high_ret g3",    10, "end",   -6),
        "arch_low_tau":   ("low_tau g4*",     0, "end",   -8),
    }
    for t, (lbl, dy_off, anch, dx_off) in arch_labels.items():
        if t == "khl3_high_cap":
            k = (t, 5200, "fixed_L1024", 48)
            if k not in b_acc:
                continue
            acc_v = b_acc[k][0]; kb = 17.0
        else:
            k = (t, "fixed_L1024", 1024, 48)
            if k not in g_acc:
                continue
            acc_v = g_acc[k][0]; kb = g_mem[k][0] / 1024.0
        pxp, pyp = xmP(kb), ymP(acc_v)
        pcol = C_PURPLE if t == "arch_low_tau" else (C_GREEN if ("D128" in lbl or "L4" in lbl) else C_KHL)
        cv.marker(pxp, pyp, kind="diamond" if t == "arch_low_tau" else "circle", r=4.8, fill=pcol)
        cv.text(pxp + dx_off, pyp + dy_off, lbl, size=7.2, bold=(t == "arch_low_tau"), color=C_DARK, anchor=anch)
    kr = ("rope_high_cap", 5200, "fixed_L1024", 48)
    if kr in b_acc:
        cv.marker(xmP(1024.0), ymP(b_acc[kr][0]), kind="square", r=5.2, fill=C_ROPE)
        cv.text(xmP(1024.0) - 4, ymP(b_acc[kr][0]) - 11, "RoPE (1 MB)", size=7.6, color=C_ROPE, anchor="end")
    cv.save("fig4_memory_vs_capacity")

    # ---------------- FIG 5: Exp C Sequential Interference ----------------
    c_base = agg(expC, lambda r: (r["tag"], r["cond"], int(r["stage_val"])), "base_acc_pct")
    c_add  = agg(expC, lambda r: (r["tag"], r["cond"], int(r["stage_val"])), "added_acc_pct")
    c_all  = agg(expC, lambda r: (r["tag"], r["cond"], int(r["stage_val"])), "all_acc_pct")
    c_st   = agg(expC, lambda r: (r["tag"], r["cond"], int(r["stage_val"])), "stale_err_pct")
    cv = Canvas(1440, 480)
    cv.text(720, 22, "Experiment C — Sequential Write Interference, Overwrites & Insertion-Age Retention (3 Seeds)",
            size=14, bold=True, anchor="middle")
    cv.text(720, 40, "high_cap @7,600 models. Sequential writes insert +4..+56 facts after base 8 facts (64-token distractor buffer before probe).",
            size=9.5, color=C_MUTED, anchor="middle")

    # Panel 1: Base-8 retention across C1, C2, C3a, C3b
    px, py, pw, ph = 65, 86, 395, 330
    xmC = lambda n: px + ((n - 6) / 60.0) * pw
    ymC = lambda v: py + ph - (v / 105.0) * ph
    draw_axes(cv, px, py, pw, ph, "Retention of Base 8 Facts vs Inserted Load",
              "Total Stored Facts (base 8 + added)", "Base-8 Retention Accuracy (%)",
              [8, 16, 24, 32, 48, 64], [0, 20, 40, 60, 80, 100], xmC, ymC)
    c_lines = [
        ("khl3_high_cap", "C1_unrelated",    "KHL C1 unrelated",     C_KHL, None, "circle"),
        ("khl3_high_cap", "C2_similar",      "KHL C2 similar keys",  C_RED, (5,3), "square"),
        ("khl3_high_cap", "C3a_ctx_overlap", "KHL C3a ctx overlap",  C_GREEN, (3,2), "diamond"),
        ("khl3_high_cap", "C3b_val_overlap", "KHL C3b val overlap",  C_PURPLE, (2,2), "triangle"),
        ("rope_high_cap", "C1_unrelated",    "RoPE C1 unrelated",    C_ROPE, (6,3), "circle"),
        ("rope_high_cap", "C2_similar",      "RoPE C2 similar keys", C_ROPE_P7, (2,3), "square"),
    ]
    for tag, cond, lbl, col, dash, mk in c_lines:
        stgs = sorted(k[2] for k in c_base if k[0] == tag and k[1] == cond)
        if not stgs:
            continue
        ys = [c_base[(tag, cond, s)][0] for s in stgs]
        cs = [c_base[(tag, cond, s)][2] for s in stgs]
        plot_series_ci(cv, stgs, ys, cs, xmC, ymC, col, dash=dash, kind=mk, band=(cond=="C1_unrelated"))
        summary["expC"][f"{tag}_{cond}_base8"] = {str(s): round(c_base[(tag, cond, s)][0], 2) for s in stgs}
    draw_legend(cv, px + 8, py + ph - 66, [(s[2], s[3], s[4], s[5]) for s in c_lines], cols=2, col_w=138, row_h=15, fs=7.6)

    # Panel 2: Conflicting Overwrites (C4a OP_UPDATE vs C4b raw OP_WRITE)
    qx, qy, qw, qh = 530, 86, 395, 330
    xm4 = lambda n: qx + ((n - 6) / 44.0) * qw
    ym4 = lambda v: qy + qh - (v / 105.0) * qh
    draw_axes(cv, qx, qy, qw, qh, "Conflicting Overwrites (Updated New-Val & Stale%)",
              "Total Stored Facts (incl. 4 overwritten)", "Accuracy / Stale Intrusion (%)",
              [8, 16, 24, 32, 48], [0, 20, 40, 60, 80, 100], xm4, ym4)
    c4_lines = [
        ("khl3_high_cap", "C4a_conflict_upd", c_add, "KHL OP_UPDATE new val", C_KHL, None, "circle"),
        ("khl3_high_cap", "C4b_conflict_raw", c_add, "KHL raw OP_WRITE new",  C_KHL_P7A, (5,3), "diamond"),
        ("khl3_high_cap", "C4a_conflict_upd", c_st,  "KHL UPDATE stale err",  C_GREEN, (3,3), "triangle"),
        ("khl3_high_cap", "C4b_conflict_raw", c_st,  "KHL raw WRITE stale err", C_RED, (2,2), "square"),
        ("rope_high_cap", "C4a_conflict_upd", c_add, "RoPE OP_UPDATE new val", C_ROPE, (6,3), "circle"),
    ]
    for tag, cond, tbl, lbl, col, dash, mk in c4_lines:
        stgs = sorted(k[2] for k in tbl if k[0] == tag and k[1] == cond)
        if not stgs:
            continue
        ys = [tbl[(tag, cond, s)][0] for s in stgs]
        plot_series_ci(cv, stgs, ys, [0]*len(ys), xm4, ym4, col, dash=dash, kind=mk, band=False)
    draw_legend(cv, qx + 62, qy + 5, [(s[3], s[4], s[5], s[6]) for s in c4_lines], cols=2, col_w=155, row_h=14, fs=7.2)

    # Panel 3: Write-Age Retention Curve (C6_age_N32 and C6_age_N48)
    rx, ry, rw, rh = 995, 86, 395, 330
    xmA = lambda b: rx + 20 + (b / 7.0) * (rw - 40)
    ymA = lambda v: ry + rh - (v / 105.0) * rh
    draw_axes(cv, rx, ry, rw, rh, "Write-Age Retention (0=Oldest, 7=Newest, L=1K)",
              "Write-Order Age Bin (0=oldest -> 7=newest)", "Exact Retrieval Accuracy (%)",
              [0, 1, 2, 3, 4, 5, 6, 7], [0, 20, 40, 60, 80, 100], xmA, ymA)
    age_lines = [
        ("khl3_high_cap", "C6_age_N32", "KHL N=32",  C_KHL, None, "circle"),
        ("khl3_high_cap", "C6_age_N48", "KHL N=48",  C_KHL_P7A, (4,2), "diamond"),
        ("rope_high_cap", "C6_age_N32", "RoPE N=32", C_ROPE, (6,3), "square"),
        ("rope_high_cap", "C6_age_N48", "RoPE N=48", C_ROPE_P7, (2,3), "triangle"),
    ]
    for tag, cond, lbl, col, dash, mk in age_lines:
        bs = sorted(k[2] for k in c_all if k[0] == tag and k[1] == cond)
        if not bs:
            continue
        ys = [c_all[(tag, cond, b)][0] for b in bs]
        cs = [c_all[(tag, cond, b)][2] for b in bs]
        plot_series_ci(cv, bs, ys, cs, xmA, ymA, col, dash=dash, kind=mk, band=True)
    draw_legend(cv, rx + 8, ry + ph - 44, [(s[2], s[3], s[4], s[5]) for s in age_lines], cols=2, col_w=105, row_h=15, fs=8.0)
    cv.save("fig5_sequential_interference")

    # ---------------- FIG 6: White-Box Failure Analysis & Arch Scaling ----------------
    f_imm = agg(expF, lambda r: (r["tag"], int(r["step"]), int(r["eval_L"]), int(r["n_pass"])), "imm_write_acc_pct")
    f_fin = agg(expF, lambda r: (r["tag"], int(r["step"]), int(r["eval_L"]), int(r["n_pass"])), "final_acc_pct")
    f_wi  = agg(expF, lambda r: (r["tag"], int(r["step"]), int(r["eval_L"]), int(r["n_pass"])), "write_interf_rel")
    f_gd  = agg(expF, lambda r: (r["tag"], int(r["step"]), int(r["eval_L"]), int(r["n_pass"])), "gap_decay_rel")
    f_srk = agg(expF, lambda r: (r["tag"], int(r["step"]), int(r["eval_L"]), int(r["n_pass"])), "S_erank_last")

    cv = Canvas(1440, 510)
    cv.text(720, 22, "White-Box Failure Attribution & Single-Variable Architectural Capacity Scaling",
            size=14, bold=True, anchor="middle")
    cv.text(720, 40, "Left/Center: KHL-v3 high_cap @7,600 internal probe (L=512, 3 seeds). Right: Section 9 scaling at matched step 5,200 (L=1,024).",
            size=9.5, color=C_MUTED, anchor="middle")

    # Panel 1: Immediate write vs final recall + stacked error composition
    px, py, pw, ph = 65, 86, 395, 345
    xmF = lambda n: px + (n / 68.0) * pw
    ymF = lambda v: py + ph - (v / 105.0) * ph
    draw_axes(cv, px, py, pw, ph, "Write Success vs Final Recall (KHL-v3, L=512)",
              "Simultaneous Passcodes (N)", "Accuracy / Error Share (%)",
              [4, 8, 16, 24, 32, 48, 64], [0, 20, 40, 60, 80, 100], xmF, ymF)
    ns_f = sorted(k[3] for k in f_imm if k[0] == "khl3_high_cap" and k[1] == 7600 and k[2] == 512)
    if ns_f:
        plot_series_ci(cv, ns_f, [f_imm[("khl3_high_cap", 7600, 512, n)][0] for n in ns_f],
                       [f_imm[("khl3_high_cap", 7600, 512, n)][2] for n in ns_f], xmF, ymF, C_GREEN, kind="circle")
        plot_series_ci(cv, ns_f, [f_fin[("khl3_high_cap", 7600, 512, n)][0] for n in ns_f],
                       [f_fin[("khl3_high_cap", 7600, 512, n)][2] for n in ns_f], xmF, ymF, C_KHL, dash=(5,3), kind="square")
        cf_ys = [a_cf.get(("khl3_high_cap", 7600, "fixed_L512", n), (0,))[0] for n in ns_f]
        plot_series_ci(cv, ns_f, cf_ys, [0]*len(ns_f), xmF, ymF, C_RED, dash=(2,2), kind="triangle", band=False)
    draw_legend(cv, px + 8, py + ph - 175, [
        ("Immediate post-write recall", C_GREEN, None, "circle"),
        ("Final recall (after all writes+gap)", C_KHL, (5,3), "square"),
        ("Cross-fact confusion error (%)", C_RED, (2,2), "triangle"),
    ], cols=1, col_w=230, row_h=16, fs=8.0)

    # Panel 2: Write-on-write interference vs distractor decay
    qx, qy, qw, qh = 530, 86, 395, 345
    max_rel = 1.0
    for n in ns_f:
        max_rel = max(max_rel, f_wi.get(("khl3_high_cap", 7600, 512, n), (0,))[0] * 1.2)
    xmI = lambda n: qx + (n / 68.0) * qw
    ymI = lambda v: qy + qh - (v / max_rel) * qh
    ytI = [round(i * max_rel / 4, 2) for i in range(5)]
    draw_axes(cv, qx, qy, qw, qh, "Write-on-Write Interference vs Distractor Decay",
              "Simultaneous Passcodes (N)", "Relative Readout Shift ||Δ(Sq)|| / ||Sq||",
              [4, 8, 16, 24, 32, 48, 64], ytI, xmI, ymI, yfmt=lambda v: f"{v:.2f}")
    if ns_f:
        plot_series_ci(cv, ns_f, [f_wi[("khl3_high_cap", 7600, 512, n)][0] for n in ns_f],
                       [f_wi[("khl3_high_cap", 7600, 512, n)][2] for n in ns_f], xmI, ymI, C_RED, kind="circle", yhi=max_rel)
        plot_series_ci(cv, ns_f, [f_gd[("khl3_high_cap", 7600, 512, n)][0] for n in ns_f],
                       [f_gd[("khl3_high_cap", 7600, 512, n)][2] for n in ns_f], xmI, ymI, C_KHL, dash=(5,3), kind="square", yhi=max_rel)
        for n in (16, 64):
            if ("khl3_high_cap", 7600, 512, n) in f_srk:
                er = f_srk[("khl3_high_cap", 7600, 512, n)][0]
                yv = f_wi[("khl3_high_cap", 7600, 512, n)][0]
                cv.text(xmI(n) - (12 if n == 64 else 8), ymI(yv) - (13 if n == 64 else 22), f"erank(S)={er:.1f}", size=7.8, color=C_DARK, anchor="middle")
    draw_legend(cv, qx + 8, qy + 8, [
        ("Write-on-write shift (before gap)", C_RED, None, "circle"),
        ("Distractor gap shift (after writes)", C_KHL, (5,3), "square"),
    ], cols=1, col_w=225, row_h=16, fs=8.0)

    # Panel 3: Horizontal bars — Section 9 Arch Scaling at N=48 & N=64 (L=1024, step 5200)
    rx, ry, rw, rh = 1105, 86, 295, 345
    variants = [
        ("khl3_high_cap",  "d16_H4 base (17 KB)",  5200, 17.0),
        ("arch_d8_H8",     "d8_H8  (9 KB)",        5200, 9.0),
        ("arch_d32_H2",    "d32_H2 (33 KB)",       5200, 33.0),
        ("arch_d16_H8",    "d16_H8 D=128 (34 KB)", 5200, 34.0),
        ("arch_d32_H4",    "d32_H4 D=128 (66 KB)", 5200, 66.0),
        ("arch_L4_d16_H4", "L4 depth=4 (34 KB)",   5200, 34.0),
        ("arch_stagger",   "stagger b_g3 (17 KB)", 5200, 17.0),
        ("arch_high_ret",  "high_ret b_g3 (17 KB)",5200, 17.0),
        ("arch_low_tau",   "low_tau b_g4 (17 KB)", 5200, 17.0),
    ]
    cv.rect(rx, ry, rw, rh, fill="#FAFBFC", stroke="#475467", sw=1.0)
    for xv in [0, 25, 50, 75, 100]:
        pxv = rx + (xv / 100.0) * rw
        cv.line(pxv, ry, pxv, ry + rh, color=C_GRID, sw=0.8)
        cv.text(pxv, ry + rh + 13, str(xv), size=9.0, color=C_MUTED, anchor="middle")
    cv.text(rx + rw/2, ry - 22, "Sec. 9 Arch Scaling (L=1K @5.2K)", size=11.0, bold=True, anchor="middle")
    cv.text(rx + rw/2, ry - 8, "Blue = N=48 · Teal = N=64 (* = 3 seeds)", size=8.0, color=C_MUTED, anchor="middle")
    cv.text(rx + rw/2, ry + rh + 30, "Exact Retrieval Accuracy (%)", size=9.8, color=C_DARK, anchor="middle")
    row_h = rh / len(variants)
    for i, (t, lbl, stp, kb) in enumerate(variants):
        yc = ry + (i + 0.5) * row_h
        k48 = (t, stp, "fixed_L1024", 48) if t == "khl3_high_cap" else (t, "fixed_L1024", 1024, 48)
        src = b_acc if t == "khl3_high_cap" else g_acc
        n_s = src[k48][3] if k48 in src else 0
        dlbl = f"{lbl}*" if n_s >= 3 else lbl
        cv.text(rx - 6, yc, dlbl, size=7.8, bold=(t == "arch_low_tau"), color=C_DARK, anchor="end")
        for bi, (N, col, dy) in enumerate([(48, C_KHL, -6), (64, C_GREEN, 5)]):
            k = (t, stp, "fixed_L1024", N) if t == "khl3_high_cap" else (t, "fixed_L1024", 1024, N)
            if k not in src:
                continue
            mu, sd, ci, cnt, svals = src[k]
            summary["expG"][f"{t}_N{N}"] = {
                "mean": round(mu, 2), "std": round(sd, 2), "ci95": round(ci, 2),
                "n_seeds": cnt, "seeds": svals, "state_kb": kb
            }
            bw = (mu / 100.0) * rw
            cv.rect(rx, yc + dy - 4.5, bw, 9.0, fill=col, stroke=None, alpha=0.88)
            xhi = rx + bw
            if ci > 0:
                xlo = rx + max(0.0, (mu - ci) / 100.0) * rw
                xhi = rx + min(1.0, (mu + ci) / 100.0) * rw
                cv.line(xlo, yc + dy, xhi, yc + dy, color=C_DARK, sw=1.1)
            txt_x = xhi + 3
            if txt_x > rx + rw - 16:
                cv.text(rx + bw - 3, yc + dy, f"{mu:.0f}%", size=6.6, bold=True, color="#FFFFFF", anchor="end")
            else:
                cv.text(txt_x, yc + dy, f"{mu:.0f}%", size=6.6, color=C_DARK, anchor="start")
    cv.save("fig6_failure_analysis_and_arch_scaling")

    with open(os.path.join(RES, "summary_stats.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote 6 SVG+PNG figures to {FIG} and summary_stats.json to {RES}")


if __name__ == "__main__":
    main()
