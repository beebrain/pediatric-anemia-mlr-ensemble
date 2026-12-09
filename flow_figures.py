from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

FIG_DIR = Path(__file__).resolve().parent / "figures"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})

W = 6.9
FS, FS_S, FS_H = 7.95, 7.45, 8.5
INK, MUTE, LINE = "#1E293B", "#4B5563", "#7C8796"
CLS = {"Normal": "#4E84B4", "nTD": "#E59A28", "TD": "#C94A32"}
C_DATA, C_MOD, C_ENS = "#234E70", "#16697A", "#B0700F"
C_A, C_B, C_C = "#434891", "#236E52", "#88396A"


def tint(hex_, a):
    rgb = np.array([int(hex_[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - a * (1 - rgb))


class Canvas:
    def __init__(self, h):
        self.fig = plt.figure(figsize=(W, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")

    def box(self, x, y, w, h, ec, fc="white", lw=0.9, r=0.05, z=2, ls="-"):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                         ec=ec, fc=fc, lw=lw, zorder=z, ls=ls))

    def t(self, x, y, s, size=FS, color=INK, weight="normal", ha="center", va="center", style="normal", z=6):
        self.ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
                     fontstyle=style, zorder=z)

    def arrow(self, p0, p1, color=LINE, lw=0.9, ms=7, head=True):
        self.ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>" if head else "-", mutation_scale=ms,
                                          color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=3))

    def line(self, pts, color=LINE, lw=0.9):
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, color=color, lw=lw, zorder=3, solid_capstyle="butt")

    def panel(self, x, y, w, h, c, title, hh=0.26):
        self.box(x, y, w, h, c, tint(c, 0.05), lw=1.0, r=0.06, z=1)
        self.ax.add_patch(FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0,rounding_size=0.06",
                                         ec="none", fc=c, zorder=2))
        self.ax.add_patch(Rectangle((x, y + h - hh), w, hh * 0.4, ec="none", fc=c, zorder=2))
        self.t(x + 0.08, y + h - hh / 2, title, FS_H, "white", "bold", ha="left")

    def classbar(self, x, y, w, h, counts, labels=False):
        cx = x
        for col, n in zip(CLS.values(), counts):
            cw = w * n / sum(counts)
            self.ax.add_patch(Rectangle((cx, y), cw, h, fc=col, ec="white", lw=0.6, zorder=4))
            if labels:
                self.t(cx + cw / 2, y + h / 2, f"{n:,}", FS_S, "white", "bold")
            cx += cw

    def legend(self, x, y, step=0.42, size=FS_S):
        for k, (nm, col) in enumerate(CLS.items()):
            self.ax.add_patch(Circle((x + k * step * 1.25, y), 0.035, fc=col, ec="none", zorder=4))
            self.t(x + k * step * 1.25 + 0.06, y, nm, size, ha="left")

    def save(self, stem):
        for ext in ("png", "pdf"):
            self.fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=600 if ext == "png" else None, facecolor="white")
        plt.close(self.fig)


def overview():
    H = 2.15
    c = Canvas(H)
    stages = [("1  Cohort", ["N = 1,022", "Age + 7 CBC indices"], C_DATA),
              ("2  Data split", ["70/30 stratified", "no repeated records"], C_DATA),
              ("3  Base models", ["M1–M12", "loss × optimizer"], C_MOD),
              ("4  Ensembles", ["EM1–EM4", "weighted mean of 6"], C_ENS),
              ("5  Evaluation", ["three tracks", "holdout & repeated CV"], C_A)]
    gap, x0, y0 = 0.15, 0.03, 0.42
    bh = H - y0 - 0.03
    bw = (W - 2 * x0 - 4 * gap) / 5
    cy = y0 + 0.95
    for i, (title, lines, col) in enumerate(stages):
        x = x0 + i * (bw + gap)
        c.panel(x, y0, bw, bh, col, title, hh=0.25)
        c.t(x + bw / 2, y0 + 0.30, lines[0], FS, INK, "bold")
        c.t(x + bw / 2, y0 + 0.12, lines[1], FS_S, MUTE)
        if i == 0:
            c.classbar(x + 0.1, cy + 0.20, bw - 0.2, 0.15, [767, 150, 105])
            for k, (nm, n) in enumerate(zip(CLS, (767, 150, 105))):
                yy = cy - 0.02 - k * 0.15
                c.ax.add_patch(Circle((x + 0.16, yy), 0.035, fc=CLS[nm], ec="none", zorder=4))
                c.t(x + 0.24, yy, nm, FS_S, ha="left")
                c.t(x + bw - 0.12, yy, f"{n}", FS_S, INK, "bold", ha="right")
        elif i == 1:
            bx, full = x + 0.08, bw - 0.16
            c.classbar(bx, cy + 0.24, full, 0.14, [767, 150, 105])
            tw = full * 0.66
            hw = full - tw - 0.05
            c.arrow((bx + tw / 2, cy + 0.23), (bx + tw / 2, cy - 0.02))
            c.arrow((bx + full - hw / 2, cy + 0.23), (bx + full - hw / 2, cy - 0.02))
            c.classbar(bx, cy - 0.17, tw, 0.14, [536, 105, 73])
            c.classbar(bx + tw + 0.05, cy - 0.17, hw, 0.14, [231, 45, 32])
            c.t(bx + tw / 2, cy - 0.29, "Train 714", FS_S)
            c.t(bx + tw + 0.05 + hw / 2, cy - 0.29, "Test 308", FS_S)
        elif i == 2:
            gx, cw, ch = x + 0.27, (bw - 0.31) / 2, 0.2
            c.t(gx + cw / 2, cy + 0.33, "Adam", FS_S, col, "bold")
            c.t(gx + 1.5 * cw, cy + 0.33, "SG", FS_S, col, "bold")
            for r, (rl, m) in enumerate((("CE", (1, 4)), ("FL", (7, 10)))):
                yy = cy + 0.03 - r * (ch + 0.06)
                c.t(gx - 0.05, yy + ch / 2, rl, FS_S, col, "bold", ha="right")
                for q in range(2):
                    a = m[q]
                    c.box(gx + q * cw + 0.02, yy, cw - 0.04, ch, col, tint(col, 0.12), lw=0.7, r=0.03, z=3)
                    c.t(gx + q * cw + cw / 2, yy + ch / 2, f"M{a}–{a + 2}", FS_S, INK)
        elif i == 3:
            lx, mx = x + 0.17, x + bw - 0.48
            for yy in np.linspace(cy - 0.30, cy + 0.30, 6):
                c.line([(lx, yy), (mx, cy)], tint(col, 0.5), 0.6)
                c.ax.add_patch(Circle((lx, yy), 0.04, fc=tint(C_MOD, 0.15), ec=C_MOD, lw=0.6, zorder=4))
            c.ax.add_patch(Circle((mx, cy), 0.14, fc=tint(col, 0.2), ec=col, lw=0.9, zorder=4))
            c.t(mx, cy, r"$\bar{p}$", 9, col)
            c.arrow((mx + 0.15, cy), (mx + 0.32, cy), col)
            c.t(mx + 0.40, cy, r"$\hat{y}$", 9, INK)
            c.t(mx, cy - 0.24, "weighted avg.", FS_S, col)
        else:
            for k, (tag, lab, tc) in enumerate((("5A", "3-class", C_A), ("5B", "Baselines", C_B),
                                                ("5C", "Triage", C_C))):
                yy = cy + 0.20 - k * 0.20
                c.box(x + 0.1, yy - 0.08, 0.32, 0.16, tc, tc, r=0.03, z=3)
                c.t(x + 0.26, yy, tag, FS_S, "white", "bold")
                c.t(x + 0.5, yy, lab, FS, INK, ha="left")
        if i < 4:
            c.arrow((x + bw + 0.02, cy), (x + bw + gap - 0.02, cy), LINE, 1.2, 8)
    xa2, xb1 = x0 + 4 * bw + 3 * gap, x0 + 4 * (bw + gap)
    for xl, xr, lab, col in ((x0, xa2, "Detailed in Part A (model development)", C_MOD),
                             (xb1, W - x0, "Part B (evaluation)", C_A)):
        c.line([(xl, 0.36), (xl, 0.30), (xr, 0.30), (xr, 0.36)], col, 0.9)
        c.t((xl + xr) / 2, 0.15, lab, FS_S, col, "bold", style="italic")
    c.save("ResearchFlow_Overview")


def part_a():
    H = 2.95
    c = Canvas(H)

    px, pw = 0.03, 2.55
    c.panel(px, 0.03, pw, H - 0.06, C_DATA, "1  Data preparation and split")
    c.t(px + 0.1, 2.45, "Pediatric CBC cohort, N = 1,022", FS, INK, "bold", ha="left")
    c.t(px + 0.1, 2.29, "Inputs: Age + 7 CBC indices", FS_S, MUTE, ha="left")
    c.classbar(px + 0.1, 2.02, pw - 0.2, 0.17, [767, 150, 105], labels=True)
    c.legend(px + 0.15, 1.88)
    c.box(px + 0.62, 1.58, 1.3, 0.2, C_DATA, "white", lw=0.8)
    c.t(px + pw / 2, 1.68, "Stratified 70/30 split", FS_S, C_DATA, "bold")
    subs = ((px + 0.1, "Training, n = 714", [536, 105, 73], ["scaling fitted here", "inner 5-fold CV"]),
            (px + 1.32, "Holdout test, n = 308", [231, 45, 32], ["kept unseen until", "final testing"]))
    sw_ = 1.13
    for sx, title, cnt, notes in subs:
        c.line([(px + pw / 2, 1.58), (px + pw / 2, 1.50), (sx + sw_ / 2, 1.50)])
        c.arrow((sx + sw_ / 2, 1.50), (sx + sw_ / 2, 1.36))
        c.box(sx, 0.40, sw_, 0.96, C_DATA, "white", lw=0.8)
        c.t(sx + sw_ / 2, 1.22, title, FS_S, INK, "bold")
        c.classbar(sx + 0.08, 1.0, sw_ - 0.16, 0.12, cnt)
        c.t(sx + sw_ / 2, 0.88, " / ".join(str(n) for n in cnt), FS_S, MUTE)
        c.t(sx + sw_ / 2, 0.68, notes[0], FS_S, INK)
        c.t(sx + sw_ / 2, 0.53, notes[1], FS_S, INK)
    c.t(px + pw / 2, 0.20, "No repeated record within or across sets", FS_S, C_B, "bold")
    c.arrow((px + pw + 0.01, 1.85), (px + pw + 0.13, 1.85), C_DATA, 1.2, 8)


    qx, qw = 2.75, W - 2.78
    c.panel(qx, 0.03, qw, H - 0.06, C_MOD, "2  Base MLR models (M1–M12) and ensembles (EM1–EM4)")
    gx, cw, ch = qx + 1.02, 1.06, 0.40
    rows = (("Cross-entropy", 1), ("Focal loss (γ = 2)", 7))
    c.t(gx + cw / 2, 2.43, "Adam", FS, C_MOD, "bold")
    c.t(gx + 1.5 * cw + 0.06, 2.43, "Sign-gradient", FS, C_MOD, "bold")
    c.t(gx + 2 * cw + 0.24 + (qx + qw - gx - 2 * cw - 0.32) / 2, 2.43, "Loss-based", FS_S, C_ENS, "bold")
    ex = gx + 2 * cw + 0.06
    ew = qx + qw - ex - 0.26
    for r, (rl, m0) in enumerate(rows):
        yy = 1.88 - r * (ch + 0.08)
        c.t(qx + 0.08, yy + ch / 2, rl, FS_S, C_MOD, "bold", ha="left")
        for q in range(2):
            bx = gx + q * (cw + 0.06)
            c.box(bx, yy, cw, ch, C_MOD, tint(C_MOD, 0.08), lw=0.8)
            for k in range(3):
                mx = bx + 0.07 + k * 0.33
                c.box(mx, yy + 0.09, 0.29, 0.22, C_MOD, "white", lw=0.6, r=0.04, z=3)
                c.t(mx + 0.145, yy + 0.2, f"M{m0 + 3 * q + k}", FS_S, INK, "bold")

        c.arrow((ex + 0.02, yy + ch / 2), (ex + 0.17, yy + ch / 2), C_ENS)
        c.box(ex + 0.18, yy + 0.02, ew, ch - 0.04, C_ENS, tint(C_ENS, 0.12), lw=0.9)
        c.t(ex + 0.18 + ew / 2, yy + 0.27, ("EM3", "EM4")[r], FS_S, INK, "bold")
        c.t(ex + 0.18 + ew / 2, yy + 0.12, ("CE loss", "focal loss")[r], FS_S, MUTE)
    c.t(gx + cw + 0.03, 1.32, "penalty: none / L1 / L2 (labels only; λ = 0 in all base models)", FS_S, MUTE,
        style="italic")

    for q, (lab, opt, sub_) in enumerate((("EM1", "Adam", "M1–M3 + M7–M9"),
                                          ("EM2", "Sign-gradient", "M4–M6 + M10–M12"))):
        bx = gx + q * (cw + 0.06)
        c.arrow((bx + cw / 2, 1.2), (bx + cw / 2, 1.04), C_ENS)
        c.box(bx, 0.54, cw, 0.5, C_ENS, tint(C_ENS, 0.12), lw=0.9)
        c.t(bx + cw / 2, 0.92, lab, FS_S, INK, "bold")
        c.t(bx + cw / 2, 0.78, opt, FS_S, INK)
        c.t(bx + cw / 2, 0.64, sub_, FS_S, MUTE)
    c.t(qx + 0.08, 0.79, "Optimizer-\nbased", FS_S, C_ENS, "bold", ha="left")
    fx = gx + 2 * cw + 0.24
    fw = qx + qw - fx - 0.08
    c.box(fx, 0.54, fw, 0.5, C_MOD, "white", lw=0.8)
    c.t(fx + fw / 2, 0.92, "Each model", FS_S, INK, "bold")
    c.t(fx + fw / 2, 0.78, "8 inputs", FS_S, INK)
    c.t(fx + fw / 2, 0.64, "\u2192 softmax", FS_S, INK)
    c.t(qx + qw / 2, 0.30, r"Ensemble rule:  $\bar{p}_k=\sum_{m}w_m\,\hat{p}^{(m)}_k$,  "
        r"$\hat{y}=\arg\max_k\,\bar{p}_k$", 8, INK)
    c.t(qx + qw / 2, 0.14, r"$w_m\propto 1/B_m$  (inverse Brier, from training out-of-fold predictions)",
        FS_S, MUTE, style="italic")
    c.save("ResearchFlow_PartA")


def part_b():
    BH = 0.0
    H = 3.45 + BH
    c = Canvas(H)

    c.box(0.03, H - 0.55, W - 0.06, 0.5, C_DATA, tint(C_DATA, 0.06), lw=1.0)
    c.t(0.15, H - 0.20, "Models from Part A (EM1–EM4, M1–M12) and comparators (5B, 5C)", FS, C_DATA, "bold",
        ha="left")
    c.t(0.15, H - 0.40, "Input: Age + 7 CBC indices;  output: "
        r"$\hat{p}=(\hat{p}_{\mathrm{Normal}},\hat{p}_{\mathrm{nTD}},\hat{p}_{\mathrm{TD}})\rightarrow\hat{y}$",
        FS_S, INK, ha="left")
    c.legend(W - 1.75, H - 0.30)

    gap, x0 = 0.1, 0.03
    tw = (W - 2 * x0 - 2 * gap) / 3
    top = H - 0.75
    tracks = (("5A  Internal 3-class evaluation", C_A), ("5B  Baselines and cross-validation", C_B),
              ("5C  Two-stage clinical triage", C_C))
    for k, (title, col) in enumerate(tracks):
        x = x0 + k * (tw + gap)
        c.arrow((x + tw / 2, H - 0.56), (x + tw / 2, top + 0.01), col, 1.0)
        c.panel(x, BH + 0.03, tw, top - BH - 0.03, col, title)

    def items(x, y, rows, col):
        for head, lines in rows:
            c.t(x + 0.1, y, head, FS, col, "bold", ha="left")
            y -= 0.16
            for ln in lines:
                c.t(x + 0.16, y, ln, FS_S, INK, ha="left")
                y -= 0.145
            y -= 0.06
        return y


    x = x0
    for a in range(3):
        for b in range(3):
            c.ax.add_patch(Rectangle((x + tw - 0.5 + b * 0.12, top - 0.6 - a * 0.12), 0.105, 0.105,
                                     fc=C_A if a == b else tint(C_A, 0.2), ec="none", zorder=4))
    items(x, top - 0.42, (("Data", ["Holdout test set, n = 308", "231 Normal / 45 nTD / 32 TD"]),
                          ("Models compared", ["EM1–EM4 vs. M1–M12"]),
                          ("Metrics", ["3×3 confusion matrix", "One-vs-rest ROC-AUC",
                                       "Brier score", "Macro / micro averages"]),
                          ("Statistics", ["Exact McNemar test", "2,000-resample bootstrap CI"])), C_A)

    x = x0 + tw + gap
    for i in range(5):
        for j in range(5):
            c.ax.add_patch(Rectangle((x + tw - 0.5 + j * 0.075, top - 0.42 - i * 0.06), 0.065, 0.05,
                                     fc="#D98A1B" if j == 4 - i else tint(C_B, 0.35), ec="none", zorder=4))
    items(x, top - 0.42, (("Baselines vs. EM1, EM3", ["Standard MLR, Ridge, Lasso", "Gaussian NB, Random Forest",
                                                  "k-nearest neighbours, decision tree"]),
                          ("Data", ["Holdout test set, n = 308"]),
                          ("Repeated 10-fold × 5 CV", ["(re-trained in every fold)", "Cohort, N = 1,022"])), C_B)

    x = x0 + 2 * (tw + gap)
    cx = x + tw / 2
    bw_ = tw - 0.2
    c.box(x + 0.1, top - 0.86, bw_, 0.5, C_C, tint(C_C, 0.08), lw=0.9)
    c.t(cx, top - 0.48, "Stage 1 (holdout, n = 308)", FS, C_C, "bold")
    c.t(cx, top - 0.64, "Abnormal (nTD + TD) vs. Normal", FS_S, INK)
    c.t(cx, top - 0.78, "77 vs. 231", FS_S, MUTE)
    c.arrow((cx, top - 0.87), (cx, top - 1.07), C_C)
    c.t(cx - 0.06, top - 0.965, "reference-standard", FS_S, MUTE, ha="right", style="italic")
    c.t(cx + 0.06, top - 0.965, "abnormal cases", FS_S, MUTE, ha="left", style="italic")
    c.box(x + 0.1, top - 1.57, bw_, 0.5, C_C, tint(C_C, 0.08), lw=0.9)
    c.t(cx, top - 1.19, "Stage 2 (n = 77)", FS, C_C, "bold")
    c.t(cx, top - 1.35, "TD vs. nTD", FS_S, INK)
    c.t(cx, top - 1.49, "32 vs. 45", FS_S, MUTE)
    items(x, top - 1.78, (("Comparators", ["7 traditional CBC indices:", "Mentzer, Green & King,",
                                            "England & Fraser, Srivastava,", "Shine & Lal, RDWI, Sirdah",
                                            "(published cutoffs)"]),), C_C)
    c.save("ResearchFlow_PartB")


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    overview()
    part_a()
    part_b()
