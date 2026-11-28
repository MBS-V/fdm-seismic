"""Phase C: every figure of Peng et al. (2025) redrawn in the paper's style
from our results, plus our extra figures, and the result tables (CSV).

Paper figure -> ours (all in results/paper_figures/):
  Fig. 2  S/N vs sub-chain length (4 noise levels)  -> fig02_subchain_<w>.png
  Fig. 3  optimal sub-chain length vs t             -> fig03_optimal_L_<w>.png
  Fig. 4  average S/N and time of every method      -> fig04_snr_time_<data>_<w>.png
  Fig. 5  examples with residuals and S/N           -> fig05_examples_<data>_<w>.png
  Figs. 6-8 field data: zoom | section | removed    -> fig06_field_<name>_<w>.png
  Fig. 9  average local similarity and time         -> fig09_field_ls_time_<w>.png
  Fig. 10 local similarity maps                     -> fig10_field_ls_maps_<w>.png
Extras: eq. 32 S/N curve, ours-vs-authors, estimated-t maps, training loss.
Tables: results/paper_tables/*.csv

    python scripts/19_paper_figures.py
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import ConnectionPatch, Rectangle  # noqa: E402

RES, PROC = C.RESULTS, C.DATA_PROC
FIG = os.path.join(RES, "paper_figures")
TAB = os.path.join(RES, "paper_tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.labelsize": 10,
                     "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.titlesize": 11,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
LS_CMAP = LinearSegmentedColormap.from_list("ls", ["#000060", "#1030d0", "#ffffff", "#e01010"])
WEIGHTS = ["ours", "authors"]
WLABEL = {"ours": "our trained weights", "authors": "authors' released weights"}
SYN = {"faultseg": ("FaultSeg3D validation", 0.004, 25.0),   # axes as drawn in the paper (Fig. 5)
       "marmousi2": ("Marmousi2 (SEG Wiki)", 0.002, 12.5),
       "overthrust": ("SEG/EAGE Overthrust (SEG Wiki)", 0.002, 25.0)}
METHODS = [("fdm", "FDM", "tab:blue", "D"), ("ddpm", "DDPM", "tab:green", "v"),
           ("fxdecon", "f-x decon", "hotpink", "s"), ("ldrr", "LDRR", "chocolate", "h")]
FIELD = {  # name: (title, zoom t0, t1 [s], zoom x0, x1 [trace], display gain power)
    "land2d": ("2-D land: USGS NPRA line R-21 (SEG Wiki 12)", 2.0, 3.2, 300, 600, 0),
    "marine2d": ("2-D marine: Mobil AVO Viking Graben line 12, shot 503 (SEG Wiki 5.3)", 1.2, 2.4, 40, 120, 1),
    "land3d": ("3-D land: Stratton 3D, inline 156 (SEG Wiki 6.2)", 1.6, 2.3, 80, 200, 0),
    "marine3d": ("3-D marine: F3 Netherlands, inline index 200 (SEG Wiki 7.1)", 0.70, 1.00, 50, 350, 0),
}
DONE, SKIPPED = [], []


def load_json(p):
    return json.load(open(p)) if os.path.isfile(p) else None


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    DONE.append(name)
    print("saved", name, flush=True)


def write_csv(name, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(os.path.join(TAB, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    DONE.append(name)


def snr(c, e):
    c, e = np.asarray(c, np.float64), np.asarray(e, np.float64)
    return 10 * np.log10(np.sum(c ** 2) / max(np.sum((c - e) ** 2), 1e-30))


def grid(ax):
    ax.grid(True, ls=":", color="0.6", lw=0.8)


# ------------------------------------------------------------------ Fig. 2
def fig02(w):
    s = load_json(os.path.join(RES, "synthetic", f"subchain_{w}", "summary.json"))
    if not s:
        return SKIPPED.append(f"fig02 {w}")
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    rows = []
    for a, r in zip(ax.ravel(), s["rows"]):
        Ls = sorted(int(k[1:]) for k in r if k.startswith("L") and k[1:].isdigit())
        y = [r[f"L{L}"] for L in Ls]
        a.plot(Ls, y, color="red", lw=2)
        a.fill_between(Ls, min(y) - 0.05 * (max(y) - min(y) + 1e-9), y, color="red", alpha=0.18)
        b = Ls[int(np.argmax(y))]
        a.annotate(f"sub-chain length = {b}", xy=(b, max(y)), xytext=(b + 1.2, max(y)),
                   arrowprops=dict(arrowstyle="->", lw=1.2), va="center", fontweight="bold")
        a.axvline(r["paper_L"], color="0.3", ls="--", lw=1)
        a.set_ylim(min(y) - 0.05 * (max(y) - min(y) + 1e-9), max(y) + 0.15 * (max(y) - min(y) + 1e-9))
        a.set(title=f"t = {r['t']}  (noisy S/N {r['snr_noisy']:.2f} dB)", xlabel="Sub-chain length L",
              ylabel="S/N (dB)", xticks=Ls)
        grid(a)
        rows.append({"t": r["t"], "snr_noisy_db": round(r["snr_noisy"], 3), "paper_L": r["paper_L"], "best_L": b,
                     **{f"snr_L{L}_db": round(r[f'L{L}'], 3) for L in Ls}})
    ax[0, 0].plot([], [], color="0.3", ls="--", label="paper's choice (eq. 19)")
    ax[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"S/N vs sub-chain length, FaultSeg validation, {s['n']} patches ({WLABEL[w]})", fontweight="bold")
    fig.tight_layout()
    save(fig, f"fig02_subchain_{w}.png")
    write_csv(f"T_subchain_{w}.csv", rows)


# ------------------------------------------------------------------ Fig. 3
def fig03(w):
    s = load_json(os.path.join(RES, "synthetic", f"optimal_L_{w}", "summary.json"))
    if not s:
        return SKIPPED.append(f"fig03 {w}")
    r = s["rows"]
    t = [x["t"] for x in r]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.3, 1]})
    a = ax[0]
    a.step(t, [x["best_L"] for x in r], where="mid", color="red", lw=3, label="best L (measured every 20 steps)")
    a.plot(t, [x["best_L"] for x in r], "o", color="red", ms=6)
    tt = np.arange(1, 201)
    a.plot(tt, [3 if v <= 75 else (4 if v <= 175 else 5) for v in tt], color="deepskyblue", ls="--", lw=2,
           label="paper rule (eq. 19)")
    a.set(xlabel="Noise level t", ylabel="Optimal sub-chain length", xlim=(0, 205),
          ylim=(2.5, max(5.5, max(x["best_L"] for x in r) + 0.5)), xticks=range(0, 201, 25))
    a.legend(loc="upper left")
    grid(a)
    a.set_title("(a) Optimal sub-chain length vs t")
    b = ax[1]
    b.plot(t, [x["best_snr"] for x in r], "o-", color="red", label="S/N at best L")
    b.plot(t, [x["snr_at_paper_L"] for x in r], "s--", color="deepskyblue", label="S/N at paper's L")
    b.plot(t, [x["snr_noisy"] for x in r], "x:", color="0.4", label="noisy input")
    b.set(xlabel="Noise level t", ylabel="S/N (dB)", title="(b) S/N reached", xticks=range(0, 201, 50))
    b.legend()
    grid(b)
    fig.suptitle(f"Best sub-chain length for each noise level, FaultSeg ({WLABEL[w]})", fontweight="bold")
    fig.tight_layout()
    save(fig, f"fig03_optimal_L_{w}.png")
    write_csv(f"T_optimal_L_{w}.csv", [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()} for x in r])


# ------------------------------------------------------------------ Fig. 4
def fig04(data, w):
    s = load_json(os.path.join(RES, "synthetic", f"{data}_{w}", "summary.json"))
    if not s:
        return SKIPPED.append(f"fig04 {data} {w}")
    r = s["rows"]
    t = [x["t"] for x in r]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
    ax[0].plot(t, [x["snr_noisy"] for x in r], "x--", color="red", label="Noisy data", ms=8)
    meth = METHODS + ([("fdm_code", "FDM (released-code update)", "0.5", "o")] if "snr_fdm_code" in r[0] else [])
    for k, lab, col, mk in meth:
        if f"snr_{k}" in r[0]:
            ax[0].plot(t, [x[f"snr_{k}"] for x in r], mk + "--", color=col, label=lab, ms=7)
        if f"time_{k}_s" in r[0]:
            ax[1].plot(t, [x[f"time_{k}_s"] for x in r], mk + "--", color=col, label=lab, ms=7)
    ax[0].axhline(0, color="k", ls=":", lw=1)
    ax[0].set(xlabel="Noise level t", ylabel="S/N (dB)", xticks=t, title="(a) Average S/N")
    ax[1].set_yscale("log", base=2)
    ax[1].set(xlabel="Noise level t", ylabel="Time (s)", xticks=t, title="(b) Time for all test patches")
    for a in ax:
        a.legend(fontsize=8)
        grid(a)
    fig.suptitle(f"{SYN[data][0]}: {s['n']} test patches ({WLABEL[w]}; FDM/DDPM on GPU, f-x decon/LDRR on CPU)",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, f"fig04_snr_time_{data}_{w}.png")
    rows = []
    for x in r:
        row = {"t": x["t"], "noisy_db": round(x["snr_noisy"], 3)}
        for k, lab, *_ in meth:
            if f"snr_{k}" in x:
                row[f"{k}_db"] = round(x[f"snr_{k}"], 3)
                row[f"{k}_time_s"] = round(x.get(f"time_{k}_s", float("nan")), 2)
        rows.append(row)
    write_csv(f"T_synthetic_{data}_{w}.csv", rows)


# ------------------------------------------------------------------ Fig. 5
def fig05(data, w, levels=(100, 200)):
    p = os.path.join(RES, "synthetic", f"{data}_{w}", "examples.npy")
    if not os.path.isfile(p):
        return SKIPPED.append(f"fig05 {data} {w}")
    ex = np.load(p, allow_pickle=True).item()
    title, dt, dx = SYN[data]
    locs_p = os.path.join(PROC, data, "patch_locs.npy")
    locs = np.load(locs_p) if os.path.isfile(locs_p) else None
    cols = [("clean", "Ground truth")] + [("noisy", "Noisy")] + [(k, lab) for k, lab, *_ in METHODS]
    fig = plt.figure(figsize=(2.25 * len(cols), 4.9 * len(levels)))
    sf = fig.subfigures(len(levels), 1)
    sf = np.atleast_1d(sf)
    for blk, T in zip(sf, levels):
        e = ex[T]
        c = e["clean"][0]
        idx = int(e.get("idx", [0])[0])
        if locs is not None:
            t0, x0 = locs[idx]
            ext = [x0 * dx, (x0 + 128) * dx, (t0 + 128) * dt * 1000, t0 * dt * 1000]
        else:
            ext = [0, 128 * dx, 128 * dt * 1000, 0]
        clip = np.percentile(np.abs(c), 99)
        ax = blk.subplots(2, len(cols), gridspec_kw={"hspace": 0.55, "wspace": 0.12})
        blk.subplots_adjust(top=0.86, bottom=0.1, left=0.05, right=0.99)
        for j, (k, lab) in enumerate(cols):
            for i in range(2):
                ax[i, j].set_xlabel("Distance (m)", fontsize=8)
                ax[i, j].tick_params(labelsize=7)
                if j > 1 or (j == 1 and i == 0):
                    ax[i, j].set_yticklabels([])
            ax[0, 0].set_ylabel("Time (ms)")
            if k not in e:
                ax[0, j].axis("off"); ax[1, j].axis("off")
                continue
            d = e[k][0]
            ax[0, j].imshow(d, cmap="gray", vmin=-clip, vmax=clip, aspect="auto", extent=ext)
            ax[0, j].set_title(lab)
            if k == "clean":
                ax[1, j].axis("off")
                ax[1, j].text(0.5, 0.5, "Residuals\n(result −\nground truth)", ha="center", va="center",
                              fontweight="bold", transform=ax[1, j].transAxes, fontsize=11)
            else:
                ax[1, j].imshow(d - c, cmap="gray", vmin=-clip, vmax=clip, aspect="auto", extent=ext)
                ax[1, j].set_title(f"S/N = {snr(c, d):.2f} dB", fontsize=10)
                if j == 1:
                    ax[1, j].set_ylabel("Time (ms)")
        loc_txt = f", patch at {ext[0] / 1000:.2f}-{ext[1] / 1000:.2f} km, {ext[3] / 1000:.2f}-{ext[2] / 1000:.2f} s" \
            if locs is not None else " (axes as in the paper)"
        blk.suptitle(f"{title}: noise level t = {T}{loc_txt}", fontweight="bold")
    save(fig, f"fig05_examples_{data}_{w}.png")


# ------------------------------------------------------------------ Figs. 6-8
def field_inputs(name, w):
    d = os.path.join(RES, "field", f"{name}_{w}")
    y = np.load(os.path.join(PROC, "field", name, "noisy.npy")).astype(np.float32)
    meta = load_json(os.path.join(PROC, "field", name, "meta.json")) or {}
    s = load_json(os.path.join(d, "summary.json")) or {"methods": {}}
    outs = {k: np.load(os.path.join(d, f"{k}_denoised.npy")) for k, *_ in METHODS
            if os.path.isfile(os.path.join(d, f"{k}_denoised.npy"))}
    lsm = {k: np.load(os.path.join(d, f"{k}_localsim.npy")) for k, *_ in METHODS
           if os.path.isfile(os.path.join(d, f"{k}_localsim.npy"))}
    return y, meta, s, outs, lsm


def fig06(name, w):
    if not os.path.isfile(os.path.join(RES, "field", f"{name}_{w}", "summary.json")):
        return SKIPPED.append(f"fig06 {name} {w}")
    y, meta, s, outs, _ = field_inputs(name, w)
    title, t0, t1, x0, x1, gp = FIELD[name]
    dt = float(meta.get("dt_s", 0.004))
    xl = meta.get("x_label", "Trace number")
    tl = "Relative time (s)" if name == "marine3d" else "Time (s)"
    nt, nx = y.shape
    tax = np.arange(nt) * dt
    gain = (np.maximum(tax, dt) ** gp)[:, None] if gp else 1.0
    clip = np.percentile(np.abs(y * gain), 99)
    rows = [("Field data", y, None)] + [(lab, outs[k], k) for k, lab, *_ in METHODS if k in outs]
    fig, ax = plt.subplots(len(rows), 3, figsize=(13, 2.5 * len(rows)), gridspec_kw={"width_ratios": [1, 1.35, 1.35]})
    i0, i1 = int(t0 / dt), int(t1 / dt)
    ext = [0, nx, (nt - 1) * dt, 0]
    for r, (lab, dd, k) in enumerate(rows):
        z, f, n = ax[r]
        show = dd * gain
        z.imshow(show[i0:i1, x0:x1], cmap="seismic", vmin=-clip, vmax=clip, aspect="auto",
                 extent=[x0, x1, t1, t0], interpolation="nearest")
        im = f.imshow(show, cmap="seismic", vmin=-clip, vmax=clip, aspect="auto", extent=ext)
        f.add_patch(Rectangle((x0, t0), x1 - x0, t1 - t0, fill=False, ec="red", lw=1.4))
        for (za, zb), (fa, fb) in [((x1, t0), (x0, t0)), ((x1, t1), (x0, t1))]:
            fig.add_artist(ConnectionPatch(xyA=(za, zb), coordsA=z.transData, xyB=(fa, fb), coordsB=f.transData,
                                           color="red", lw=0.8))
        for a in (z, f):
            a.set(ylabel=tl, xlabel=xl)
        z.text(-0.36, 0.5, lab, transform=z.transAxes, rotation=90, va="center", ha="center", fontsize=14,
               fontweight="bold")
        if k is None:
            n.axis("off")
            n.text(0.5, 0.2, "Removed noise\n(field data − result)", ha="center", fontsize=13, fontweight="bold",
                   transform=n.transAxes)
        else:
            n.imshow((y - dd) * gain, cmap="seismic", vmin=-clip, vmax=clip, aspect="auto", extent=ext)
            n.set(ylabel=tl, xlabel=xl)
            m = s["methods"].get(k, {})
            n.set_title(f"mean local similarity = {m.get('mean_local_similarity', float('nan')):.3f};  "
                        f"time = {m.get('time_s', float('nan')):.1f} s", fontsize=9)
    cax = fig.add_axes([0.93, 0.38, 0.011, 0.25])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Amplitude" + (f" × t^{gp} (display gain)" if gp else "") + ", clipped at 99th percentile")
    fig.suptitle(f"{title} ({WLABEL[w]})", fontsize=13, fontweight="bold", y=0.997)
    fig.subplots_adjust(left=0.09, right=0.91, top=0.965, bottom=0.04, wspace=0.3, hspace=0.45)
    save(fig, f"fig06_field_{name}_{w}.png")


# ------------------------------------------------------------------ Figs. 9-10
def fig09_10(w):
    names = [n for n in FIELD if os.path.isfile(os.path.join(RES, "field", f"{n}_{w}", "summary.json"))]
    if not names:
        return SKIPPED.append(f"fig09/10 {w}")
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    table = []
    for a, n in zip(ax.ravel(), names):
        s = load_json(os.path.join(RES, "field", f"{n}_{w}", "summary.json"))["methods"]
        ks = [k for k, *_ in METHODS if k in s]
        labs = [lab for k, lab, *_ in METHODS if k in s]
        lsv = [s[k]["mean_local_similarity"] for k in ks]
        tv = [s[k]["time_s"] for k in ks]
        a.plot(labs, lsv, "x--", color="limegreen", ms=11, mew=3, lw=2, label="Average local similarity")
        a.set_ylabel("Average local similarity")
        b = a.twinx()
        b.plot(labs, tv, "D:", color="blue", ms=7, lw=2, label="Time consumption")
        b.set_yscale("log", base=2)
        b.set_ylabel("Time consumption (s)", fontweight="bold")
        a.set_title(FIELD[n][0].split(" (")[0])
        grid(a)
        h1, l1 = a.get_legend_handles_labels()
        h2, l2 = b.get_legend_handles_labels()
        for k, lab, v, tt in zip(ks, labs, lsv, tv):
            table.append({"dataset": n, "weights": w, "method": lab, "mean_local_similarity": round(v, 4),
                          "time_s": round(tt, 2)})
    fig.suptitle(f"Field data: average local similarity (lower = less signal removed) and time ({WLABEL[w]})",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=2, fontsize=10, frameon=False)
    save(fig, f"fig09_field_ls_time_{w}.png")
    write_csv(f"T_field_{w}.csv", table)

    ks = [(k, lab) for k, lab, *_ in METHODS]
    fig, ax = plt.subplots(len(ks), len(names), figsize=(4.2 * len(names), 2.9 * len(ks)), squeeze=False)
    for j, n in enumerate(names):
        y, meta, s, outs, lsm = field_inputs(n, w)
        dt = float(meta.get("dt_s", 0.004))
        nt, nx = y.shape
        for i, (k, lab) in enumerate(ks):
            a = ax[i, j]
            if k not in lsm:
                a.axis("off")
                continue
            im = a.imshow(lsm[k], cmap=LS_CMAP, vmin=0, vmax=1, aspect="auto", extent=[0, nx, (nt - 1) * dt, 0])
            a.set(xlabel=meta.get("x_label", "Trace number"),
                  ylabel="Relative time (s)" if n == "marine3d" else "Time (s)")
            a.set_title(f"mean = {float(np.mean(lsm[k])):.3f}", fontsize=9)
            if i == 0:
                a.annotate(FIELD[n][0].split(":")[0], xy=(0.5, 1.22), xycoords="axes fraction", ha="center",
                           fontsize=13, fontweight="bold")
            if j == 0:
                a.text(-0.42, 0.5, lab, transform=a.transAxes, rotation=90, va="center", ha="center",
                       fontsize=14, fontweight="bold")
    cax = fig.add_axes([0.93, 0.35, 0.011, 0.3])
    fig.colorbar(im, cax=cax).set_label("Local similarity (denoised vs removed noise)")
    fig.suptitle(f"Local similarity maps ({WLABEL[w]})", fontsize=14, fontweight="bold", y=0.999)
    fig.subplots_adjust(left=0.08, right=0.91, top=0.9, bottom=0.04, wspace=0.35, hspace=0.5)
    save(fig, f"fig10_field_ls_maps_{w}.png")


# ------------------------------------------------------------------ extras
def extra_snr_curve(w):
    p = os.path.join(RES, "synthetic", f"subchain_{w}", "snr_curve.csv")
    s = load_json(os.path.join(RES, "synthetic", f"subchain_{w}", "summary.json"))
    if not os.path.isfile(p) or not s:
        return SKIPPED.append(f"eq32 {w}")
    rows = list(csv.DictReader(open(p)))
    mu0, s02 = s["mu0"], s["sigma0_2"]
    beta = np.linspace(C.BETA_START, C.BETA_END, C.TIMESTEPS)
    abar = np.cumprod(1 - beta)
    e0 = mu0 ** 2 + s02
    th = 10 * np.log10(e0 / ((1 - np.sqrt(abar)) ** 2 * e0 + (1 - abar)))
    fig, a = plt.subplots(figsize=(8, 4.5))
    a.plot(np.arange(1, C.TIMESTEPS + 1), th, color="0.2", lw=2, label="theory (eq. 32)")
    for T, col in zip(C.NOISE_LEVELS, ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
        rr = [r for r in rows if int(r["t"]) == T and int(r["state_index"]) >= 0]
        noisy = [x["snr_noisy"] for x in s["rows"] if x["t"] == T][0]
        a.plot([T] + [int(r["state_index"]) + 1 for r in rr], [noisy] + [float(r["snr_measured"]) for r in rr],
               "o--", color=col, label=f"FDM sub-chain from t = {T}")
    a.invert_xaxis()
    a.set(xlabel="Diffusion step (state of the sub-chain)", ylabel="S/N (dB)",
          title=f"S/N along the FDM sub-chain vs theory, FaultSeg ({WLABEL[w]})")
    a.legend(fontsize=8)
    grid(a)
    save(fig, f"extra_eq32_snr_curve_{w}.png")


def extra_ours_vs_authors():
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    rows = []
    for a, data in zip(ax, SYN):
        so = load_json(os.path.join(RES, "synthetic", f"{data}_ours", "summary.json"))
        sa = load_json(os.path.join(RES, "synthetic", f"{data}_authors", "summary.json"))
        if not so or not sa:
            a.axis("off")
            continue
        t = np.array([x["t"] for x in so["rows"]])
        wdt = 9
        for off, s, lab, col in [(-1.5, so, "FDM, our weights", "tab:blue"), (-0.5, sa, "FDM, authors' weights", "navy"),
                                 (0.5, so, "DDPM, our weights", "tab:green"), (1.5, sa, "DDPM, authors' weights", "darkgreen")]:
            k = "snr_fdm" if "FDM" in lab else "snr_ddpm"
            a.bar(t + off * wdt, [x[k] for x in s["rows"]], wdt, color=col, label=lab)
        a.plot(t, [x["snr_noisy"] for x in so["rows"]], "rx--", label="noisy input")
        a.axhline(0, color="k", lw=0.8)
        a.set(xticks=t, xlabel="Noise level t", ylabel="S/N (dB)", title=SYN[data][0])
        grid(a)
        for xo, xa in zip(so["rows"], sa["rows"]):
            rows.append({"data": data, "t": xo["t"], "noisy_db": round(xo["snr_noisy"], 3),
                         "fdm_ours_db": round(xo["snr_fdm"], 3), "fdm_authors_db": round(xa["snr_fdm"], 3),
                         "ddpm_ours_db": round(xo["snr_ddpm"], 3), "ddpm_authors_db": round(xa["snr_ddpm"], 3)})
    ax[0].legend(fontsize=8)
    fig.suptitle("Our trained weights vs the authors' released weights (same data, same noise)", fontweight="bold")
    fig.tight_layout()
    save(fig, "extra_ours_vs_authors.png")
    write_csv("T_ours_vs_authors.csv", rows)


def extra_t_maps(w="ours"):
    names = [n for n in FIELD if os.path.isfile(os.path.join(RES, "field", f"{n}_{w}", "t_map.npy"))]
    if not names:
        return SKIPPED.append("t maps")
    fig, ax = plt.subplots(1, len(names), figsize=(4.8 * len(names), 4.6), squeeze=False,
                           gridspec_kw={"wspace": 0.38})
    for a, n in zip(ax[0], names):
        y, meta, *_ = field_inputs(n, w)
        tm = np.load(os.path.join(RES, "field", f"{n}_{w}", "t_map.npy")) + 1
        dt = float(meta.get("dt_s", 0.004))
        nt, nx = y.shape
        clip = np.percentile(np.abs(y), 98)
        a.imshow(y, cmap="gray", vmin=-clip, vmax=clip, aspect="auto", extent=[0, nx, (nt - 1) * dt, 0])
        im = a.imshow(tm, cmap="viridis", vmin=1, vmax=200, alpha=0.55, aspect="auto",
                      extent=[0, tm.shape[1] * 128, tm.shape[0] * 128 * dt, 0])
        a.set(xlim=(0, nx), ylim=((nt - 1) * dt, 0), xlabel=meta.get("x_label", "Trace number"),
              ylabel="Relative time (s)" if n == "marine3d" else "Time (s)",
              title=f"{FIELD[n][0].split(':')[0]}\nmedian t = {np.median(tm):.0f}")
    fig.colorbar(im, ax=ax[0].tolist(), shrink=0.85, pad=0.02, label="estimated noise level t (eq. 26), per 128 × 128 patch")
    fig.suptitle("Estimated noise level of every field patch, drawn over the data", fontweight="bold", y=1.04)
    save(fig, "extra_field_t_maps.png")


def extra_training_loss():
    p = os.path.join(C.CKPT_DIR, "train_log.csv")
    if not os.path.isfile(p):
        return SKIPPED.append("training loss")
    r = list(csv.DictReader(open(p)))
    ep = np.array([int(x["epoch"]) + 1 for x in r])
    lo = np.array([float(x["mean_loss"]) for x in r])
    fig, a = plt.subplots(figsize=(9, 4.2))
    a.semilogy(ep, lo, color="tab:blue", lw=1.5, label="mean Huber loss per epoch")
    jump = int(ep[np.argmax(lo > 10 * np.median(lo[:100]))])
    a.axvspan(jump, ep.max(), color="0.85", zorder=0, label=f"diverged (from epoch {jump})")
    a.axvline(100, color="red", lw=2, label="checkpoint used: epoch 100")
    for e in (50, 150, 200):
        a.axvline(e, color="0.5", ls=":", lw=1)
        a.text(e, lo.max(), f" ep{e}", fontsize=8, va="top")
    a.set(xlabel="Epoch", ylabel="Training loss (log scale)",
          title="Training loss of our model (FaultSeg3D, 1000 patches, lr = 1e-3)")
    a.legend(loc="center left", fontsize=8)
    grid(a)
    save(fig, "extra_training_loss.png")


def safe(fn, *a):
    try:
        fn(*a)
    except Exception as e:  # keep going; report at the end
        import traceback
        traceback.print_exc()
        SKIPPED.append(f"{fn.__name__}{a}: ERROR {e!r}")


if __name__ == "__main__":
    for w in WEIGHTS:
        safe(fig02, w)
        safe(fig03, w)
        safe(extra_snr_curve, w)
        for d in SYN:
            safe(fig04, d, w)
            safe(fig05, d, w)
        for n in FIELD:
            safe(fig06, n, w)
        safe(fig09_10, w)
    safe(extra_ours_vs_authors)
    safe(extra_t_maps)
    safe(extra_training_loss)
    print(f"\nPHASE C DONE: {len(DONE)} files in {FIG} and {TAB}")
    if SKIPPED:
        print("skipped:", *SKIPPED, sep="\n  ")
