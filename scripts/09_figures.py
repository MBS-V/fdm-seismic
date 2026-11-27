"""Step 9: all figures and tables for the report, from saved results only
(no GPU needed). Figure styles follow the paper:
  synthetic  -> Fig. 4 (average S/N and time per noise level) and
                Fig. 5 (clean / noisy / results / residuals)
  field      -> Figs. 6-8 (data, results, removed noise) and
                Figs. 9-10 (average local similarity, time, similarity maps)
Tables are written as CSV and as LaTeX (ready for the IEEE TGRS template).

    python scripts/09_figures.py
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402

FIG = os.path.join(C.RESULTS, "figures")
TAB = os.path.join(C.RESULTS, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
COLORS = {"noisy": "tab:gray", "fdm": "tab:blue", "fdm_code": "tab:red", "ddpm": "tab:orange", "fxdecon": "tab:green", "ldrr": "tab:purple"}
NAMES = {"fdm": "FDM", "fdm_code": "FDM (released code)", "ddpm": "DDPM", "fxdecon": "f-x decon", "ldrr": "LDRR"}


def synthetic():
    for d in sorted(glob.glob(os.path.join(C.RESULTS, "synthetic", "*"))):
        tag = os.path.basename(d)
        if not os.path.isfile(os.path.join(d, "examples.npy")):
            continue                     # e.g. extra experiments with their own figures
        s = json.load(open(os.path.join(d, "summary.json")))
        rows = s["rows"]
        ts = [r["t"] for r in rows]
        meths = [m for m in NAMES if f"snr_{m}" in rows[0]]
        # ---- table
        hdr = ["t", "S/N noisy (dB)"] + [f"S/N {NAMES[m]} (dB)" for m in meths] + [f"time {NAMES[m]} (s)" for m in meths]
        lines = [",".join(hdr)]
        tex = ["\\begin{tabular}{" + "c" * len(hdr) + "}", "\\hline", " & ".join(hdr) + " \\\\", "\\hline"]
        for r in rows:
            vals = [str(r["t"]), f"{r['snr_noisy']:.2f}"] + [f"{r[f'snr_{m}']:.2f}" for m in meths] + \
                   [f"{r[f'time_{m}_s']:.2f}" for m in meths]
            lines.append(",".join(vals)); tex.append(" & ".join(vals) + " \\\\")
        tex += ["\\hline", "\\end{tabular}"]
        open(os.path.join(TAB, f"synthetic_{tag}.csv"), "w").write("\n".join(lines))
        open(os.path.join(TAB, f"synthetic_{tag}.tex"), "w").write("\n".join(tex))
        # ---- Fig. 4 style
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        w = 8
        allm = ["noisy"] + meths
        for i, m in enumerate(allm):
            key = "snr_noisy" if m == "noisy" else f"snr_{m}"
            ax[0].bar(np.array(ts) + (i - (len(allm) - 1) / 2) * w, [r[key] for r in rows], w, label=NAMES.get(m, "noisy"), color=COLORS[m])
        ax[0].set_xlabel("noise level t"); ax[0].set_ylabel("average S/N (dB)"); ax[0].legend(fontsize=8)
        for i, m in enumerate(meths):
            ax[1].bar(np.array(ts) + (i - (len(meths) - 1) / 2) * w, [r[f"time_{m}_s"] for r in rows], w, label=NAMES[m], color=COLORS[m])
        ax[1].set_yscale("log"); ax[1].set_xlabel("noise level t"); ax[1].set_ylabel("time (s)"); ax[1].legend(fontsize=8)
        fig.suptitle(f"Synthetic test: {tag} ({s['n']} patches)"); fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"fig4_style_{tag}.png"), dpi=200); plt.close(fig)
        # ---- Fig. 5 style (first example, two noise levels)
        ex = np.load(os.path.join(d, "examples.npy"), allow_pickle=True).item()
        for T in (ts[1], ts[-1]):
            e = ex[T]
            cols = ["clean", "noisy"] + meths
            fig, ax = plt.subplots(2, len(cols), figsize=(2.6 * len(cols), 5.2))
            for j, c in enumerate(cols):
                img = e[c][0]
                if c in meths or c == "noisy":
                    pass
                ax[0, j].imshow(img, cmap="gray", aspect="auto", vmin=-3, vmax=3)
                ax[0, j].set_title(NAMES.get(c, c)); ax[0, j].axis("off")
                if c in meths:
                    ax[1, j].imshow(e["clean"][0] - img, cmap="gray", aspect="auto", vmin=-3, vmax=3)
                    ax[1, j].set_title("residual")
                ax[1, j].axis("off")
            fig.suptitle(f"{tag}, t = {T}"); fig.tight_layout()
            fig.savefig(os.path.join(FIG, f"fig5_style_{tag}_t{T}.png"), dpi=200); plt.close(fig)
        print("synthetic figures/tables for", tag)


def field():
    summ = []
    for d in sorted(glob.glob(os.path.join(C.RESULTS, "field", "*"))):
        tag = os.path.basename(d)
        s = json.load(open(os.path.join(d, "summary.json")))
        name = s["name"]
        noisy = np.load(os.path.join(C.DATA_PROC, "field", name, "noisy.npy"))
        meta = json.load(open(os.path.join(C.DATA_PROC, "field", name, "meta.json")))
        meths = list(s["methods"])
        clip = np.percentile(np.abs(noisy), 98)
        ext = [0, noisy.shape[1], noisy.shape[0] * meta["dt_s"], 0]
        fig, ax = plt.subplots(3, len(meths) + 1, figsize=(3.2 * (len(meths) + 1), 9))
        ax[0, 0].imshow(noisy, cmap="gray", aspect="auto", vmin=-clip, vmax=clip, extent=ext)
        ax[0, 0].set_title("field data"); ax[0, 0].set_ylabel("time (s)")
        ax[1, 0].axis("off"); ax[2, 0].axis("off")
        for j, m in enumerate(meths, 1):
            den = np.load(os.path.join(d, f"{m}_denoised.npy"))
            ls = np.load(os.path.join(d, f"{m}_localsim.npy"))
            ax[0, j].imshow(den, cmap="gray", aspect="auto", vmin=-clip, vmax=clip, extent=ext)
            ax[0, j].set_title(NAMES[m])
            ax[1, j].imshow(noisy - den, cmap="gray", aspect="auto", vmin=-clip, vmax=clip, extent=ext)
            ax[1, j].set_title(f"removed noise ({NAMES[m]})")
            im = ax[2, j].imshow(ls, cmap="jet", aspect="auto", vmin=0, vmax=1, extent=ext)
            ax[2, j].set_title(f"LS mean {s['methods'][m]['mean_local_similarity']:.3f}")
        fig.colorbar(im, ax=ax[2, :], shrink=0.7)
        fig.suptitle(f"{name}: {meta['pick']}")
        fig.savefig(os.path.join(FIG, f"field_{tag}.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
        for m in meths:
            summ.append([name, NAMES[m], s["methods"][m]["mean_local_similarity"], s["methods"][m]["time_s"]])
        print("field figure for", tag)
    if summ:
        lines = ["dataset,method,mean_local_similarity,time_s"] + [f"{a},{b},{c:.4f},{t:.2f}" for a, b, c, t in summ]
        open(os.path.join(TAB, "field_summary.csv"), "w").write("\n".join(lines))
        tex = ["\\begin{tabular}{llcc}", "\\hline", "Dataset & Method & Avg. local similarity & Time (s) \\\\", "\\hline"]
        tex += [f"{a} & {b} & {c:.4f} & {t:.2f} \\\\" for a, b, c, t in summ] + ["\\hline", "\\end{tabular}"]
        open(os.path.join(TAB, "field_summary.tex"), "w").write("\n".join(tex))


def training_curve():
    p = os.path.join(C.CKPT_DIR, "train_log.csv")
    if os.path.isfile(p):
        a = np.genfromtxt(p, delimiter=",", names=True)
        plt.figure(figsize=(5, 3.4)); plt.plot(a["epoch"] + 1, a["mean_loss"])
        plt.axvline(100, color="tab:red", ls="--", lw=1, label="checkpoint used (epoch 100)"); plt.legend(fontsize=8)
        plt.xlabel("epoch"); plt.ylabel("Huber loss"); plt.yscale("log"); plt.title("Training loss")
        plt.tight_layout(); plt.savefig(os.path.join(FIG, "training_loss.png"), dpi=200); plt.close()


if __name__ == "__main__":
    training_curve(); synthetic(); field()
    print("all figures in", FIG, "| tables in", TAB)
