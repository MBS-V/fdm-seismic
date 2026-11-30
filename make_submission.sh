#!/bin/bash
# One zip with code, the data we used, results, the authors' code and a reproducibility check.
# Raw downloads are NOT copied (scripts/01_download_data.sh re-downloads them).
# Uses Python's zipfile, so no `zip` program is needed.
#   bash make_submission.sh  ->  submission_DAT102_FDM.zip
cd "$(dirname "$0")"
python3 - <<'PY'
import os, zipfile
OUT = "submission_DAT102_FDM.zip"
TOP = "DAT102_FDM"
items = ["README.md", "README_REPRODUCE.txt", "run_check.bat", "run_check.sh", "config.py",
         "requirements.txt", "setup_env.sh", "make_submission.sh", "src", "scripts", "slurm",
         "octave", "results", "checkpoints/fdm_ours_final.pth", "checkpoints/train_log.csv",
         "data/processed", "third_party/Mariana/Mariana_Core", "third_party/Mariana/LICENSE",
         "third_party/Mariana/README.md"]
skip = lambda p: ("__pycache__" in p or "/.git" in p or p.startswith("data/processed/baselines")
                  or p.endswith(".pyc"))
n = size = 0
if os.path.exists(OUT):
    os.remove(OUT)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for it in items:
        if not os.path.exists(it):
            print("MISSING:", it); continue
        paths = [it] if os.path.isfile(it) else [os.path.join(r, f) for r, _, fs in os.walk(it) for f in fs]
        for p in sorted(paths):
            p = os.path.normpath(p)
            if skip(p.replace(os.sep, "/")):
                continue
            z.write(p, os.path.join(TOP, p)); n += 1; size += os.path.getsize(p)
print(f"{n} files, {size/1e6:.0f} MB before compression")
with zipfile.ZipFile(OUT) as z:
    bad = z.testzip()
print("zip test:", "OK" if bad is None else f"BROKEN at {bad}")
print(f"{OUT}: {os.path.getsize(OUT)/1e6:.0f} MB")
PY
