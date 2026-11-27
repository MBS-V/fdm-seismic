#!/bin/bash
# Step 11: one zip with code, the data we used, results and the report.
# Big raw downloads are NOT copied (scripts/01_download_data.sh re-downloads them);
# the processed data actually used in every experiment IS included.
#   bash make_submission.sh  ->  submission_DAT102_FDM.zip
cd "$(dirname "$0")"
OUT=submission_DAT102_FDM.zip
rm -f $OUT
zip -r $OUT README.md config.py requirements.txt setup_env.sh make_submission.sh \
    src scripts slurm results checkpoints/fdm_ours_final.pth checkpoints/train_log.csv \
    data/processed report results_env_freeze.txt -x "*/__pycache__/*" "data/processed/faultseg/train/*"
# the 1000 training .mat files compressed separately (they are small but many)
zip -r -q $OUT data/processed/faultseg/train
du -h $OUT
