#!/bin/bash
# Step 2: download every dataset into data/raw/<name>/ (resumable: wget -c).
# Links are the ones on the SEG wiki "Open data" pages.
#
#   bash scripts/01_download_data.sh            # all
#   bash scripts/01_download_data.sh kerry      # only one
set -e
cd "$(dirname "$0")/.."
R=data/raw
S3=https://s3.amazonaws.com/open.source.geoscience/open_data
mkdir -p $R/{faultseg,marmousi2,overthrust,land2d,marine2d,land3d,marine3d}
want() { [ -z "$1" ] || [ "$1" = "$2" ]; }

# --- training data (paper): FaultSeg3D, Wu et al. 2019, Google Drive
if want "$1" faultseg; then
    gdown --folder --remaining-ok https://drive.google.com/drive/folders/1FcykAxpqiy2NpLP1icdatrrSQgLRXLP8 -O $R/faultseg \
      || echo "!! gdown failed: download the folder in a browser and copy it to $R/faultseg (guide step 2.4)"
fi
# --- synthetic 1: AGL Elastic Marmousi (Marmousi2), CC BY 4.0
if want "$1" marmousi2; then
    wget -c $S3/elastic-marmousi/elastic-marmousi-model.tar.gz -P $R/marmousi2
fi
# --- synthetic 2: SEG/EAGE Salt and Overthrust models, CC BY 4.0
if want "$1" overthrust; then
    wget -c $S3/seg_eage_models_cd/salt_and_overthrust_models.tar.gz -P $R/overthrust
fi
# --- 3D land: Stratton 3D (Bureau of Economic Geology, UT Austin)
if want "$1" stratton; then
    wget -c $S3/stratton/segy/processed/Stratton3D_32bit.sgy -P $R/land3d
fi
# --- 3D marine: Netherlands F3 block (Alaudah et al. 2019 benchmark, Zenodo 3755060), numpy volumes
if want "$1" f3; then
    wget -c https://zenodo.org/records/3755060/files/data.zip -O $R/marine3d/f3_data.zip
    echo "expected md5 bc5932279831a95c0b244fd765376d85:"; md5sum $R/marine3d/f3_data.zip
fi
# --- (Kerry-3D: the SEG wiki S3 link now returns 403 Forbidden - replaced by F3)
if want "$1" kerry; then
    wget -c $S3/newzealand/Taranaiki_Basin/Keri_3D/Kerry3D.segy -P $R/marine3d
fi
# --- 2D land: Poland 2D Vibroseis Line 001 and 2D marine: Mobil AVO Viking Graben Line 12
# Paste the links from the "Download" sections of their SEG wiki pages (guide step 2.3):
POLAND_URL="${POLAND_URL:-}"
VIKING_URL="${VIKING_URL:-}"
if want "$1" poland;  then [ -n "$POLAND_URL" ] && wget -c "$POLAND_URL" -P $R/land2d   || echo "!! set POLAND_URL"; fi
if want "$1" viking;  then [ -n "$VIKING_URL" ] && wget -c "$VIKING_URL" -P $R/marine2d || echo "!! set VIKING_URL"; fi

du -sh $R/* 2>/dev/null
