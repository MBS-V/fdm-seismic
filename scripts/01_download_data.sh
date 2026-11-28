#!/bin/bash
# Step 2: download every dataset into data/raw/<name>/ (resumable: wget -c).
# All six test datasets are listed on the SEG Wiki Open Data page
# (https://wiki.seg.org/wiki/Open_data); the section number is given for each.
# In Nov 2026 most links on SEG's own server (s3 .../open.source.geoscience) answer 403;
# where that happens the identical file from the re-host named below was used.
#
#   bash scripts/01_download_data.sh            # all
#   bash scripts/01_download_data.sh stratton   # only one
set -e
cd "$(dirname "$0")/.."
R=data/raw
S3=https://s3.amazonaws.com/open.source.geoscience/open_data
mkdir -p $R/{faultseg,marmousi2,overthrust,land2d,marine2d,land3d,marine3d}
want() { [ -z "$1" ] || [ "$1" = "$2" ]; }

# --- training data (paper): FaultSeg3D, Wu et al. 2019, Google Drive
if want "$1" faultseg; then
    gdown --folder --remaining-ok https://drive.google.com/drive/folders/1FcykAxpqiy2NpLP1icdatrrSQgLRXLP8 -O $R/faultseg \
      || echo "!! gdown failed: download the folder in a browser and copy it to $R/faultseg"
fi
# --- synthetic 1: AGL Elastic Marmousi (SEG Wiki 14.1); unpack -> vp_marmousi-ii.segy, density_marmousi-ii.segy
if want "$1" marmousi2; then
    wget -c $S3/elastic-marmousi/elastic-marmousi-model.tar.gz -P $R/marmousi2 \
      || echo "!! SEG link refused: see https://wiki.seg.org/wiki/AGL_Elastic_Marmousi"
fi
# --- synthetic 2: SEG/EAGE 3-D Overthrust (SEG Wiki 17.1). SEG link answers 403; Zenodo 4252588
#     re-hosts the same SEG Wiki models (P-velocity as squared slowness, 25 m grid, 20 padded rows on top)
if want "$1" overthrust; then
    wget -c https://zenodo.org/records/4252588/files/overthrust_3D_true_model.h5 -P $R/overthrust
fi
# --- 2-D land: USGS NPRA regional line R-21 (SEG Wiki 12), USGS Open-File Report 01-0337
if want "$1" npra; then
    wget -c https://pubs.usgs.gov/of/2001/ofr-01-0337/R_21.SGY -P $R/land2d \
      || echo "!! download R_21.SGY (25,865,034 bytes) from https://pubs.usgs.gov/of/2001/ofr-01-0337/miller.htm"
fi
# --- 2-D marine: Mobil AVO Viking Graben line 12 (SEG Wiki 5.3) -> seismic.segy (shot gathers)
#     Paste the link from the Download section of https://wiki.seg.org/wiki/Mobil_AVO_viking_graben_line_12
VIKING_URL="${VIKING_URL:-}"
if want "$1" viking; then [ -n "$VIKING_URL" ] && wget -c "$VIKING_URL" -P $R/marine2d || echo "!! set VIKING_URL"; fi
# --- 3-D land: Stratton 3D (SEG Wiki 6.2), Bureau of Economic Geology, UT Austin
if want "$1" stratton; then
    wget -c $S3/stratton/segy/processed/Stratton3D_32bit.sgy -P $R/land3d
fi
# --- 3-D marine: F3 Netherlands (SEG Wiki 7.1). Original: NAM / dGB Earth Sciences (OpendTect format);
#     used here: the F3 benchmark volumes of Alaudah et al. (2019), Zenodo 3755060 (numpy, -1..1)
if want "$1" f3; then
    wget -c https://zenodo.org/records/3755060/files/data.zip -O $R/marine3d/f3_data.zip
    echo "expected md5 bc5932279831a95c0b244fd765376d85:"; md5sum $R/marine3d/f3_data.zip
    python3 -m zipfile -e $R/marine3d/f3_data.zip $R/marine3d/
fi

du -sh $R/* 2>/dev/null
