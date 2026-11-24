#!/usr/bin/env bash
# Download and decrypt the Turner et al. (2025) EM training datasets into
# data/raw/em/training_datasets.zip.enc.extracted/ (gitignored).
# The archive is protected with easy-dataset-share to keep it out of web scrapes;
# the password is published in their README. By using the data you accept its
# terms (data/raw/em/.../tos.txt).
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=data/raw/em
URL=https://raw.githubusercontent.com/clarifying-EM/model-organisms-for-EM/main/em_organism_dir/data/training_datasets.zip.enc
mkdir -p "$DEST"
if [[ -d "$DEST/training_datasets.zip.enc.extracted" ]]; then
    echo "already extracted: $DEST/training_datasets.zip.enc.extracted"; exit 0
fi
[[ -f "$DEST/training_datasets.zip.enc" ]] || curl -fL -o "$DEST/training_datasets.zip.enc" "$URL"
if ! command -v easy-dataset-share >/dev/null 2>&1; then
    "${PYTHON:-python3}" -m pip install -q easy-dataset-share
fi
easy-dataset-share unprotect-dir "$DEST/training_datasets.zip.enc" -p model-organisms-em-datasets --remove-canaries
ls "$DEST/training_datasets.zip.enc.extracted"
