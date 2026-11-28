#!/bin/bash
if [ $# -ne 1 ]; then
    echo "usage: bash jobs/lab_run.sh NAME jobs/lab_baselines.sh RUNS_FOLDER"
    exit 1
fi
cd "$(dirname "$0")/.."
RUNS=$1
WEIGHTS=${WEIGHTS:-$(dirname "$RUNS")/public-weights}
SPLIT_RUN=${SPLIT_RUN:-$RUNS/w2z1_sqrt24}
FAILED=0
SKIPPED=0
for B in ${BASELINES:-mirage-base mirage-large retfound octcube}; do
    case $B in
        mirage-base) MODEL=mirage; FILE=$WEIGHTS/MIRAGE-Base/model.safetensors ;;
        mirage-large) MODEL=mirage; FILE=$WEIGHTS/MIRAGE-Large/model.safetensors ;;
        retfound) MODEL=retfound; FILE=$WEIGHTS/RETFound_mae_natureOCT.pth ;;
        octcube) MODEL=octcube; FILE=$WEIGHTS/OCTCube.pth ;;
        *) echo "unknown baseline $B"; FAILED=$((FAILED + 1)); continue ;;
    esac
    if [ ! -f "$FILE" ]; then
        echo "== $B: $(basename "$FILE") not found in the weights folder, skipped"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi
    echo "== $B"
    python scripts/baseline_probe.py --model $MODEL --weights "$FILE" --split-run "$SPLIT_RUN" --out "$RUNS/baselines/$B" ${BASELINE_ARGS:-} || FAILED=$((FAILED + 1))
done
echo "baselines finished, failed steps: $FAILED, skipped for missing weights: $SKIPPED"
