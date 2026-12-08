#!/usr/bin/env bash
# Derive plot tables from one downloaded campaign without writing into its raw data.
set -euo pipefail

job=$(cd -- "${1:?Set the downloaded job directory}" && pwd)
output=${2:?Set a new plot-input directory}
tables=${3:-build/descartes_tables}
test "$(cat "$job/exit-status.txt")" = 0
test -f "$job/complete"
test -s "$job/calibration.csv"
test -s "$job/measurement-site.json"

if [[ -e $output ]]; then
    printf 'Use a fresh plot-input directory: %s\n' "$output" >&2
    exit 1
fi
parent=$(dirname -- "$output")
mkdir -p -- "$parent"
scratch=$(mktemp -d "$parent/.descartes-export-XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/plots"

for study in strong radius-12 radius-13 width weak; do
    raw="$job/$study"
    plan="$job/campaign/$study.txt"
    test -f "$raw/complete"
    test -s "$plan"
    work="$scratch/$study"
    mkdir "$work"
    for table in samples.csv manifest.json process-times.csv usage.csv; do
        test -s "$raw/$table"
        ln -s "$raw/$table" "$work/$table"
    done
    "$tables" --analytical --plan "$plan" --calibration "$job/calibration.csv" \
        --results "$work" --output "$work"
    "$tables" --plot-input --plan "$plan" --results "$work" --output "$scratch/plots/$study"
    cp "$job/measurement-site.json" "$scratch/plots/$study/"
    printf 'archived_raw=%s\n' "$raw" >> "$scratch/plots/$study/export-info.txt"
done

mv -- "$scratch/plots" "$output"
