#!/usr/bin/env bash
# Materialize the approved sweeps from the completed sizing job. No submission.
set -euo pipefail

pilot=${1:?Usage: prepare-sweeps.sh SIZING_DIRECTORY MAX_RANKS OUTPUT_DIRECTORY}
nodes=${2:?Set the largest MPI rank count}
output=${3:?Set a fresh directory under benchmarks/plans}
samples=${MAX_SAMPLES:-7}
compact=${COMPACT:-0}
plan="$pilot/selected-plan.txt"
input="$pilot/selected-input.txt"
if [[ $compact == 1 ]]; then
    plan="$pilot/strong-server.txt"
    input="$pilot/inputs/archive-seed.txt"
    samples=3
fi
test -s "$plan" && test -s "$input"
[[ $nodes =~ ^[1-9][0-9]*$ ]] && (( nodes <= 50 )) || exit 2
[[ $samples =~ ^[1-9][0-9]*$ ]] && (( samples >= 2 )) || exit 2
radius=$(awk '$1 == "radius" { print $2 }' "$input")
[[ $radius =~ ^[1-9][0-9]*$ ]] && (( radius >= 3 )) || exit 2

mkdir "$output"
mkdir "$output/inputs"
if [[ $compact == 1 ]]; then
    radius=14
    build/descartes_generate --from "$input" --radius "$radius" \
        --output "$output/inputs/strong.txt"
else
    cp "$input" "$output/inputs/strong.txt"
fi

write_plan() {
    local name=$1 seconds=14
    case "$name" in
        width) seconds=20 ;;
        weak) seconds=25 ;;
    esac
    awk -v limit="$nodes" -v plan="$name" -v samples="$samples" -v compact="$compact" \
        -v seconds="$seconds" '
        $1 ~ /^(blocks|seed|warmup)$/ {print}
        $1 == "samples" {print $1, ($2 < samples ? $2 : samples)}
        $1 == "run" {
            if ($2 ~ /^cuda_mpi_(full|coordinate)_[0-9]+$/) {
                split($2, fields, "_")
                p = fields[4] + 0
                if (p > limit) next
                if (compact && plan != "strong" &&
                    p != 1 && p != 3 && p != 9 && p != 27 && p != limit) next
            }
            if (plan == "weak" && $2 !~ /^cuda_mpi_(full|coordinate)_[0-9]+$/) next
            if (compact) $2 = $2 " timeout --kill-after=2s " seconds "s"
            print
        }' "$2" > "$output/$name.txt"
}

write_plan strong "$plan"
printf 'input strong inputs/strong.txt\n' >> "$output/strong.txt"

# Reuse the initial quadruple. At d=16 these are the d=14 and d=15 sweeps.
for offset in 2 1; do
    d=$((radius - offset))
    name="radius-$d"
    write_plan "$name" "$plan"
    build/descartes_generate --from "$input" --radius "$d" \
        --output "$output/inputs/$name.txt"
    printf 'input %s inputs/%s.txt\n' "$name" "$name" >> "$output/$name.txt"
done

# The radius sweep supplies the W=1 control at the same d.
write_plan width "$plan"
for words in 2 4; do
    name="width-$words-d$((radius - 2))"
    build/descartes_generate --from "$input" --radius "$((radius - 2))" --words "$words" \
        --output "$output/inputs/$name.txt"
    printf 'input %s inputs/%s.txt\n' "$name" "$name" >> "$output/width.txt"
done

# Keep 3^d/P fixed and never exceed the admitted strong radius.
weak_nodes=1
for p in 3 9 27; do
    if (( p <= nodes )); then weak_nodes=$p; fi
done
write_plan weak "$plan"
d=$((radius - 3))
for p in 1 3 9 27; do
    if (( p > weak_nodes )); then break; fi
    name="weak-$p"
    build/descartes_generate --from "$input" --radius "$d" \
        --output "$output/inputs/$name.txt"
    printf 'input %s inputs/%s.txt\n' "$name" "$name" >> "$output/weak.txt"
    for form in full coordinate; do
        printf 'pair cuda_mpi_%s_%s %s weak\n' "$form" "$p" "$name" >> "$output/weak.txt"
    done
    d=$((d + 1))
done
printf '%s\n' "$weak_nodes" > "$output/weak-nodes.txt"
