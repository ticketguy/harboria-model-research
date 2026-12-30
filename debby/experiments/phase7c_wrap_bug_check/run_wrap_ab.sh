#!/usr/bin/env bash
# Resumable: each job writes to its own log; a job is skipped if its log has a DONE marker.
cd "$(dirname "$0")"
run() { # run <log> <cmd...>
  local log="$1"; shift
  if grep -q "^##DONE##" "$log" 2>/dev/null; then echo "skip $log"; return; fi
  "$@" > "$log.tmp" 2>&1 && { cat "$log.tmp" > "$log"; echo "##DONE##" >> "$log"; rm -f "$log.tmp"; echo "done $log"; }
}
# Step 1 (already finished earlier) - mark existing logs as done if complete
for f in results/books_stag_sd_cross.log results/books_stag_sd_within.log; do
  grep -q "MEAN OVER 3 SEEDS" "$f" && ! grep -q "^##DONE##" "$f" && echo "##DONE##" >> "$f"
done
run results/books_def_sd_cross.log  ./build/bench_books_cross  --arch 1 --seeds 3
run results/books_def_sd_within.log ./build/bench_books_within --arch 1 --seeds 3
for s in 1 2 3; do
  run results/books_stag_st_cross_s$s.log  ./build/bench_books_cross  --arch 1 --stagger-decay --same-time --seed $s
  run results/books_stag_st_within_s$s.log ./build/bench_books_within --arch 1 --stagger-decay --same-time --seed $s
done
for s in 1 2 3; do
  run results/needle_within_s$s.log ./build/bench_needle_within --arch 1 --dense-train --stagger-decay --seed $s
  run results/needle_cross_s$s.log  ./build/bench_needle_cross  --arch 1 --dense-train --stagger-decay --seed $s
done
echo "ALL DONE" > results/ALL_DONE
