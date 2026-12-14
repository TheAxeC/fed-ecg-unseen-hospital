#!/bin/bash
# Checks the job layout of the reproduction run without computing anything: no GPU, no env, no real cache, no
# scheduler. It runs the line selection of train.slurm through DRY_RUN=1, which prints "run <name>" or "skip <name>"
# for each run an array task selects and exits before the env or the cache; it runs the training loop of train.slurm
# with NO_STAGE=1 and a stand-in trainer that writes a stub result.json or exits 1; and it runs run_all.sh in a scratch
# copy of the project with a stand-in sbatch that records each submission. Every check prints PASS or FAIL, a failed
# call included, and the last line is ALL PASS or the number failed. Run from anywhere: bash code/hpc/test-repro-layout.sh
# No set -e: a failing call shows as a FAIL line of its check instead of ending the test.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="$(cd "$HERE/../.." && pwd)"
TRAIN="$HERE/train.slurm"
LIST="$HERE/runs_unseen.txt"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
FAILS=0
pass() { echo "PASS $1"; }
fail() { echo "FAIL $1"; FAILS=$((FAILS + 1)); }

# The run names of a list, comment and blank lines skipped, read with awk so the expectation does not reuse the
# grep and sed of train.slurm.
names() { awk '!/^[[:space:]]*#/ && !/^[[:space:]]*$/ {print $1}' "$@"; }
EXPECT="$TMP/expect.txt"; names "$LIST" > "$EXPECT"
N=$(wc -l < "$EXPECT" | tr -d ' ')

# dry <project> <task> VAR=value...: the dry-run output of one array task.
dry() { local P="$1" T="$2"; shift 2
  env -u SKIP_DONE -u NO_STAGE "$@" DRY_RUN=1 SLURM_SUBMIT_DIR="$P" SLURM_ARRAY_TASK_ID="$T" bash "$TRAIN"; }

# The selections of tasks first..last, concatenated in task order, with each task's count in $TMP/counts.
tasks() { local P="$1" FIRST="$2" LAST="$3"; shift 3; : > "$TMP/counts"; local T
  for T in $(seq "$FIRST" "$LAST"); do dry "$P" "$T" "$@" > "$TMP/task$T"; wc -l < "$TMP/task$T" | tr -d ' ' >> "$TMP/counts"; cat "$TMP/task$T"; done; }

[ "$N" = 168 ] && pass "runs_unseen.txt holds 168 runs" || fail "runs_unseen.txt holds $N runs, expected 168"

# Case 1: RUNS=unseen PER_TASK=42, tasks 0 to 3: every run exactly once, in the list's order, 42 per task.
tasks "$PROJ" 0 3 RUNS=unseen PER_TASK=42 > "$TMP/c1"
if sed 's/^run //' "$TMP/c1" | cmp -s - "$EXPECT" && [ "$(sort "$TMP/c1" | uniq -d | wc -l | tr -d ' ')" = 0 ] \
   && [ "$(tr '\n' ' ' < "$TMP/counts")" = "42 42 42 42 " ] && ! grep -qv '^run ' "$TMP/c1"; then
  pass "RUNS=unseen PER_TASK=42, tasks 0-3: the 168 runs once each, in order, 42 per task, none skipped"
else fail "RUNS=unseen PER_TASK=42, tasks 0-3 (counts $(tr '\n' ' ' < "$TMP/counts"))"; fi
if dry "$PROJ" 4 RUNS=unseen PER_TASK=42 > /dev/null 2>&1; then fail "task 4 of 42 per task should find no line"
else pass "RUNS=unseen PER_TASK=42, task 4: no line, error exit"; fi

# Case 2: RUNS=unseen PER_TASK=1, task 0: the first line of the list, as before; also with PER_TASK unset.
[ "$(dry "$PROJ" 0 RUNS=unseen PER_TASK=1)" = "run $(head -1 "$EXPECT")" ] \
  && pass "RUNS=unseen PER_TASK=1, task 0: the first line ($(head -1 "$EXPECT"))" || fail "RUNS=unseen PER_TASK=1, task 0"
[ "$(dry "$PROJ" 167 RUNS=unseen)" = "run $(tail -1 "$EXPECT")" ] \
  && pass "RUNS=unseen, PER_TASK unset, task 167: the last line" || fail "RUNS=unseen, PER_TASK unset, task 167"

# Case 3: a single .txt path relative to the project folder selects as the name does.
[ "$(dry "$PROJ" 5 RUNS=code/hpc/runs_unseen.txt PER_TASK=1)" = "run $(sed -n 6p "$EXPECT")" ] \
  && pass "RUNS=code/hpc/runs_unseen.txt, task 5: the sixth line" || fail "RUNS=code/hpc/runs_unseen.txt, task 5"

# A scratch project with runs_unseen.txt split into two lists, with comment and blank lines inside them.
FAKE="$TMP/proj"; mkdir -p "$FAKE/code/hpc"
{ echo "# first part"; grep -v '^[[:space:]]*#' "$LIST" | head -100; echo; } > "$FAKE/code/hpc/runs_parta.txt"
{ echo "# second part"; echo; grep -v '^[[:space:]]*#' "$LIST" | grep -v '^[[:space:]]*$' | tail -n +101; } \
  > "$FAKE/code/hpc/runs_partb.txt"

# Case 4: several lists separated by commas, read as one list in the order given, by name and by path.
for R in parta,partb parta,code/hpc/runs_partb.txt; do
  tasks "$FAKE" 0 3 RUNS="$R" PER_TASK=42 > "$TMP/c4"
  if sed 's/^run //' "$TMP/c4" | cmp -s - "$EXPECT" && [ "$(tr '\n' ' ' < "$TMP/counts")" = "42 42 42 42 " ]; then
    pass "RUNS=$R PER_TASK=42, tasks 0-3: the 168 runs once each, in order, 42 per task"
  else fail "RUNS=$R PER_TASK=42, tasks 0-3 (counts $(tr '\n' ' ' < "$TMP/counts"))"; fi
done

# Case 5: a remainder: 50 per task over 4 tasks gives 50, 50, 50 and 18, every run once.
tasks "$FAKE" 0 3 RUNS=parta,partb PER_TASK=50 > "$TMP/c5"
if sed 's/^run //' "$TMP/c5" | cmp -s - "$EXPECT" && [ "$(tr '\n' ' ' < "$TMP/counts")" = "50 50 50 18 " ]; then
  pass "RUNS=parta,partb PER_TASK=50, tasks 0-3: 50 50 50 18, every run once, in order"
else fail "RUNS=parta,partb PER_TASK=50 (counts $(tr '\n' ' ' < "$TMP/counts"))"; fi

# Case 6: SKIP_DONE. The second run of the first task has a result.json in the scratch project.
DONE_RUN=$(sed -n 2p "$EXPECT"); mkdir -p "$FAKE/results/runs/$DONE_RUN"; echo '{}' > "$FAKE/results/runs/$DONE_RUN/result.json"
OUT=$(dry "$FAKE" 0 RUNS=parta,partb PER_TASK=42)
[ "$(grep -c '^run ' <<< "$OUT")" = 42 ] && ! grep -q '^skip ' <<< "$OUT" \
  && pass "SKIP_DONE unset: no run skipped although $DONE_RUN has a result.json" || fail "SKIP_DONE unset"
OUT=$(dry "$FAKE" 0 RUNS=parta,partb PER_TASK=42 SKIP_DONE=0)
! grep -q '^skip ' <<< "$OUT" && pass "SKIP_DONE=0: no run skipped" || fail "SKIP_DONE=0"
OUT=$(dry "$FAKE" 0 RUNS=parta,partb PER_TASK=42 SKIP_DONE=1)
[ "$(grep '^skip ' <<< "$OUT")" = "skip $DONE_RUN" ] && [ "$(grep -c '^run ' <<< "$OUT")" = 41 ] \
  && pass "SKIP_DONE=1: only $DONE_RUN skipped, 41 run" || fail "SKIP_DONE=1"
# In the project itself every run has its committed result.json; without SKIP_DONE all 168 still train.
tasks "$PROJ" 0 3 RUNS=unseen PER_TASK=42 > "$TMP/c6"
[ "$(grep -c '^run ' "$TMP/c6")" = 168 ] && pass "SKIP_DONE unset in the project: all 168 run" || fail "SKIP_DONE unset in the project"

# Case 7: run_all.sh in a scratch copy of the project, with a stand-in sbatch on PATH that records each call and
# prints a job id. It must submit exactly 3 jobs: the cache, one array of 4 tasks with 42 runs each, the tables.
# It runs with SKIP_DONE=1, DRY_RUN=1 and NO_STAGE=1 in its environment: the training array must still get 0 for each.
RA="$TMP/ra"; mkdir -p "$RA/code/hpc" "$TMP/bin" "$TMP/pn/training/ningbo" "$TMP/pn/evaluation-2021" "$TMP/pn/ptbxl-1.0.1"
cp "$PROJ/code/run_all.sh" "$RA/code/"; cp "$PROJ/code/hpc/cluster.sh" "$RA/code/hpc/"
touch "$TMP/env.tgz" "$TMP/pn/evaluation-2021/weights.csv" "$TMP/pn/ptbxl-1.0.1/ptbxl_database.csv"
cat > "$TMP/bin/sbatch" <<'EOF'
#!/bin/bash
# The settings check of cluster.sh (sbatch --test-only) passes and is not a submission.
case " $* " in *" --test-only "*) exit 0 ;; esac
echo "RUNS=${RUNS:-} PER_TASK=${PER_TASK:-} SKIP_DONE=${SKIP_DONE:-} DRY_RUN=${DRY_RUN:-} NO_STAGE=${NO_STAGE:-} $*" >> "$SBATCH_LOG"
echo $((1000 + $(wc -l < "$SBATCH_LOG")))
EOF
chmod +x "$TMP/bin/sbatch"
# run_all <list file>: run_all.sh with that file as runs_unseen.txt; the recorded calls go to $TMP/sbatch.log.
run_all() { cp "$1" "$RA/code/hpc/runs_unseen.txt"; rm -f "$TMP/sbatch.log"
  SBATCH_LOG="$TMP/sbatch.log" PATH="$TMP/bin:$PATH" ENV_TARBALL="$TMP/env.tgz" PN2021_DIR="$TMP/pn" \
    SKIP_DONE=1 DRY_RUN=1 NO_STAGE=1 env -u RUNS -u PER_TASK bash "$RA/code/run_all.sh" > "$TMP/ra.out" 2>&1; }
run_all "$LIST"; RC=$?
L1=$(sed -n 1p "$TMP/sbatch.log" 2>/dev/null); L2=$(sed -n 2p "$TMP/sbatch.log" 2>/dev/null); L3=$(sed -n 3p "$TMP/sbatch.log" 2>/dev/null)
if [ "$RC" = 0 ] && [ "$(wc -l < "$TMP/sbatch.log" | tr -d ' ')" = 3 ] && [[ "$L1" == *"--partition=main-gpu code/hpc/cache_pn.slurm" ]] \
   && [[ "$L2" == "RUNS=unseen PER_TASK=42 SKIP_DONE=0 DRY_RUN=0 NO_STAGE=0 "* ]] && [[ "$L2" == *"--array=0-3 "* ]] \
   && [[ "$L2" == *"--dependency=afterok:1001 "* ]] && [[ "$L2" == *"--time=30:00:00 "* ]] \
   && [[ "$L2" == *"--partition=main-gpu --gres=gpu:1 --constraint=a40 --exclude=ctit088 "* ]] && [[ "$L2" == *code/hpc/train.slurm ]] \
   && [[ "$L3" == *"--partition=main-gpu --dependency=afterok:1002 code/hpc/tables.slurm" ]]; then
  pass "run_all.sh with SKIP_DONE=1 DRY_RUN=1 NO_STAGE=1 in its shell: 3 jobs: cache; training array 0-3 with RUNS=unseen PER_TASK=42 SKIP_DONE=0 DRY_RUN=0 NO_STAGE=0 --time=30:00:00 after the cache; tables after the array"
else fail "run_all.sh submissions (exit $RC):"; cat "$TMP/sbatch.log" 2>/dev/null; cat "$TMP/ra.out"; fi
sed 's/^/  run_all.sh: /' "$TMP/ra.out"

# Case 8: the array range follows N and PER_TASK for short lists: 5 runs give 2 per task over 3 tasks (0-2), 3 runs
# give 1 per task over 3 tasks (0-2), so every task has a line.
for K in 5:2:0-2 3:1:0-2; do
  IFS=: read -r NR PT RANGE <<< "$K"
  { echo "# short list"; head -"$NR" "$EXPECT" | sed 's/$/ --seed 0/'; } > "$TMP/short.txt"
  run_all "$TMP/short.txt"; RC=$?; L2=$(sed -n 2p "$TMP/sbatch.log" 2>/dev/null)
  if [ "$RC" = 0 ] && [[ "$L2" == "RUNS=unseen PER_TASK=$PT "* ]] && [[ "$L2" == *"--array=$RANGE "* ]]; then
    pass "run_all.sh with $NR runs: PER_TASK=$PT --array=$RANGE"
  else fail "run_all.sh with $NR runs (exit $RC): $L2"; fi
done

# Case 9: a failing run does not stop its task. A stand-in trainer in a scratch project writes a stub result.json,
# or exits 1 when its arguments hold --fail; train.slurm runs with NO_STAGE=1 and an empty stand-in cache.
ST="$TMP/st"; mkdir -p "$ST/code/hpc" "$ST/cache"; touch "$ST/cache/pn2021_signals.npy" "$ST/cache/pn2021_meta.npz"
cat > "$ST/code/standin.py" <<'EOF'
import json, os, sys
args = sys.argv[1:]
if "--fail" in args:
    sys.exit(1)
out = args[args.index("--out") + 1]
os.makedirs(out, exist_ok=True)
json.dump({"args": args}, open(os.path.join(out, "result.json"), "w"))
EOF
printf '%s\n' "# stand-in runs" "ok_a --x 1" "bad_b --fail" "ok_c --x 3" > "$ST/code/hpc/runs_standin.txt"
env -u SKIP_DONE -u DRY_RUN RUNS=standin PER_TASK=3 TRAINER=code/standin.py FLPART_CACHE="$ST/cache" NO_STAGE=1 \
  SLURM_SUBMIT_DIR="$ST" SLURM_ARRAY_TASK_ID=0 bash "$TRAIN" > "$TMP/st.out" 2>&1; RC=$?
if [ "$RC" = 1 ] && [ -f "$ST/results/runs/ok_a/result.json" ] && [ -f "$ST/results/runs/ok_c/result.json" ] \
   && [ ! -e "$ST/results/runs/bad_b" ] && grep -q '^ERROR: failed runs of task 0: bad_b$' "$TMP/st.out"; then
  pass "a failing run (bad_b) does not stop its task: ok_a and ok_c written, the task names bad_b and exits 1"
else fail "failing run (exit $RC):"; cat "$TMP/st.out"; fi
sed 's/^/  train.slurm: /' "$TMP/st.out"
rm -rf "$ST/results"; printf '%s\n' "ok_a --x 1" "ok_c --x 3" > "$ST/code/hpc/runs_standin.txt"
env -u SKIP_DONE -u DRY_RUN RUNS=standin PER_TASK=2 TRAINER=code/standin.py FLPART_CACHE="$ST/cache" NO_STAGE=1 \
  SLURM_SUBMIT_DIR="$ST" SLURM_ARRAY_TASK_ID=0 bash "$TRAIN" > "$TMP/st.out" 2>&1; RC=$?
[ "$RC" = 0 ] && [ -f "$ST/results/runs/ok_a/result.json" ] && [ -f "$ST/results/runs/ok_c/result.json" ] \
  && pass "no failing run: both written, the task exits 0" || { fail "no failing run (exit $RC):"; cat "$TMP/st.out"; }

# Every line of code/ outside code/attic/ that names a cache folder under data/ names this paper's own folder.
OTHERS=$(grep -rn 'data.*-cache' "$PROJ/code" --exclude-dir=attic --exclude="$(basename "${BASH_SOURCE[0]}")" \
  | grep -v 'fed-ecg-unseen-hospital-cache' || true)
[ -z "$OTHERS" ] && pass "every cache folder named in code/ outside code/attic/ is ~/data/fed-ecg-unseen-hospital-cache" \
  || { fail "a cache folder other than this paper's is named:"; echo "$OTHERS"; }

[ "$FAILS" = 0 ] && echo "ALL PASS" || { echo "$FAILS FAILED"; exit 1; }
