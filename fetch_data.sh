#!/bin/bash
# Fetches the open PhysioNet/CinC Challenge 2021 training set this project reads and checks every file against
# PhysioNet's SHA256SUMS.txt.
#   bash code/fetch_data.sh
# The training set goes to $PN2021_DIR (default ~/data/physionet-challenge-2021), with the PTB-XL 1.0.1 database table in
# its ptbxl-1.0.1 folder and the challenge's label tables in its evaluation-2021 folder. Files that are present and
# match their checksum are skipped, so a broken download is resumed by running the script again.
set -euo pipefail
PN2021_DIR="${PN2021_DIR:-$HOME/data/physionet-challenge-2021}"
JOBS="${FETCH_JOBS:-16}"

if command -v sha256sum >/dev/null; then SHA="sha256sum"; else SHA="shasum -a 256"; fi

fetch() {  # fetch <physionet base url> <target dir> <grep filter for the file list>
    local base="$1" dir="$2" filter="$3"
    mkdir -p "$dir"
    curl -sSfL "$base/SHA256SUMS.txt" | grep -E "$filter" > "$dir/.sha256sums"
    # Fetch the files that are missing, plus the present files that do not match their checksum.
    ( cd "$dir"
      : > .todo; : > .present
      while read -r sum f; do if [ -f "$f" ]; then echo "$sum  $f" >> .present; else echo "$f" >> .todo; fi; done < .sha256sums
      if [ -s .present ]; then $SHA -c .present 2>/dev/null | grep ': FAILED' | sed 's/: FAILED.*$//' >> .todo || true; fi
      rm -f .present )
    echo "$dir: $(wc -l < "$dir/.sha256sums") files listed, $(wc -l < "$dir/.todo") to fetch"
    if [ -s "$dir/.todo" ]; then
        ( cd "$dir" && xargs -P "$JOBS" -I{} sh -c 'mkdir -p "$(dirname "{}")" && curl -sSfL --retry 5 -o "{}" "'"$base"'/{}"' < .todo )
    fi
    ( cd "$dir" && $SHA -c --status .sha256sums ) || { echo "ERROR: checksum mismatch in $dir; run the script again" >&2; exit 1; }
    rm -f "$dir/.todo"
    echo "$dir: all files match SHA256SUMS.txt"
}

fetch "https://physionet.org/files/challenge-2021/1.0.3" "$PN2021_DIR" ' training/'
# PTB-XL patient ids. The challenge's PTB-XL part is PTB-XL 1.0.1 (21,837 records, HR<n> is ecg_id n);
# PTB-XL 1.0.3 has 21,799 of them, so the ids come from the 1.0.1 table.
fetch "https://physionet.org/files/ptb-xl/1.0.1" "$PN2021_DIR/ptbxl-1.0.1" ' ptbxl_database\.csv$'
# The scored label set and its equivalence classes come from the challenge's evaluation code (BSD-2-Clause),
# pinned to one commit.
EVAL="$PN2021_DIR/evaluation-2021"; mkdir -p "$EVAL"
COMMIT=e2a75fc01f729cb74cc4e853e054ce81e28381fc
cat > "$EVAL/.sha256sums" <<'EOF'
668cb04555a97e8977488cb4bb6088d0d2bf9e59557945deedf29d5065c14d2b  weights.csv
fad13ad9f7ca230e7e6392ac8a264cb7cd157879525129f964c5f708eabb41d0  dx_mapping_scored.csv
ce53c9e35406e922f1634a38bb13c31e8cf7603291641a16c201d8e679f4fe94  dx_mapping_unscored.csv
EOF
for f in weights.csv dx_mapping_scored.csv dx_mapping_unscored.csv; do
    curl -sSf -o "$EVAL/$f" "https://raw.githubusercontent.com/physionetchallenges/evaluation-2021/$COMMIT/$f"
done
( cd "$EVAL" && $SHA -c --status .sha256sums ) || { echo "ERROR: checksum mismatch in $EVAL" >&2; exit 1; }
echo "$EVAL: label tables match their pinned checksums"
