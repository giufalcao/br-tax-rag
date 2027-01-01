#!/bin/sh
# Search twice over the same index, evaluate both and fail if the two reports differ.
#
#   scripts/reproduce-search.sh INDEX [options of retrieve]
#
# DATASET (default v2), DATA and SPLIT_FILE choose the data. Development split only.
# The reranker scores are cached (data/rerank-scores.json), so with the reranker the second
# run does not score the pairs again; add --no-rerank to leave it out.
set -eu
[ $# -ge 1 ] || { echo "usage: $0 INDEX [options of retrieve]" >&2; exit 2; }
index=$1
shift
run=${BR_TAX_RAG:-uv run br-tax-rag}
dataset=${DATASET:-v2}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

for n in 1 2; do
  $run retrieve --dataset "$dataset" ${DATA:+--data "$DATA"} \
    ${SPLIT_FILE:+--split-file "$SPLIT_FILE"} --index "$index" --out "$out/$n.jsonl" "$@"
  $run evaluate "$out/$n.jsonl" --dataset "$dataset" ${DATA:+--data "$DATA"} \
    ${SPLIT_FILE:+--split-file "$SPLIT_FILE"} --out "$out/report-$n.json" >/dev/null
done

if ! cmp -s "$out/report-1.json" "$out/report-2.json"; then
  echo "the two reports differ:" >&2
  diff "$out/report-1.json" "$out/report-2.json" | head -20 >&2
  exit 1
fi
echo "the two reports are identical"
