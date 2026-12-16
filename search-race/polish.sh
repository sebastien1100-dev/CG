#!/bin/bash
# polish.sh SA_SECS T0 SEED : annealing from each map's best race sol/<i>.txt, keep if better
SECS=$1; T0=$2; SEED=$3
one() {
  i=$1
  out=$(SR_T0=$T0 SR_SEED=$((SEED*100+i)) /tmp/claude-0/s/125182042818/sr_sa $i $SECS 0 sol/$i.txt 2>/dev/null)
  new=$(echo "$out" | head -1 | awk '{print $2}')
  old=$(head -1 sol/$i.meta | awk '{print $2}')
  if [ -n "$new" ] && awk "BEGIN{exit !($new < $old)}"; then echo "$out" | head -1 > sol/$i.meta; echo "$out" | sed -n 2p > sol/$i.txt; echo "map $i $old -> $new"; fi
}
export -f one; export SECS T0 SEED
seq 1 50 | xargs -P 4 -I{} bash -c 'one {}'
cat sol/*.meta | awk '{s+=$2} END {printf "TOTAL %.2f over %d maps\n", s, NR}'
