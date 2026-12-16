#!/bin/bash
# optall.sh INIT_MS SA_SECS "WANG..." : for each map, keep the best race over the angle weights in sol/<idx>.txt
MS=$1; SECS=$2; WS=$3
one() {
  i=$1
  for w in $WS; do
    out=$(SR_WANG=$w /tmp/claude-0/s/125182042818/sr_sa $i $SECS $MS ${SEED:-none} 2>/dev/null)
    new=$(echo "$out" | head -1 | awk '{print $2}')
    old=$(head -1 sol/$i.meta 2>/dev/null | awk '{print $2}')
    if [ -z "$old" ] || awk "BEGIN{exit !($new < $old)}"; then echo "$out" | head -1 > sol/$i.meta; echo "$out" | sed -n 2p > sol/$i.txt; fi
  done
}
export -f one; export MS SECS WS SEED
seq 1 50 | xargs -P 4 -I{} bash -c 'one {}'
cat sol/*.meta | awk '{s+=$2} END {printf "TOTAL %.2f over %d maps\n", s, NR}'
