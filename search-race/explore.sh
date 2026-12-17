#!/bin/bash
# explore.sh INIT_MS SA_SECS "CFG1|CFG2|..." : fresh races per map with each env config, keep the best in sol/
MS=$1; SECS=$2; CFGS=$3
one() {
  i=$1
  IFS='|' read -ra CS <<< "$CFGS"
  for c in "${CS[@]}"; do
    out=$(env $c /tmp/claude-0/s/125182042818/sr_sa $i $SECS $MS none 2>/dev/null)
    new=$(echo "$out" | head -1 | awk '{print $2}')
    old=$(head -1 sol/$i.meta | awk '{print $2}')
    if [ -n "$new" ] && awk "BEGIN{exit !($new < $old)}"; then echo "$out" | head -1 > sol/$i.meta; echo "$out" | sed -n 2p > sol/$i.txt; echo "map $i $old -> $new ($c)"; fi
  done
}
export -f one; export MS SECS CFGS
seq 1 50 | xargs -P 4 -I{} bash -c 'one {}'
cat sol/*.meta | awk '{s+=$2} END {printf "TOTAL %.2f over %d maps\n", s, NR}'
