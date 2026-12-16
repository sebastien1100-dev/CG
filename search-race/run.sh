#!/bin/bash
# run.sh BIN [env...] : score all 50 maps in parallel (4 jobs); prints total of the 50 times
BIN=$1; shift
seq 1 50 | xargs -P 4 -I{} env "$@" $BIN {} | grep -v TOTAL | sort -V > /tmp/claude-0/s/125182042818/scratchpad/sr_last.txt
awk '{s+=$2; if($2>=1000) f++} END {printf "TOTAL %.2f  fails %d\n", s, f}' /tmp/claude-0/s/125182042818/scratchpad/sr_last.txt
