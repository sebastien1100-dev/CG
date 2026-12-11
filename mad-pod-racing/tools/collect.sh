#!/bin/bash
# collect.sh FILE.cpp OUTDIR SEED N : play N games vs the data opponents list, store logs
F=$1; D=$2; SEED=$3; N=${4:-10}
cg() { curl -s -H "Authorization: Bearer $(cat ~/.config/codingame/token)" "$@"; }
API=https://www.codingame.com/api/v1
mkdir -p $D; W=0; i=0
head -$N /tmp/claude-0/s/125182042818/scratchpad/data/opps.txt | while read o r; do
  R=$(jq -n --rawfile code $F --argjson o $o --arg g "seed=$((SEED+o%100))" '{language: "C++", code: $code, opponents: [$o], game_options: $g}' | cg -X POST "$API/puzzles/mad-pod-racing/test-games?wait=30" -H 'Content-Type: application/json' --data-binary @-)
  while echo "$R" | jq -e '.test_game_id and (.log|not) and (.status!="failed")' >/dev/null 2>&1; do
    R=$(cg "$API/test-games/$(echo "$R" | jq -r .test_game_id)?wait=30")
  done
  echo "$R" | jq -r '.log // empty' > $D/g_$o.log 2>/dev/null || echo "$R" > $D/g_$o.log
  echo "$o $(grep ranking $D/g_$o.log)"
  sleep 6
done
