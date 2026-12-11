#!/bin/bash
# vs.sh FILE OPP_AGENT SEEDS...  -> W/L per seed
F=$1; O=$2; shift 2
cg() { curl -s -H "Authorization: Bearer $(cat ~/.config/codingame/token)" "$@"; }
API=https://www.codingame.com/api/v1
W=0; N=0
for s in "$@"; do
  R=$(jq -n --rawfile code "$F" --argjson o $O --arg g "seed=$s" '{language: "C++", code: $code, opponents: [$o], game_options: $g}' | cg -X POST "$API/puzzles/mad-pod-racing/test-games?wait=30" -H 'Content-Type: application/json' --data-binary @-)
  while echo "$R" | jq -e '.test_game_id and (.log|not) and (.status!="failed")' >/dev/null 2>&1; do
    R=$(cg "$API/test-games/$(echo "$R" | jq -r .test_game_id)?wait=30&format=json")
  done
  L=$(echo "$R" | jq -r 'if (.log|type)=="object" then (.log|"winner first): "+(.ranking|map(tostring)|join(" "))+" "+(.tooltips|tostring)) else (.log // .detail // .hint) end')
  echo "$L" > /tmp/claude-0/s/125182042818/scratchpad/vs_${O}_$s.log
  N=$((N+1)); if echo "$L" | grep -q "winner first): 0 1"; then W=$((W+1)); echo -n "W "; elif echo "$L" | grep -q "winner first"; then echo -n "L "; else echo -n "? "; fi
  sleep 5
done; echo " => $W/$N"
