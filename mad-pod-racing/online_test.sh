#!/bin/bash
# online_test.sh FILE.cpp SEEDBASE : plays vs a fixed panel of opponents, prints wins
FILE=$1; SB=${2:-1}
OPP="4389621 4483181 1495155 3409812 979169 6310102 947066 4753898"
cg() { curl -s -H "Authorization: Bearer $(cat ~/.config/codingame/token)" "$@"; }
API=https://www.codingame.com/api/v1
W=0; N=0
for o in $OPP; do
  for s in $SB; do
    R=$(jq -n --rawfile code "$FILE" --arg o "$o" --arg g "seed=$((s*1000+o%997))" '{language: "C++", code: $code, opponents: [($o|tonumber)], game_options: $g}' \
      | cg -X POST "$API/puzzles/mad-pod-racing/test-games?wait=30" -H 'Content-Type: application/json' --data-binary @-)
    while [ "$(echo "$R" | jq -r .status)" = "running" ] || [ "$(echo "$R" | jq -r .status)" = "pending" ]; do
      R=$(cg "$API/test-games/$(echo "$R" | jq -r .test_game_id)?wait=30&format=json")
    done
    LOG=$(echo "$R" | jq -r '.log // empty')
    ME=$(echo "$LOG" | grep -m1 "(me" | awk '{print $1}')
    WIN=$(echo "$LOG" | grep "ranking" | grep -oE '[0-9] [0-9]$' | awk '{print $1}')
    N=$((N+1)); [ -n "$ME" ] && [ "$WIN" = "$ME" ] && W=$((W+1))
    echo -n "$o:$([ "$WIN" = "$ME" ] && echo W || echo L$( [ -z "$LOG" ] && echo "?$(echo "$R"|jq -r .detail)")) "
    sleep 6
  done
done
echo; echo "wins $W/$N"
