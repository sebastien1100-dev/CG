#!/bin/bash
# online_test.sh FILE.cpp [SEED] : plays vs a fixed panel of Legend opponents (rank ~700-1000)
F=$1; S=${2:-1}
T=0
for o in 4389621 4483181 1495155 3409812 979169 6310102 947066 4753898; do
  R=$(./vs.sh "$F" $o $((S*1000+o%997)) | tail -1)
  echo -n "$o:$R | "
  echo "$R" | grep -q "=> 1/1" && T=$((T+1))
done
echo; echo "wins $T/8"
