#!/bin/bash
# panel.sh FILE.cpp [SEEDBASE] : 2 games vs each of 6 opponents ranked ~80-200
F=$1; S=${2:-31}
T=0; N=0
for o in 6980889 6951093 6818725 2582858 6913401 3989204; do
  R=$(./vs.sh "$F" $o $S $((S+1)) | tail -1)
  w=$(echo "$R" | grep -oE "=> [0-9]+" | grep -oE "[0-9]+")
  T=$((T+w)); N=$((N+2)); echo -n "$o:$w "
done
echo; echo "panel $T/$N"
