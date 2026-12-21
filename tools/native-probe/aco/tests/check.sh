#!/bin/sh
# check.sh ACO_LIFT: lift each tests/NAME.s for every NAME.TARGET.hex beside it and compare the bytes.
# Run inside the native-tools container (native-session/nt), with /data/games mounted.
L=$1; D=$(cd "$(dirname "$0")" && pwd); T=$(mktemp -d); fail=0
for h in "$D"/*.hex; do
  n=$(basename "$h" .hex); src=${n%.*}; tgt=${n##*.}
  if "$L" "$tgt" "$D/$src.s" "$T/out.bin" >/dev/null 2>"$T/err" && [ "$(od -An -v -tx1 "$T/out.bin" | tr -d " \n")" = "$(tr -d '\n' < "$h")" ]; then
    echo "ok   $n"
  else
    echo "FAIL $n: $(tail -1 "$T/err")"; fail=1
  fi
done
rm -rf "$T"; exit $fail
