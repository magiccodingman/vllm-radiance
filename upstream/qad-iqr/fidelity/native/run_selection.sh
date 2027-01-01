#!/usr/bin/env bash
# Invoke from the isolated lab. The native runner checks both physical devices.
set -euo pipefail
: "${MUSE_MODELS:?set to the parent of both model roots}"
export MUSE_LAB=$PWD PYTHONPATH=$PWD/source:$PWD
Y=$MUSE_MODELS
one(){
 local t=$1 p=$2 reps=$3 w v m tag r
 local base=$Y/muse-iqr-v5/$t-plus-DF2-Vision.rad trial=$Y/muse-iqr-fidelity/$t-$p-DF2-Vision.rad
 python3 - "$base" "$trial" "reports/g3${t,,}-files.json" <<'PY'
import sys,hashlib,json,pathlib
out=[]
for f in sys.argv[1:3]:
 path=pathlib.Path(f)
 with path.open("rb") as h:
  s=hashlib.sha256()
  while x:=h.read(8<<20):s.update(x)
 digest=s.hexdigest()
 assert digest==json.loads(path.with_suffix(".json").read_bytes())["sha256"]
 out.append(digest)
with open(sys.argv[3],"x") as h:json.dump(out,h)
PY
 for r in $(seq 1 "$reps");do
  for m in timing apps;do
   if [[ $m == apps && $r != 1 ]];then continue;fi
   for w in 15 0;do
    for v in $(if [[ $r == 2 ]];then echo trial base;else echo base trial;fi);do
     tag=g3${t,,}-$v-2-$w-$m-$r
     echo "$tag";date -u
     bash review/native/run "$tag" "${!v}" "$w" 2 "$m" "$r"
     if test "$m" = apps;then python3 -B appgrade.py "reports/$tag";python3 -B review/native/tasks.py grade "reports/$tag";fi
     sleep 7
    done
   done
  done
 done
}
[[ $# == 3 && $1 =~ ^IQ[234]R(-[LS])?$ && $2 =~ ^(gradient|robust)$ && $3 =~ ^[1-3]$ ]] || exit 2
one "$@"
