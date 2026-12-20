set -eu
cd "$1"
python3 ../startup_signal.py "$PWD" > startup.json
check(){
 name=$1; shift
 rc=0
 python3 ../retrieval.py --base-url http://127.0.0.1:18746 --model qwen4-dev "$@" > "$name.jsonl" || rc=$?
 echo "$name $rc" >> outcomes
 test "$rc" = 0 || { test "$rc" = 1 && test -s "$name.jsonl"; }
}
check plain --mode plain --length 8192
check code --mode regex --length 8192
grep -qx "code 0" outcomes
check streamed --mode regex --stream --length 8192 130048
check long --mode regex --length 32512 65024 130048
