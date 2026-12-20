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
check raw_json --mode json --stream --length 8192 130048
check chat_stream --mode both --chat --stream --length 8192
check chat --mode both --chat --length 8192
check raw --mode both --length 8192
check raw_plain --mode plain --stream --length 8192
