set -euo pipefail
r=$1
container=$2
root="$r/soak"
mkdir "$root"
pid=$(sudo -n docker inspect -f '{{.State.Pid}}' "$container")
cgroup=$(awk -F: '$1==0 {print $3}' "/proc/$pid/cgroup")
test -n "$cgroup" && test "$cgroup" != /
cg="/sys/fs/cgroup$cgroup"
sample() {
  local label=$1
  curl -fsS --max-time 5 http://127.0.0.1:18746/metrics > "$root/$label.prom"
  for field in memory.current memory.peak memory.swap.current memory.events memory.pressure; do
    cat "$cg/$field" > "$root/$label.$field"
  done
  cat /proc/pressure/{cpu,memory,io} > "$root/$label.host-pressure"
  grep -E '^(MemAvailable|SwapFree|Shmem):' /proc/meminfo > "$root/$label.host-memory"
  timeout 8s sudo -n amd-smi metric -g 0 1 --temperature --power --usage --mem-usage --json > "$root/$label.gpus.json"
  test "$(cat "$root/$label.memory.swap.current")" = 0
  awk '$1=="oom" || $1=="oom_kill" {if ($2) exit 1}' "$root/$label.memory.events"
  awk '$1=="MemAvailable:" {exit !($2 >= 7*1024*1024)}' "$root/$label.host-memory"
}
sample before
start=$SECONDS
pass=0
while ((SECONDS - start < 1200)); do
  pass=$((pass+1))
  for shape in 8192:16 32512:4 65024:2 130048:2; do
    stem=$(printf 'pass-%02d-%s-c%s' "$pass" "${shape%:*}" "${shape#*:}")
    CONTROL_CACHE_SALT="recovery-${r##*/}-$pass-$shape" CONTROL_PROMPT_NONCE="C# coded workload soak $pass. " \
      python3 "$r/probe-engram-capacity.py" "${shape%:*}" "${shape#*:}" > "$root/$stem.json"
    jq -e '.sampling_errors == [] and (.requests|length) == .concurrency' "$root/$stem.json" >/dev/null
    sample "$stem"
  done
done
printf '%s\n' "$((SECONDS-start))" > "$root/elapsed-s.txt"
sample after
awk '/^vllm:num_preemptions_total[{ ]/ {total[FILENAME]+=$NF; seen[FILENAME]++}
     END {exit !(seen[ARGV[1]] && seen[ARGV[2]] && total[ARGV[1]]==total[ARGV[2]])}' "$root/before.prom" "$root/after.prom"
