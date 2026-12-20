# Source from a guarded research wrapper. The watchdog inherits fd 9 by design.
# The parent supplies emergency_stop (research endpoint only) and restore.
research_parent_alive() {
  local pid=$1 identity=$2 stat tail state started
  IFS= read -r stat 2>/dev/null <"/proc/$pid/stat" || return 1
  tail=${stat##*) }
  read -r state _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ started _ <<<"$tail"
  [[ "$state" != Z && "$started" == "$identity" ]]
}

watch_research_session() {
  local parent=$1 identity=$2 deadline=$3 run=$4 sample_s=${5:-2}
  local low=0 available pressure stopped=false
  while research_parent_alive "$parent" "$identity"; do
    if [[ "$stopped" == false ]]; then
      available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
      pressure=$(awk '/^full/ {sub(/^avg10=/,"",$2); print $2}' /proc/pressure/memory)
      printf '%s %s %s\n' "$(date -Is)" "$available" "$pressure" >>"$run/host-watch.tsv"
      if awk -v m="$available" -v f="$pressure" 'BEGIN{exit !(m<8*1024*1024 || f>=20)}'; then
        low=$((low+1))
      else
        low=0
      fi
      if (( low >= 3 || SECONDS >= deadline )); then
        stopped=true
        touch "$run/watchdog-stop"
        emergency_stop
        if research_parent_alive "$parent" "$identity"; then
          kill -TERM "$parent" 2>/dev/null || true
        fi
      fi
    fi
    sleep "$sample_s"
  done
  if [[ ! -s "$run/exit-status.txt" ]]; then
    touch "$run/watchdog-stop"
    printf '%s\n' orphaned >"$run/watchdog-recovery.txt"
    restore 125
  fi
}
