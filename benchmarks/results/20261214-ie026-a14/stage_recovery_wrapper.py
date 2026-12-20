"""Stage the lease-retaining watchdog over the pinned resident wrapper."""

import argparse
from hashlib import sha256
from pathlib import Path


EXPECTED_WRAPPER = "6c3ed7ec23362382791c75de4061252612735c0ad505eb666dee0353f11552dc"


def replace(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"unexpected wrapper anchor: {anchor!r}")
    return source.replace(anchor, replacement)


def stage(raw, previous, run, *, fault_window=False):
    if sha256(raw).hexdigest() != EXPECTED_WRAPPER:
        raise ValueError("unexpected resident wrapper source")
    source = raw.decode().replace(str(previous), str(run)).replace(previous.name, run.name)
    source = replace(source, "restore() {\n  local rc=$?\n", '''emergency_stop() {
  if [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$target" 2>/dev/null || true)" == true ]]; then
    sudo -n docker stop --timeout 10 "$target" >/dev/null
  fi
}
restore() {
  local rc=$?
  rc=${1:-$rc}
''')
    source = replace(source, '''  for name in "$target"; do
    sudo -n docker stop --timeout 10 "$name" >/dev/null 2>&1 || true
  done
''', '''  if ! emergency_stop; then
    printf '%s\\n' 1 >"$r/exit-status.txt"
    exit 1
  fi
''')
    start = source.index('(\n  exec 9>&-\n  deadline=')
    end = source.index('\nstamp old_stop_begin', start)
    source = source[:start] + '''source "$r/gate/research_session_watchdog.sh"
parent_identity=$(awk '{print $22}' "/proc/$$/stat")
(
  trap - EXIT TERM INT
  watch_research_session "$$" "$parent_identity" "$((SECONDS + 1500))" "$r"
) </dev/null >>"$r/watchdog.log" 2>&1 &
watchdog_pid=$!
printf '%s\\n' "$watchdog_pid" >"$r/watchdog-pid"
''' + source[end:]
    if fault_window:
        anchor = "stamp target_health_and_smoke_end\n"
        source = replace(source, anchor, anchor + '''touch "$r/fault-ready"
for attempt in {1..50}; do
  sleep 0.2 9>&-
done
exit 124
''')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--fault-window", action="store_true")
    args = parser.parse_args()
    result = stage(args.source.read_bytes(), args.source.parent, args.run,
                   fault_window=args.fault_window)
    with args.output.open("x") as stream:
        stream.write(result)


if __name__ == "__main__":
    main()
