"""Aggregate monotonic supervisor stamps. Failed starts remain separate."""
import json
import sys

def summarize(lines):
    stamps = {}
    for line in lines:
        t, label = line.split()
        assert label not in stamps
        stamps[label] = float(t)
    times = list(stamps.values())
    assert times == sorted(times)
    wall = stamps["restore_end"] - stamps["old_stop_begin"]
    restore = stamps["restore_end"] - stamps["restore_begin"]
    starts = {k[:-6]: round(stamps.get(k[:-6]+"-ready", stamps["restore_begin"]) - t, 2)
              for k,t in stamps.items() if k.endswith("-start")}
    panels = {k[:-6]: round(stamps[k[:-6]+"-end"] - t, 2)
              for k,t in stamps.items() if k.endswith("-panel")}
    remaining = wall - restore - sum(starts.values()) - sum(panels.values())
    assert remaining >= 0
    return dict(wall=round(wall,2), start=sum(starts.values()), restore=round(restore,2),
                panel=round(sum(panels.values()),2), transitions=round(remaining,2),
                starts=starts, panels=panels, stamps=stamps)

if __name__ == "__main__":
    sessions = {}
    for line in sys.stdin:
        if line.startswith("R"):
            tag, path = line.split()
            sessions[tag] = dict(path=path, lines=[])
        else:
            sessions[tag]["lines"].append(line)
    for row in sessions.values():
        row.update(summarize(row.pop("lines")))
    def total(tags):
        return {k:round(sum(sessions["R"+str(i)][k] for i in tags),2)
                for k in ("wall","start","restore","panel","transitions")}
    print(json.dumps(dict(seconds=sessions,baseline=total(range(133,137)),
                          separate=total([135,136]),grouped=total([138])),indent=2))
