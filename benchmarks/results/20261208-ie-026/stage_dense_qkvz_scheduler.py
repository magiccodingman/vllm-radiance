"""Stage the two read-only worker/scheduler probes against pinned source copies."""
import argparse
from pathlib import Path

from stage_dense_qkvz_peer_admission import stage


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scheduler", "model", "new_scheduler", "new_model"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    stop = "        return scheduler_output\n\n    def _build_kv_connector_meta"
    signal = '''        if total_num_scheduled_tokens and scheduler_output.scheduled_new_reqs:
            from pathlib import Path as _ObserverPath
            from dense_qkvz_scheduler_admission import signal_commit
            signal_commit(_ObserverPath("/radiance-observer"), scheduler_output)
'''
    stage(a.scheduler, a.new_scheduler, stop, signal + stop,
          "7b5133b17505030b2e06d97a2716beef4f3d75a9cc180f78657a78fbe9045078")
    stop = "        full_num_tokens = positions.shape[-1]\n        block_output"
    observe = '''        full_num_tokens = positions.shape[-1]
        if full_num_tokens == 2168:
            from dense_qkvz_scheduler_admission import observe_pack
            observe_pack(positions, input_ids)
        block_output'''
    stage(a.model, a.new_model, stop, observe,
          "09036267ee7e4648256b1a5b8a3fa6a08662746bb2b8e39aceeed8989dd10429")


if __name__ == "__main__":
    main()
