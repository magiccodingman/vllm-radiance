"""Add bounded logits taps to the exact target model and installed processor."""

import argparse
from pathlib import Path

from stage_qwen4_gdn29 import stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("processor", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    model = "        return self.logits_processor(self.lm_head, hidden_states)\n"
    processor = "        if skip_gather:\n            return logits\n"
    sources = {
        "qwen4-model.py": stage(args.model,
            "957069f45f7da6f8f41c9bf7a16c617cfd0171b71c4470965effc8e64eeb431c", (
                (model,
                 "        from vllm.v1.worker.gpu.radiance_grouped_observer import trace_target_logits\n"
                 "        return trace_target_logits(self.logits_processor, self.lm_head, hidden_states)\n", 1),
            )),
        "logits_processor.py": stage(args.processor,
            "4bc7741ec90326792f47841c06f476b9d786301cd5cf85aa5ef8f5bc1ade65bc", (
                (processor,
                 "        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_local_target_logits\n"
                 "        logits = observe_local_target_logits(hidden_states, logits, lm_head.weight)\n" + processor, 1),
            )),
    }
    for name, code in sources.items():
        with (args.output_dir / name).open("x") as handle:
            handle.write(code)


if __name__ == "__main__":
    main()
