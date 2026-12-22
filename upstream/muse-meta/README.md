# Meta Muse Glimmer 1.5 on gfx1201

Isolated research for the two official 30B checkpoints. No plugin is installed
by default. The adapter reuses vLLM 0.35 text Muse, TP and attention. It
preserves 16-element ModelOpt FP4 block scales and fractional INT4 offsets.
Shared vocabulary input and the output projection expand to BF16.
The initial weight-only reference uses BF16 activations and KV. It differs
from both original training recipes. Treat the separate MXFP4 W4A8 route as
lossy and experimental.

Use the original model directories read-only. Keep derived assistants and
runtime configurations separate. Keep the GPU lease, health and restoration
checks in the host launch workflow. Standalone IQ8R results and this plugin
use different backends.

## Reproduce an isolated lane

1. From this directory run `python3.11 acquire.py /path/to/models`. The
   manifest pins all four publisher revisions and checks sizes, Git object
   IDs and LFS SHA-256 values, including files already present. Check
   available space first. Keep publisher licenses with the artifacts.
2. Run `python prepare.py /path/to/models/Muse-Glimmer-1.5-30B-INT4-a40eef96 /scratch/INT4`.
   In the pinned vLLM image run `python draft.py /path/to/assistant /scratch/df-INT4`
   for a fresh directory using the matching assistant in pins.json.
   Expansion needs CPU and memory only. Substitute NVFP4 and its revision
   where appropriate. Run `python check_reference.py` in the same image.
3. `python recipe.py zYJmweNa a0` prints the INT4 width-three experiment.
   Select another vLLM session suffix and lane from the receipts for other
   measurements. Check exact image identity, device ownership and available
   host and device memory before starting. Use the printed environment and
   argv with the read-only mounts, isolated writable JIT cache and the
   experiment's ROCm devices. Map port 8000 to loopback 18746 only, with
   four CPU cores and 36 GiB host memory. Retain the host coordinator's
   exclusive lease, watchdog and endpoint restoration. The plugin metadata
   is local to the experiment. Do not install it into a shared environment.
4. In a fresh client directory copy the named probe and prefix.json.
   For the short panel leave waves.json absent. For streaming and extended
   panels copy sanity.json and use the exported waves as waves.json.
   Run `python probe.py . > rows.jsonl` or `python traffic.py . > rows.jsonl`
   with httpx installed. Traffic requires vLLM token ID streaming, usage
   and metrics. For standalone IQ8R use the recorded YAML, matching RAD2
   and standalone image and the nonstreaming probe. A warm-up is included.
   sanity.py regenerates the small panel with the INT4 tokenizer.json.

The adapter intentionally has no public text endpoint or automatic profile
match. Inputs are token IDs and the harness uses greedy completion. Do not
treat a successful smoke prompt as numerical or task qualification.

## Standalone Efficient IQR comparison

See [Efficient Muse](../../docs/diagnostics/MUSE_EFFICIENT.md) for the
separate !118 plugin requirements, checksums, launch settings and observed
trade-offs. This comparison shares only the test client and fixtures
with the vLLM experiments. Use review.py to check both result sets.
