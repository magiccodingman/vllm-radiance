# Stage 2E · Qwen4 IQ5R expert placement on one R9700

Workstation GPU 1 only, PCI 0000:18:00.0. Keep the [Stage 2D
candidate](../20261220-helper-stage2d/global.json) intact. All launcher
arguments here follow `bash upstream/iqr-preview/run-tp1.sh` with its
[existing mounts](../../../upstream/iqr-preview/README.md). Experimental
performance screens only. No change to production or MXFP4.

## Placement choices

StillDeadcode main matched [127f1647](https://codeberg.org/StillDeadcode/radiance/src/commit/127f164786e107d2c93c7021d9711db1c06a4a43/core/place)
at kickoff. Its heat policy scores prior routing and migrates experts.
Its mover uses mapped pinned memory, device slabs, and optionally
direct disk reads into staging buffers. The CPU tail targets rotated
INT8. This TP1 IQ5R experiment keeps computation on the GPU.

The IQ5R bridge owns packed weight and scale tensors outside the
module's named parameters. The v0.35 whole-parameter offloader cannot
select them by name. Reuse its mapped accelerator view primitive.
Other leads reviewed at kickoff are open proposals, without adoption:

| vLLM PR | Head | Relevance |
| --- | --- | --- |
| [57943](https://github.com/vllm-project/vllm/pull/57943) | 68bb3c0919aa4cfff76945b53e9033e712397e7b | Host bank primitives. Our ABI already indexes row pointers by parity. |
| [37190](https://github.com/vllm-project/vllm/pull/37190) | c66868c8c12f10fa931e108c3a8128ccddfdcdbb | Frequency and recency cache. Compare against static before adding migration. |
| [49321](https://github.com/vllm-project/vllm/pull/49321) | f0722a2be8a28d73a7cd1a2a2ae00ebbfd505caf | Draft RDNA3 W4A16 gather uses different packed weights. |
| [66374](https://github.com/vllm-project/vllm/pull/66374) | df971011b7ff74e05c17313e7e1bf9862c80ec36 | Draft XPU staged prefetch. Prefill overlap is relevant, hardware results do not transfer. |

## Calibration and held-out controls

At 7981f51f run `trace-ceiling`. [Request records](trace.rows).
For each layer record the actual top-eight IDs for each small
forward (up to 32 rows, including graph padding and speculative
verification). Count larger forwards separately. These are executed
kernel inputs, including discarded drafts. Do not interpret them as
the final generated sequence. Regenerate the frozen order with
`python3 upstream/iqr-preview/heat.py /mnt/world7/Scratch/radiance-helper-v035-01/tp1/stage2e benchmarks/results/20261220-helper-stage2e`.
Only the first four tenant coding waves C1/C2/C4/C8 contribute to
[placement](plan.json). Reserve the solo coding, review and mixed
four-agent tasks for evaluation. All 32 protected BF16 experts stay
on device. Scale tensors also stay on device. Both packed projections
total 1,967,104 bytes per expert.

[Trace replay](heat.rows) estimates bytes by charging one full pair
per distinct cold activation per step plus one pair per simulated
promotion. This global simulation uses 0.97 decay, a one-point
hysteresis and 0/8/32 moves. It excludes prefill from miss counts.
It measures neither actual PCIe traffic nor attainable speed.
At 2,048 hosted experts the training C8 wave estimates 14.0 MiB
per step, held-out C4 estimates 212.0 MiB. The latter falls to
97.2 MiB with up to 32 simulated moves. This motivates a bounded
graph-compatible mover. The device implementation limits migration
to a single swap per layer and adds 32 pinned backup rows per
participating layer. Fixed rows remain untouched.

At 7a93a7e9 run `tier-check`. [Layer 22 controls](pilot.rows)
compare resident and host-mapped graphs at 4, 32 and 256 rows with
hot, mixed, protected, cold and restored routes. No differences.
At M256 the random mixed operation took 9.63 ms vs 1.25 ms resident.
Dense prefill warrants a separate transfer path if this cost persists.
