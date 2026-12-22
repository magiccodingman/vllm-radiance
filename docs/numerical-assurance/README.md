# Radiance numerical assurance

Use the [validation workflow](../maintenance/VALIDATION_WORKFLOW.md) to select source checks, reproduce numerical differences and test a private deployment through rollback.

Use this guide when a model upgrade, dispatch change, or serving schedule
alters numerical behavior. The unit of qualification is an operation
descriptor bound to the installed stack, hardware, checkpoint and observed
dispatch. One architecture can contain several independently qualified paths.

| Start here | Use |
| --- | --- |
| [Investigation playbook](INVESTIGATION_PLAYBOOK.md) | Preserve the failure, find the first differing boundary, and test a minimal cause. |
| [Numerical contracts](NUMERICAL_CONTRACTS.md) | Choose the reference and document admission, rejection and adoption boundaries. |
| [Operation coverage](OPERATION_COVERAGE.md) | Check which descriptors have an independent reference and which serving combinations remain open. |
| [Qualification matrix](MODEL_QUALIFICATION.md) | Select model, hardware, execution mode, memory policy and evidence gates. |
| [Qwen4 DFlash2 correction inventory](IE026_A08_INTEGRATION.md) | Check installed, active and grouped-verifier correction coverage. |
| [IE-027 RC1](IE027_RC1.md) | Check Qwen4 integrated results and remaining limits before reusing earlier research. |
| [IE-026 successor evidence](IE026_SUCCESSOR.md) | Inspect the measured scope and source revisions for the earlier IE-026 investigation. |
| [Dense layer-2 QKVZ replay](../../benchmarks/results/20261208-ie-026/DENSE_LAYER2_QKVZ_REPLAY.md) | Authenticate a captured operand, peer history and native frame before comparing outputs. |
| [IE-026 review ledger](IE026_REVIEW_LEDGER.md) | Track verified workstream evidence and open review gates. |
| [New model and hardware onboarding](FUTURE_ARCHITECTURES.md) | Decide which prior contracts can transfer and what fresh regression evidence is required. |
| [Diagnostic harness](DIAGNOSTIC_HARNESS.md) | Locate shared contracts, native workers and matched serving reproduction commands. |
| [Resident research operating guide](IE026_A15_RESIDENT.md) | Submit sealed interactive brackets, validate cache identity, and restore the original endpoint. |
| [Lifecycle qualification and recovery](IE026_A14_LIFECYCLE.md) | Review measured grouping, fault recovery, artifact invalidation, and compatibility boundaries. |
| [Harness and regression entry points](../diagnostics/README.md) | Reuse historical tools, authenticated frames and existing conformance tests. |
| [Regression suite](REGRESSION_SUITE.md) | Select CPU, installed-image, native and release gates for the changed stack. |
| [Failure families](FAILURE_FAMILIES.md) | Check recorded triggers and applicability before instrumenting a new candidate. |
| [Case studies](CASE_STUDIES.md) | Follow historical and current failures from the first differing boundary to a causal test. |
| [IE-025 receipt ledger](../../benchmarks/results/20261207-ie-025/README.md) | Inspect operation coverage and passing and failing controls. |
| [Performance catalog](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md) | Compare measured cost, numerical contract and scope before choosing an optimization. |
| [Paused Phase II backlog](../maintenance/QWEN4_PHASE_II_BACKLOG.md) | Track capacity, host/NVMe KV and operating-profile work separately. |

The [IE-026 staged plan](MODEL_QUALIFICATION.md#ie-026-order-of-work)
starts from draft !102 at `6fae4632448e2865c164b8ccc9f62257cc7af49f`,
with successful GitLab pipeline
[17341](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/pipelines/17341).

See the [MHM-005 transfer matrix](MHM005_TRANSFER.md) for prepared arithmetic,
certificate custody, and remaining integration checks.

See [MHM research preservation](MHM_RESEARCH_PRESERVATION.md) for the pinned corpus, manifest and reproduction entry points.
