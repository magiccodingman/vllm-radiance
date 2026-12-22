# Radiance documentation

**Engineering workflow** · [Tune a new GPU or model](performance/OPTIMIZATION_PLAYBOOK.md) · [Compare model families](performance/TRANSFER_MATRIX.md) · [Record a campaign](performance/CAMPAIGN_TEMPLATE.md) · [Check correctness and deployment](maintenance/VALIDATION_WORKFLOW.md)

Use the [stack pins](../.radiance/stack.yaml) and [profile registry](../performance/registry.yaml) for source and selection. Dated reports preserve the versions, failures and recommendations measured at the time. Confirm the running image separately.

[First run and engine selection](getting-started.md) · Start here for vLLM, standalone Radiance, or a benchmark reproduction.

[Archived merge requests](research/MR_ARCHIVE.md) · Research decisions, recovered checks and original revisions.

[Performance profiles and tuning](../performance/README.md) · Resolve measured settings, inspect limits and register a new model.

Start with the [numerical assurance guide](numerical-assurance/README.md) for reference contracts, diagnostic workflow and model qualification.
| Start here | Use it for |
| --- | --- |
| [Repository README](../README.md) | Installation and supported runtime options |
| [Compose capacity](COMPOSE_CAPACITY.md) | Deployment sizing |
| [Maintenance architecture](maintenance/ARCHITECTURE.md) | Package boundaries and downstream ownership |
| [Testing policy](maintenance/TESTING_POLICY.md) | CPU, hardware and release gates |
| [Numerical diagnostics](diagnostics/README.md) | Existing replay tools, known failure mechanisms and evidence |
| [Qwen4 MXFP4 RC1](numerical-assurance/IE027_RC1.md) | AI Deploy candidate, caller constraints and supervised rollback plan |
| [Qwen4 qualification](maintenance/QWEN4_QUALIFICATION.md) | Qwen4 qualification evidence and limits |
| [Historical research](research/README.md) | Prior campaigns and experimental results |
