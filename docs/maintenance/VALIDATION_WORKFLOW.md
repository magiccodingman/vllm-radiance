# From a tuning result to a tested deployment

Start with the [engine and artifact](../getting-started.md), [optimization decision](../performance/OPTIMIZATION_PLAYBOOK.md) and [campaign record](../performance/CAMPAIGN_TEMPLATE.md). Keep separate results for source checks, installed execution, numerical agreement, serving and rollback. Mark missing observations **untested**. A green MR establishes only the checks its pipeline ran.

## Select the smallest relevant checks

Run from the repository root with the Python environment in [CI](../../.gitlab-ci.yml). Registered subprocesses may also require `python` on PATH. Supply the actual target commit as BASE_SHA. A shallow checkout may need the target and merge base fetched first.

```sh
python3 tools/radiance.py test changed --base "${BASE_SHA:?set the target SHA}" --dry-run
python3 tools/validate_control_plane.py
python3 tools/radiance.py test pr
python3 upstream/vllm-qwen4-engram/release/test_package.py
python3 tools/radiance.py test conformance --dry-run
python3 tools/radiance.py qualify upgrade
python3 tools/radiance.py qualify release
```

Read the [test registry](../../.radiance/tests.yaml) and [testing policy](TESTING_POLICY.md). Inspect the selected paths and add affected areas that the diff misses, especially for external plugins or hardware. Omit `--dry-run` on a test command to execute automatic entries. Qualification commands print plans. Adding `--run-auto` runs the automatic CPU subset only. Preserve mandatory image, GPU and maintenance-window gates.

| Change | First useful check | Before claiming the result |
|---|---|---|
| Profile, resolver or launch flags | Render the actual config, compare with the control and reject unsupported combinations | Capture effective settings, memory layout, active devices and actual dispatch at runtime |
| Kernel, packing, quantization or TP | Synthetic fixture and independent arithmetic reference on checkpoint slices | Verify installed code, rank-local inputs, scales, outputs, reductions, graph replay and held-out serving |
| Draft, scheduler or cache | Preserve one failing history and replay with and without the feature | Match real peer order, row ownership, restored state and multi-turn requests |
| Image or deployment | Validate packaging, mounts and configuration | Run isolated application checks, relevant registered benchmarks and rollback rehearsal |

## Reuse the numerical harness

Search [known issues](../known-issues/README.md) and the [diagnostic index](../diagnostics/README.md) first. Use the maintained [conformance package](../../benchmarks/conformance/README.md) for applicable histories, comparison and failure capture. The archived [D7 adapters](../../benchmarks/d7-repair/README.md) depend on vLLM 0.28. Check source fingerprints before adapting a hook. For another engine reuse exported evidence formats where compatible and document any missing observability.

1. Freeze tokenizer, template, prompt IDs, answer prefix, generation settings, cache precision, graph mode and model identity. Repeat greedy target-only solo first. Repeat the same mixed submission, reverse order and change peers independently. Capture actual internal shapes and sequence ownership. Separate repeatability from batch sensitivity.
2. Enable speculation with identical history. Record verification rows, accepted positions, rejection and rollback. Compare eager and graph modes independently. Include sampled and tool cases when affected. Use the applicable [numerical contract](../numerical-assurance/NUMERICAL_CONTRACTS.md). Different checkpoints may need distribution metrics such as KL with direction and aggregation specified. These cannot waive same-target parity.
3. At first disagreement force the common prefix, record candidate logits, top-two margin, position and state. Verify probe-off and no-op controls against original execution. Stop interpreting a trace if the observer changes the failure. Compare operands before attributing a difference to a kernel. Follow the [investigation guide](../numerical-assurance/INVESTIGATION_PLAYBOOK.md).
4. For cache changes compare cold, warm, evicted and restored continuation. Include recurrent and convolution state where present. Use stale or wrong-position controls. For adapters check rank, scaling, coverage, off/on/off/reload and simultaneous base and adapted requests. Compare adapter-induced logit changes against the reference.
5. For compatible benchmark run directories use the registered comparison below. Preserve raw failures, a minimal sanitized reproducer and an appropriate [regression tier](../numerical-assurance/REGRESSION_SUITE.md). Keep private prompts, model files and adapter weights outside Git.

```sh
python3 benchmarks/bin/verify_outputs.py "$BASE_RUN" "$CANDIDATE_RUN" --output "$OUTPUT_JSON"
```

## Exercise the candidate privately

Confirm availability with the resource owner and acquire the site lease. Record device identity, free memory, storage, competing workloads and the prior service state. Reserve an isolated port, mounts, scratch and logs. Pin image digest, plugins, source and effective configuration. Never borrow a live endpoint for an experiment.

* **vLLM** — Check [Compose](../../docker-compose.yml) with `docker compose -f docker-compose.yml config -q` after supplying the intended environment. Inspect resolved device visibility, bind address, model paths and overrides privately. Limit network exposure before launch. Check the installed stack against [pins](../../.radiance/stack.yaml) and [overlays](../../.radiance/patches.yaml).
* **Standalone** — Use the model-specific RAD2 launcher and plugin set in [getting started](../getting-started.md). Verify loaded architecture, target, draft, KV type and TP partition from logs. A vLLM image check cannot validate a separate binary.
* **Orchestrated deployments** — Compare the rendered site manifest with the tested launch including image digest, resources, device placement, arguments, probes and volume paths. Test readiness and request routing through the isolated service. Record mismatches before promotion.

On an already running private candidate, set BASE_URL to its origin without a trailing slash and MODEL to the served alias. This example assumes a local unauthenticated OpenAI-compatible completions endpoint. Use the deployment's authorized client and supported routes otherwise.

```sh
curl -fsS "$BASE_URL/health"
curl -fsS "$BASE_URL/v1/models"
curl -fsS "$BASE_URL/v1/completions" -H 'Content-Type: application/json' \
  -d "$(python3 -c 'import json,sys; print(json.dumps(dict(model=sys.argv[1],prompt="Count from one to three.",temperature=0,max_tokens=32)))' "$MODEL")"
```

Check content and finish reason. Exercise chat, streamed completion, cancellation, reasoning boundaries, tool arguments and schema validation where supported. Confirm a subsequent request succeeds. Select relevant registered gates such as `r9700-tp2-smoke`, `gdn-prefix-resume-live`, `capacity-qualification` and `betterbench-standard` only on matching setups. For another GPU document the equivalent checks and outstanding coverage. Measure active versus queued work, tail latency, output throughput, memory and errors under sustained load.

## Close the run

Stop only owned test processes. Restore any authorized temporary changes and verify the prior image, settings, health and real inference if a service was present. Verify GPU processes and lease release. Attach sanitized results, rollback instructions and unresolved gates to the MR. Follow [release policy](RELEASE_POLICY.md) for default changes. Merging to main does not publish the release image or authorize deployment. Check [release CI](../../.gitlab-ci.yml) separately from the [Qwen4 package](../../upstream/vllm-qwen4-engram/release/).
