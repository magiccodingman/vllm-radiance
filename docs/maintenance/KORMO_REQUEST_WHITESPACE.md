# Request-scoped XGrammar whitespace

The deployed vLLM 0.34.0 image used by the KORMo laboratory accepts
`structured_outputs.disable_any_whitespace` in request validation. Its
structured-output manager passed the schema and stop IDs to XGrammar without
the request preference. The backend used only the engine-wide setting.

For an otherwise unchanged synthetic browser-action request, the default
matcher accepted all 512 emitted tokens, including the incomplete whitespace
run. The same installed compiler with compact grammar rejected the first
newline. Two live requests supplying that explicit compact grammar completed.
Requests using the accepted but ignored flag still exhausted their output
budget. This identifies a request option forwarding defect. The flexible
grammar mask permitting JSON whitespace is expected.

The overlay forwards the request's opt-in only to XGrammar and preserves the
engine-level choice and the behavior of other constraint types and backends.
It does not change sampling, model weights, caching policy or the stop-token
set. The compiler parameters distinguish compact from flexible matching in a
shared compiler without mutating backend state.

A CPU regression interleaves flexible and compact requests through the
installed manager, then verifies that a global compact setting still applies.
It fails on the unmodified image and passes with the two patched source files
bind-mounted into a network-disabled container using the same image digest
`292fe06d838fe8b5970ba6f834a680baff582cbe4252eddda64326929cc984de`.
No live service or published image was changed. GPU serving qualification
and deployment remain separate from this CPU source-level validation.

## Qualification on a candidate image

Run the installed manager and matcher check inside the candidate image:

```sh
python benchmarks/bin/check_xgrammar_request_whitespace.py
```

Then serve the pinned KORMo FP8-MLP checkpoint from that image on an isolated
loopback port, using TP1, eager execution, and a 4096-token context. Run:

```sh
python benchmarks/bin/check_xgrammar_request_whitespace_live.py --port "$KORMO_TEST_PORT"
```

The live check alternates default and compact requests with the same synthetic
payload. Both compact requests must return the expected Unicode action and
stop normally. The flexible responses are recorded as controls, since a
model can produce compact output even when formatting whitespace is allowed.
The CPU matcher directly verifies which tokens are legal in each mode,
including normal JSON escapes and stop tokens. Both checks are included in
the upgrade and release plans.

This remains an opt-in. Use it for callers that benefit from restricting
formatting whitespace. Check the decoded content against the caller's own
correctness criteria. The pinned XGrammar version has a known
[separator issue](https://github.com/mlc-ai/xgrammar/issues/945), so this
option does not guarantee byte-for-byte minified output.

### Radiance integration evidence

On GPU 0 (R9700, TP1), both request-local compact trials returned the exact
synthetic action and stopped at 32 tokens. Both interleaved default controls
hit the 192-token cap. The image installed the overlay at build time on the
previously qualified v0.34 runtime (image ID
`sha256:7cec095432bdc652bb430c239182f88112a621aa32c14b0a72739d390ddd8b58`).
The installed request matcher and speculative termination checks also passed.
The unmodified runtime failed the new request-local matcher check at the
newline mask assertion. This run qualifies the overlay on GPU 0. The full
Dockerfile rebuild and TP2 release qualification are separate evidence.
