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
