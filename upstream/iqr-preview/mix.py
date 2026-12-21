"""Short, disjoint agent jobs. No prompt in this set is a placement training input."""

JOBS = (
    "Implement a .NET 9 background sync queue with bounded outstanding tasks and graceful cancellation. Include tests.",
    "Design SQL Server tables and an index for retrieving a user's 50 latest unread notifications. Include the SQL query.",
    "A Kubernetes deployment has a readiness probe that fails for 90 seconds on startup. Explain your investigation and propose a YAML fix.",
    "Translate a mutable C# price calculator to pure F# and demonstrate safe decimal rounding with examples.",
    "Design a nested JSON schema for bug triage, including nullable reproduction steps and strict enums. Give a valid example.",
    "A cache keyed only by customer ID returns the wrong currency. Draft a debugging and regression test plan.",
    "Write Python code to merge sorted CSV logs without loading entire files. Handle timestamps and duplicates.",
    "Explain why batching independent tool calls can change completion order. Implement an ordered asynchronous iterator in TypeScript.",
    "Implement a C# source generator to detect missing documentation on public DTO properties. Give a minimal analyzer and tests.",
    "Design a query that finds gaps in monotonically increasing invoice numbers per tenant in SQLite. Give test data.",
    "A GitLab CI pipeline spends 70 percent of build time restoring packages. Propose three measurable improvements and a sample job.",
    "Create a Rust iterator that streams a large JSON array with backpressure. Explain the error path.",
    "Rewrite a React form to avoid resubmitting after validation fails, with a test covering a double click.",
    "A distributed actor is receiving duplicate messages after reconnect. Write deduplication pseudocode with bounded retention.",
    "Use the .NET memory profiler to investigate a large object heap spike after image thumbnails are generated. Explain your hypotheses.",
    "Generate table-driven tests for a Go HTTP client that follows pagination cursors, retries transient errors and cancels on timeout.",
    "Review a service that mixes local and UTC timestamps in a monthly report. Provide a migration plan and DST tests.",
    "Write a C# parser for a pipe-separated list of quoted values and include property-based tests.",
    "Design idempotent file imports with checksums and atomic rename. Describe interrupted recovery.",
    "Compare a min heap and a bucket queue for a discrete event simulator. Implement the faster choice for bounded timestamps.",
    "Implement an LRU cache in Java with weighted entries. Include eviction and replacement tests.",
    "Design a dashboard that distinguishes queued tasks from tasks actually processing. Supply example metric queries.",
    "Write a Dockerfile for an ASP.NET application with precompiled Razor views, separate restore layers and a non-root runtime.",
    "Debug inconsistent totals across a batched GraphQL resolver. Show a reproducible test and a fix.",
)


def panel(llm, metrics, delta, reads, slots):
    from workload import serve

    for i, n in enumerate((4, 8, 16, 16, slots) if slots > 16 else (4, 8, 16, 16)):
        requests = [[{"role": "user", "content": job}] for job in JOBS[:n]]
        serve(llm, metrics, delta, reads, f"agent-{i}-c{n}", requests, 256)
