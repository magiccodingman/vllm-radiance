"""Compare verifier-sized projection batches to a stock one-row oracle."""


def remap_peers(pool, total, size):
    """Keep the focal row, replace every peer, and move the focal to the end."""
    if not 2 <= size <= len(pool):
        raise ValueError("peer panel size must include the focal row and a peer")
    available = (row for row in range(total - 1, -1, -1) if row not in pool)
    peers = []
    for _ in range(size - 1):
        row = next(available, None)
        if row is None:
            raise ValueError("peer panel requires disjoint replacement rows")
        peers.append(row)
    return [*peers, pool[0]]


def screen(x, pool, apply, project, *, reduce=None, graph=False, collective_capture=None, collective_timing=False, peer_control=False):
    from wmma_stock_screen import eq, measure, serial_reference

    if len(pool) != 8 or len(set(pool)) != 8 or any(not 0 <= row < len(x) for row in pool):
        raise ValueError("invalid verifier projection panel rows")
    if collective_capture is not None and (reduce is None or not graph):
        raise ValueError("collective capture requires both reduction and graph replay")
    if collective_timing and collective_capture is None:
        raise ValueError("collective timing requires the supported capture context")
    cells = []
    for size in (4, 8):
        rows = x[pool[:size]]
        serial = serial_reference(apply, rows)
        stock = apply(rows)
        candidate = project(rows)
        restored_order = project(rows.flip(0)).flip(0)
        expected = reduce(serial.clone()) if reduce else None
        cell = {
            "rows": size,
            "source_rows": pool[:size],
            "stock_local_exact": eq(stock, serial),
            "candidate_local_exact": eq(candidate, serial),
            "candidate_reversed_exact": eq(restored_order, serial),
            "candidate_reorder_invariant": eq(restored_order, candidate),
            "timing": {
                "stock": measure(lambda: apply(rows)),
                "candidate": measure(lambda: project(rows)),
                "serial": measure(lambda: serial_reference(apply, rows)),
            },
        }
        if reduce is not None:
            cell["stock_reduced_exact"] = eq(reduce(stock.clone()), expected)
            cell["candidate_reduced_exact"] = eq(reduce(candidate.clone()), expected)
        if peer_control:
            remapped = remap_peers(pool, len(x), size)
            peer_rows = x[remapped]
            peer_serial = serial_reference(apply, peer_rows)
            peer_stock = apply(peer_rows)
            peer_candidate = project(peer_rows)
            cell["changed_peers"] = {
                "source_rows": remapped,
                "serial_focal_exact": eq(peer_serial[-1:], serial[:1]),
                "stock_local_exact": eq(peer_stock, peer_serial),
                "candidate_local_exact": eq(peer_candidate, peer_serial),
                "candidate_focal_exact": eq(peer_candidate[-1:], candidate[:1]),
            }
            if reduce is not None:
                peer_expected = reduce(peer_serial.clone())
                cell["changed_peers"]["candidate_reduced_exact"] = eq(
                    reduce(peer_candidate.clone()), peer_expected)
            if graph:
                cell["changed_peers"]["candidate_graph"] = assess_graph(
                    rows, serial, apply, project, changed=peer_rows)
        if graph:
            cell["candidate_graph"] = assess_graph(rows, serial, apply, project)
        if collective_capture is not None:
            cell["candidate_reduced_graph"] = assess_graph(
                rows, expected, lambda value: reduce(apply(value)), lambda value: reduce(project(value)),
                capture_context=collective_capture,
            )
        if collective_timing and all(cell["candidate_reduced_graph"].values()):
            cell["reduced_graph_timing"] = measure_collective_graphs(
                rows, expected, {"stock": lambda value: reduce(apply(value)),
                                 "candidate": lambda value: reduce(project(value))},
                collective_capture,
            )
        cells.append(cell)
    return cells

def assess_graph(rows, serial, apply, project, *, capture_context=None, changed=None):
    """Exercise the same captured launch with changed then restored operands."""
    import torch

    from wmma_stock_screen import eq, serial_reference

    if torch.cuda.is_current_stream_capturing():
        raise ValueError("verifier projection graph screen requires an eager caller")
    static = rows.clone()
    if changed is None:
        changed = rows.flip(0).contiguous()
    if changed.shape != rows.shape or changed.dtype != rows.dtype or changed.device != rows.device:
        raise ValueError("graph replay control must preserve the operand descriptor")
    changed_oracle = serial_reference(apply, changed)
    if eq(serial, changed_oracle):
        raise ValueError("graph replay negative control needs distinct output")
    changed_eager = project(changed)
    graph, static, output = capture_projection_graph(static, project, capture_context)

    graph.replay()
    initial_exact = eq(output, serial)
    static.copy_(changed)
    graph.replay()
    changed_exact = eq(output, changed_oracle)
    changed_eager_exact = eq(output, changed_eager)
    static.copy_(rows)
    graph.replay()
    return dict(initial_exact=initial_exact, changed_exact=changed_exact,
                changed_eager_exact=changed_eager_exact, restored_exact=eq(output, serial))


def assess_projection_replay_witness(rows, oracle, project, *, changed, changed_oracle):
    """Prove the projection-side recorder executed in each graph replay."""
    import torch

    from wmma_stock_screen import eq

    if (changed.shape != rows.shape or changed.dtype != rows.dtype or changed.device != rows.device
            or changed_oracle.shape != oracle.shape or changed_oracle.dtype != oracle.dtype
            or changed_oracle.device != oracle.device
            or eq(rows, changed) or eq(oracle, changed_oracle)):
        raise ValueError("projection witness requires distinct descriptor-matched controls")
    static = rows.clone()
    operand = torch.empty_like(rows)
    result = torch.empty_like(oracle)
    executions = torch.zeros((), dtype=torch.int32, device=rows.device)

    def observed(value):
        projected = project(value)
        operand.copy_(value)
        result.copy_(projected)
        executions.add_(1)
        return projected

    graph, static, output = capture_projection_graph(static, observed, None)
    checks = {}
    for name, value, expected in (("initial", rows, oracle), ("changed", changed, changed_oracle),
                                  ("restored", rows, oracle)):
        static.copy_(value)
        executions.zero_()
        operand.fill_(float("nan"))
        result.fill_(float("nan"))
        graph.replay()
        checks[name] = dict(executions=int(executions.item()), input_exact=eq(operand, value),
                            recorded_output_exact=eq(result, expected), output_exact=eq(output, expected))
    if any(check["executions"] != 1 or not all(check[key] for key in
           ("input_exact", "recorded_output_exact", "output_exact")) for check in checks.values()):
        raise ValueError(f"projection replay witness disagrees with independent controls: {checks!r}")
    return checks


def capture_projection_graph(static, project, capture_context):
    import torch

    current = torch.cuda.current_stream(static.device)
    warm = torch.cuda.Stream(device=static.device)
    warm.wait_stream(current)
    with torch.cuda.stream(warm):
        for _ in range(3):
            project(static)
    current.wait_stream(warm)
    graph = torch.cuda.CUDAGraph()
    if capture_context is None:
        with torch.cuda.graph(graph):
            output = project(static)
    else:
        with capture_context(device=static.device) as scope:
            with torch.cuda.graph(graph, stream=scope.stream):
                output = project(static)
    return graph, static, output


def measure_collective_graphs(rows, expected, operations, capture_context, *, matched_references=None):
    """Interleave graph replay costs only after both composed paths agree."""
    from wmma_stock_screen import eq, measure

    captured = {name: capture_projection_graph(rows.clone(), operation, capture_context)
                for name, operation in operations.items()}
    references = matched_references if matched_references is not None else dict.fromkeys(operations, expected)
    for name, (graph, _, output) in captured.items():
        graph.replay()
        if not eq(output, references[name]):
            raise ValueError("captured stock or candidate failed the collective timing gate")
    samples = {name: [] for name in operations}
    order = tuple(captured)
    for round_index in range(4):
        for name in (order if round_index % 2 == 0 else order[::-1]):
            graph, _, output = captured[name]
            samples[name].extend(measure(graph.replay))
            if not eq(output, references[name]):
                raise ValueError("collective graph produced inconsistent timed output")
    return samples
