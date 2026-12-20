def _ie_chain(edges):
    from collections import defaultdict
    if len(edges) != len(set(edges)) or not edges:
        raise ValueError("empty or duplicate edges")
    nodes = {i for pair in edges for i in pair}
    if None in nodes:
        raise ValueError("null node")
    indegree = dict.fromkeys(nodes, 0)
    children = defaultdict(list)
    for a, b in edges:
        children[a].append(b)
        indegree[b] += 1
    ready = [n for n in nodes if indegree[n] == 0]
    ordered = []
    while ready:
        if len(ready) != 1:
            raise ValueError("nonunique order")
        node = ready.pop()
        ordered.append(node)
        for b in children[node]:
            indegree[b] -= 1
            if not indegree[b]:
                ready.append(b)
    chain = set(zip(ordered, ordered[1:]))
    if len(ordered) != len(nodes) or not chain.issubset(edges):
        raise ValueError("no complete chain")
    return chain, [e for e in edges if e not in chain]


def _ie_reduce(template, filename, dump, rank):
    import ctypes as c
    import hashlib
    from pathlib import Path

    hip = c.CDLL("libamdhip64.so.7")
    handle, size = c.c_void_p, c.c_size_t
    get = hip.hipGraphGetEdges
    remove = hip.hipGraphRemoveDependencies
    args = [handle, c.POINTER(handle), c.POINTER(handle)]
    get.argtypes = args + [c.POINTER(size)]
    remove.argtypes = args + [size]
    get.restype = remove.restype = c.c_int

    def read_edges(expected):
        count = size()
        if get(template, None, None, c.byref(count)) or count.value != expected:
            raise ValueError("unexpected edge count")
        a, b = (handle * expected)(), (handle * expected)()
        if get(template, a, b, c.byref(count)) or count.value != expected:
            raise ValueError("edge read failed")
        return list(zip(a, b))

    path = Path(filename)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "adefccf2dd56fb12151f82405b008c6c3fec580099f8e87270040fa107f5e30c":
        raise ValueError("unrecognized N4 template")
    chain, extra = _ie_chain(read_edges(1767))
    if len(chain) != 1687 or len(extra) != 80:
        raise ValueError("invalid chain")
    a, b = [(handle * 80)(*col) for col in zip(*extra)]
    if remove(template, a, b, 80) or set(read_edges(1687)) != chain:
        raise ValueError("chain verification failed")
    if dump(template, filename.encode(), 4):
        raise ValueError("export failure")
    after = path.read_bytes()
    def nodes(data):
        return [line for line in data.splitlines() if b'" -> "' not in line]
    if nodes(raw) != nodes(after):
        raise ValueError("node descriptions changed")
    logger.info("IE027 chain verified rank=%d edges=1687", rank)
