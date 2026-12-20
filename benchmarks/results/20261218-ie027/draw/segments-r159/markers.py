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
    return ordered


def _ie_marks(template, filename, rank):
    import ctypes as c
    import hashlib
    from pathlib import Path
    import re
    raw = Path(filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != "adefccf2dd56fb12151f82405b008c6c3fec580099f8e87270040fa107f5e30c":
        raise ValueError("unexpected capture")
    names = re.findall(rb'label="([0-9]+)\n([^\n]+)', raw)
    marks = [i for i, (_, name) in enumerate(names) if name.startswith(b"ncclDevKernel")][::10]
    if marks != [15,226,431,636,846,1053,1259,1465,1676]:
        raise ValueError("landmarks")
    marks = [15,846,851,852,863,864,867,868,882,884,886,887,1676]
    hip = c.CDLL("libamdhip64.so.7")
    H, S = c.c_void_p, c.c_size_t
    P = c.POINTER(H)
    def fn(name, *args):
        f = getattr(hip, name)
        f.argtypes = args
        f.restype = c.c_int
        return f
    get = fn("hipGraphGetEdges", H, P, P, c.POINTER(S))
    create = fn("hipEventCreate", P)
    add = fn("hipGraphAddEventRecordNode", P, H, P, S, H)
    depend = fn("hipGraphAddDependencies", H, P, P, S)
    query = fn("hipEventQuery", H)
    elapsed = fn("hipEventElapsedTime", c.POINTER(c.c_float), H, H)
    def edges(n):
        a, b, count = (H*n)(), (H*n)(), S(n)
        if get(template, a, b, c.byref(count)) or count.value != n:
            raise ValueError("edge read")
        return list(zip(a,b))
    before = edges(1767)
    ordered = _ie_chain(before)
    if len(ordered) != 1688:
        raise ValueError("node count")
    expected = set(before)
    events = []
    for i in marks:
        e, node = H(), H()
        a, b = H(ordered[i]), H(ordered[i+1])
        if create(c.byref(e)) or add(c.byref(node),template,c.byref(a),1,e) or depend(template,c.byref(node),c.byref(b),1):
            raise RuntimeError("HIP event marker rejected")
        events.append(e)
        expected.update([(a.value,node.value),(node.value,b.value)])
    if set(edges(len(expected))) != expected:
        raise ValueError("unexpected event edges")
    logger.info("IE027 segments rank=%d count=%d",rank,len(events))
    # Thirteen events live for the lifetime of this single-capture worker.
    def read(step):
        if step < 2 or step % 8:
            return
        rc = [query(e) for e in events]
        if any(rc):
            logger.info("IE027 pending rank=%d step=%d codes=%s",rank,step,rc)
            return
        values = []
        for a,b in zip(events,events[1:]):
            ms = c.c_float()
            err = elapsed(c.byref(ms),a,b)
            if err:
                logger.info("IE027 elapsed error=%d",err)
                return
            values.append(round(ms.value,5))
        logger.info("IE027 intervals rank=%d step=%d ms=%s",rank,step,values)
    return read
