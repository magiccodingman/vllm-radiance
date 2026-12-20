import re
from pathlib import Path
from chain import _ie_chain
s = Path("../ie027-topology-sGYPWCcc/first/ie027-0-4.dot").read_text()
edges = [(int(a),int(b)) for a,b in re.findall(r'node_(\d+)" -> "graph_\d+_node_(\d+)',s)]
chain, extra = _ie_chain(edges[::-1])
assert len(chain)==1687 and len(extra)==80 and all(b==a+1 for a,b in chain)
for e in [[],[(1,2),(2,1)],[(1,2),(1,3)],[(1,2),(1,2)],[(None,1)],[(1,2),(3,4)]]:
    try:
        _ie_chain(e)
    except ValueError:
        continue
    raise AssertionError(e)
print("chain and 6 negative controls passed")
