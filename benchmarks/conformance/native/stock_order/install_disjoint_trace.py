"""Select two separated diagnostic rows while retaining a one-row-per-forward guard."""
from pathlib import Path
import sys

from install_expanded_window import patch


def install(root):
    patch(root / "expanded_window.py", (
        ("    lower, upper = json.loads(path.read_text())",
         """    plan = json.loads(path.read_text())
    if isinstance(plan, dict):
        positions = plan.get("positions")
        if (not isinstance(positions, list) or len(positions) != 2
                or any(type(pos) is not int for pos in positions)
                or not 0 <= positions[0] < positions[1] <= positions[0] + 32):
            raise ValueError("invalid disjoint diagnostic trace positions")
        return tuple(positions)
    lower, upper = plan"""),
        ("def enabled():", """def disjoint_positions():
    path = ROOT / "ie023-window.json"
    if not path.is_file() or not isinstance(json.loads(path.read_text()), dict):
        return None
    return window()


def enabled():"""),
    ))
    patch(root / "experimental_hc.py", (
        ("            candidates = [i for i in ((pos >= lower) & (pos <= upper)).nonzero().flatten().tolist()",
         """            from expanded_window import disjoint_positions
            explicit = disjoint_positions()
            selected = (pos >= lower) & (pos <= upper) if explicit is None else (pos == explicit[0]) | (pos == explicit[1])
            candidates = [i for i in selected.nonzero().flatten().tolist()"""),
    ))


if __name__ == "__main__":
    install(Path(sys.argv[1]))
