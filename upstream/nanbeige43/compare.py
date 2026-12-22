def mismatches(a, b):
    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        if left == right:
            continue
        pos = next(
            (j for j, (x, y) in enumerate(zip(left, right)) if x != y),
            min(len(left), len(right)),
        )
        yield dict(
            prompt=i, position=pos, left=left[pos : pos + 1], right=right[pos : pos + 1]
        )
