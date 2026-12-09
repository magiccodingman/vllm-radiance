"""Make a length-preserving held-out prompt for the cached QSA witness."""


def transform(prefix, replacement, *, cached_tokens, focal_position, offset):
    """Replace uncached prompt material before the focal row, preserving geometry."""
    prefix = tuple(prefix)
    replacement = tuple(replacement)
    stop = offset + len(replacement)
    if (not replacement or not 0 <= cached_tokens <= offset < stop <= focal_position < len(prefix)
            or any(type(token) is not int or token < 0 for token in replacement)
            or prefix[offset:stop] == replacement):
        raise ValueError("held-out history must change uncached input before the focal row")
    return prefix[:offset] + replacement + prefix[stop:]
