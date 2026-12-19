"""Restore the native Qwen4 generation prefix for a single raw completion."""


def assistant_body_ids(prompt_ids, generated_ids, *, opener, closer):
    """Return a new token list for parse_assistant_response_ids.

    The native template ends at the opener for adaptive thinking or the
    closer when thinking is disabled. Never infer a boundary from decoded
    text. An unfinished thinking block must reach the parser as such.
    """
    if not isinstance(prompt_ids, (list, tuple)) or not prompt_ids:
        raise ValueError("Expected one nonempty tokenized prompt")
    if isinstance(prompt_ids[0], (list, tuple)):
        if len(prompt_ids) != 1:
            raise ValueError("Select the matching prompt before parsing a batch")
        prompt_ids = prompt_ids[0]
    if not prompt_ids or not all(type(i) is int for i in prompt_ids):
        raise ValueError("Invalid prompt token shape")
    ids = list(generated_ids)
    if not all(type(i) is int for i in ids):
        raise ValueError("Expected flat completion IDs")
    if type(opener) is not int or type(closer) is not int or opener == closer:
        raise ValueError("Expected distinct thinking control IDs")
    if ids[:1] == [opener]:
        return ids
    if prompt_ids[-1] == opener:
        return [opener, *ids]
    if prompt_ids[-1] != closer and closer in ids:
        return [opener, *ids]
    return ids


def parse_completion(prompt_ids, choice, *, tokenizer, protocol):
    """Parse one /completions choice without treating reasoning as an answer.

    Return None only for a length cutoff inside an unfinished thinking
    block. Propagate other protocol errors to the caller.
    """
    opener, = tokenizer.tokenize_segment("<think>", allow_special=True)
    closer, = tokenizer.tokenize_segment("</think>", allow_special=True)
    body = assistant_body_ids(prompt_ids, choice["token_ids"], opener=opener, closer=closer)
    if choice["finish_reason"] == "length" and body[:1] == [opener] and closer not in body:
        return None
    return protocol.parse_assistant_response_ids(body, tokenizer)
