def make(t):
    enc = lambda s: t.encode(s, add_special_tokens=False).ids
    tasks = [
        "What is 17 times 19? Reply with digits only.",
        "Return only the French word for blue.",
        "What is the capital of Japan? One word only.",
        "Complete this sequence with just one number: 2, 4, 8, 16,",
        "Write a Python function returning the sum of squares. Include a test.",
        "Give the JSON object with key ok and boolean value true. No markdown.",
        "Give a short comparison of a queue and a stack.",
        "Explain in two sentences why ice floats.",
    ]
    return [
        enc(
            "<|im_start|>user\n"
            + s
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        for s in tasks
    ]
