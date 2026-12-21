"""Register the local preview format in both server and spawned worker."""

import iqr_loader  # noqa: F401

if __name__ == "__main__":
    from vllm.entrypoints.launchers.api_server.entry import main

    main()
