"""Exercise bounded ROCTx capture for graph launches on both R9700s."""

import ctypes
import json

import torch


def main():
    if torch.cuda.device_count() != 2:
        raise ValueError("expected exactly two visible devices")
    api = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    for name in ("roctxProfilerResume", "roctxProfilerPause"):
        function = getattr(api, name)
        function.argtypes = (ctypes.c_uint64,)
        function.restype = ctypes.c_int
    api.roctxRangePushA.argtypes = (ctypes.c_char_p,)
    api.roctxRangePushA.restype = ctypes.c_int
    api.roctxRangePop.argtypes = ()
    api.roctxRangePop.restype = ctypes.c_int

    results = []
    for rank in (0, 1):
        with torch.cuda.device(rank):
            device = torch.device(f"cuda:{rank}")
            if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1201":
                raise ValueError("unexpected device")
            values = torch.ones(4096, device=device)
            intermediate = torch.empty_like(values)
            output = torch.empty_like(values)
            main_stream = torch.cuda.current_stream(device)
            capture_stream = torch.cuda.Stream(device=device)
            capture_stream.wait_stream(main_stream)

            def launch():
                torch.mul(values, 2, out=intermediate)
                torch.add(intermediate, 3, out=output)

            with torch.cuda.stream(capture_stream):
                launch()
            main_stream.wait_stream(capture_stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                launch()
            graph.replay()
            torch.cuda.synchronize(device)
            if not torch.all(output == 5).item():
                raise ValueError("untraced graph failed")

            values.fill_(4)
            torch.cuda.synchronize(device)
            if api.roctxProfilerResume(0) != 0:
                raise RuntimeError("could not resume selected-region tracing")
            try:
                api.roctxRangePushA(f"a12-rank-{rank}-two-kernels".encode())
                try:
                    for _ in range(3):
                        graph.replay()
                    torch.cuda.synchronize(device)
                finally:
                    api.roctxRangePop()
            finally:
                if api.roctxProfilerPause(0) != 0:
                    raise RuntimeError("could not pause selected-region tracing")
            if not torch.all(output == 11).item():
                raise ValueError("traced graph failed")
            values.fill_(1)
            graph.replay()
            if not torch.all(output == 5).item():
                raise ValueError("untraced restore failed")
            results.append(dict(rank=rank, traced_graph_launches=3, expected_kernels_per_graph=2,
                                off_on_off_outputs_exact=True))
    print(json.dumps(results))


if __name__ == "__main__":
    main()
