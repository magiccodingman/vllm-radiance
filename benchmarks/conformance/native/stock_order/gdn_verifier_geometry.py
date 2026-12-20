"""Compare small GDN projection batches against the authenticated stock M1 route."""


def screen(x, focal, weight, apply, project, *, graph=False, collective_graph=False, collective_timing=False):
    import torch
    from vllm.distributed import tensor_model_parallel_all_reduce

    if (tuple(x.shape) != (1418, 2048) or tuple(weight.shape) != (2048, 2048)
            or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or not x.is_contiguous() or not weight.is_contiguous()
            or not 0 <= focal < len(x)):
        raise ValueError("unexpected GDN verifier-geometry operand descriptor")

    from verifier_projection_panel import screen as screen_panel

    pool = [focal, *(row for row in (19, 511, 1000, 1100, 1200, 1300, 1417) if row != focal)]
    if len(pool) < 8:
        pool.append(0)
    collective_capture = None
    if collective_graph:
        from vllm.distributed.parallel_state import graph_capture

        collective_capture = graph_capture
    return screen_panel(x, pool, apply, lambda rows: project(rows, weight),
                        reduce=tensor_model_parallel_all_reduce, graph=graph,
                        collective_capture=collective_capture, collective_timing=collective_timing,
                        peer_control=True)
