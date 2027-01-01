import torch


def bound():
    assert torch.cuda.device_count() == 1 and torch.version.hip
    free, total = torch.cuda.mem_get_info()
    assert free > 20 * 1024**3
    torch.cuda.set_per_process_memory_fraction(0.46, 0)
    print(torch.cuda.get_device_name(), free, total, flush=True)
