"""Observe the authenticated focal MoE row without changing outputs."""
from focal_gdn import component, coordinate


def trace(name, value):
    coord = coordinate()
    if coord is None:
        return
    if isinstance(value, tuple):
        value = value[0]
    count = 1 if coord[0].startswith("solo") else 1418
    if value is not None and value.ndim >= 2 and len(value) == count:
        component("moe-followon-" + name, value, None)


def hooks(module):
    def attach(child, name):
        if child is not None:
            child.register_forward_hook(lambda _, args, out: trace(name, out))

    attach(module.experts, "fused-experts-output")
    shared = module.shared_expert
    if shared is not None:
        attach(shared, "shared-expert-output")
        for name in ("gate_up_proj", "down_proj", "expert_gate"):
            attach(getattr(shared, name, None), "shared-" + name)
