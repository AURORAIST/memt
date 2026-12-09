"""Static graph buffer ownership and generation-checked per-replay bindings."""


class GraphPoolOwners:
    def __init__(self):
        self.backends = {}

    def retain_backend(self, pool):
        for shape, backend in pool.page_pools.items():
            signature = (
                backend,
                tuple((tensor, tensor.data_ptr()) for tensor in backend.slabs),
            )
            old = self.backends.setdefault(shape, signature)
            if (
                old[0] is not backend
                or len(old[1]) != len(signature[1])
                or any(
                    a is not b or ap != bp
                    for (a, ap), (b, bp) in zip(old[1], signature[1])
                )
            ):
                raise RuntimeError("Captured memory page storage changed")

    def validate(self, runtime):
        if self.backends:
            if set(self.backends) != set(runtime.pool.page_pools):
                raise RuntimeError("Captured memory page geometries changed")
            self.retain_backend(runtime.pool)


def replay_bindings(runtime):
    lease = runtime._residency_lease
    if runtime.plan is None:
        raise RuntimeError("Memory graph requires an active step")
    if not runtime.plan.samples:
        return {}
    if lease is None or (runtime.residency.dynamic and not lease.graph):
        raise RuntimeError("Dynamic graph replay requires a read-only graph lease")
    runtime.residency.pins.validate_active(lease)
    bindings = {}
    for state in lease.states:
        if state.write:
            raise RuntimeError("Graph replay cannot bind a writable candidate")
        runtime.pool.validate_slot(state.physical)
        bindings[state.handle] = state
    return bindings
