# R2e.1 — Layer compute resource boundary

DeviceComputeScope provides actual DevicePool-backed named typed scratch
allocations whose lifetime extends through the model layer's stream fence.
The same allocator serves immutable input Pages, output candidates and
workspace. It introduces no second physical GPU pool. Preflight charges
scratch with conservative per-allocation alignment plus the caller's Page
working-set bound. This is advisory, not an allocator reservation;
fragmentation, pinned replicas and competing owners can still cause OOM.

ExternalCudaEnvelope is an explicit caller contract. Its limit is PyTorch
allocator-reserved bytes (including weights, pool backing and cached blocks).
The declared incremental growth is checked against that limit and observed
device-free bytes before work. The limit is checked again at scope exit.
The pool backing is not added a second time. No global peak reset, allocator
interception, device-wide cap or transient-peak guarantee is introduced.
Non-PyTorch memory (CUDA context, library workspace, other processes) is not
captured by memory_reserved; free-memory check is only an observation.

The scope is single-use and serial, on the current compute stream.
Borrowed scratch may not escape. It keeps owners on failure until a
successful fence and release; Runtime.close rejects an outstanding scope.
A model adapter must retain the scope for retry on failure and poison its
transaction if any boundary check fails. The old default paths are unchanged.

R2e also exposes a read-only admission function for the existing two-slot
Page pipeline. Model adapters can compute joint admission before launching
projection. The declaration remains a conservative estimate, not proof of
an arbitrary kernel's resources. CPU ownership tests added, not executed.
