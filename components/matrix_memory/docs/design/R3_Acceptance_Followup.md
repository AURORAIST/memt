# R3 acceptance follow-up: scratch alignment accounting

Baseline a6d506150a53492841029dd6932c42308021f895. CI run 47765165869, Ubuntu Python 3.12: 367 tests, 362 passed, 1 failure, 1 error, 3 skipped. Build, docs and wheel smoke passed. All eight CPU test jobs and the lint/coverage job failed. The two inspected Ubuntu logs (3.10 and 3.12) showed the same two scratch tests failing.

The runtime already charges a conservative alignment upper bound: individual allocation payload + max(pool alignment, dtype alignment) - 1; arena bytes + arena alignment - 1. This is an admission estimate, not actual allocated payload, and it is not a guarantee against fragmentation or existing owners. For float32 on the CPU pool (pool alignment 1), both failing cases require an admission budget of 51 bytes, not 48.

Update the stale tests and exercise rejection at 50 bytes and acceptance at 51 bytes, keeping actual allocated payload and admission estimates distinct. Verify no owner or allocation leaks on rejection. No runtime budget relaxation or new scheduling behavior. The original PR #2 was closed to avoid repeated CI emails; no CI is intentionally triggered by this research-branch commit.

Status: source inspection and test changes only. New tests have not been executed in a full checkout; CUDA and MemT native parity remain unverified. R3.2 implementation remains gated on acceptance.
