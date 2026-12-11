# MemT × SGLang integration submission package

This package contains the review-ready design and implementation planning artifacts for the MemT/SGLang lifecycle integration.

## Baseline

- SGLang: `fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1`
- MemT: `4b08b5d54072b80221f22c912a0d560e02847295`

These SHAs must be revalidated against the actual repositories before implementation. Do not silently substitute `main`.

## Contents

- `docs/RFC_FINAL.md`: consolidated architecture and lifecycle decisions.
- `docs/IMPLEMENTATION_MATRIX.md`: source-file/function change matrix and ownership rules.
- `docs/ALGORITHM_PLUGIN_SPEC.md`: decoupled model-adapter/read/update/fusion/state-schema interface.
- `docs/TEST_PLAN.md`: lifecycle, cache, hybrid-state, algorithm-plug-in and recovery tests.
- `docs/SOURCE_AUDIT.md`: evidence ledger separating verified code facts from design decisions and open checks.
- `tests/README.md`: proposed regression-test layout and acceptance gates.

## Important scope boundary

This is a submission-ready **design package**, not an implementation patch. It deliberately does not fabricate modified SGLang or MemT Python source files before the repositories are checked out at the pinned SHAs and the test harness is available.

The implementation must preserve existing MemT behavior first, then change only the integration seams identified in the RFC. No code should be merged solely on the basis of this design package without running the acceptance tests.

## SGLang checkout

This branch references the pinned SGLang source through the `sglang-0.5.16` submodule. Apply the MemT changes once after initializing it.

```bash
git submodule update --init -- sglang-0.5.16
git -C sglang-0.5.16 apply --check ../docx/patches/sglang-memt-integration.patch
git -C sglang-0.5.16 apply ../docx/patches/sglang-memt-integration.patch
```
