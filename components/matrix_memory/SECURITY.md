# Security Policy

## Supported versions

Security fixes are applied to the latest minor release on the `main` branch.
Older releases are not maintained.

## Reporting a vulnerability

Do **not** open a public issue. Report privately to the maintainers through the
repository profile or GitHub's private security advisory feature.

Include:

- the affected version (`memt_stack.matrix_memory.__version__`),
- a minimal reproduction or proof of concept,
- the impact you believe is possible,
- whether CUDA or the CPU reference backend is involved.

You will receive an acknowledgement and a remediation plan. Please allow time
for a fix before public disclosure.

## Scope

GMMR is a memory runtime. Reports that matter most:

- out-of-bounds or use-after-free access through page, lease or device APIs,
- corruption that survives checksum verification,
- a published version being mutated after commit,
- budget accounting bypasses that break the bounded-memory guarantee.

Reports about performance numbers, missing features, or CUDA driver issues
should use the regular issue tracker.
