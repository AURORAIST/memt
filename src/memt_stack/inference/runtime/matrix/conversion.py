"""Execute declarative schema conversions and verify numerical equivalence."""

import torch

from memt_stack.inference.runtime.matrix.compatibility import (
    Compatibility,
    CompatibilityDecision,
)


class ConversionFailure(ValueError):
    """A conversion that cannot produce reusable state; never silently downgrades."""

    def __init__(self, decision, detail=None):
        message = f"State conversion is {decision.status}: {decision.reason}"
        if detail:
            message = f"{message} ({detail})"
        super().__init__(message)
        self.decision = decision


def apply(transform, value):
    """Return ``value`` laid out for the transform's target schema."""
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    try:
        if transform.axis_order:
            if len(transform.axis_order) != tensor.dim():
                raise ValueError("Axis order does not match the value rank")
            tensor = tensor.permute(transform.axis_order)
        if transform.pad:
            if len(transform.pad) > tensor.dim():
                raise ValueError("Padding exceeds the value rank")
            pads = [0] * (2 * tensor.dim())
            for axis, (before, after) in enumerate(transform.pad):
                position = 2 * (tensor.dim() - 1 - axis)
                pads[position], pads[position + 1] = before, after
            tensor = torch.nn.functional.pad(tensor, pads)
    except Exception as error:
        raise ConversionFailure(
            CompatibilityDecision(
                Compatibility.INVALID, f"Conversion failed: {error}"
            )
        ) from error
    return tensor.contiguous()


def verify(transform, produced, expected):
    """Reject converted state that is not numerically equivalent."""
    try:
        torch.testing.assert_close(
            produced, expected, rtol=transform.rtol, atol=transform.atol
        )
    except AssertionError as error:
        raise ConversionFailure(
            CompatibilityDecision(
                Compatibility.INVALID, "Converted state is not numerically equivalent"
            )
        ) from error


def convert(policy, source, target, value, *, expected=None):
    """Check, convert and (optionally) verify one reusable state.

    Anything other than a verifiable ``TRANSFORMABLE`` decision raises
    :class:`ConversionFailure` carrying an ``INVALID`` decision, so callers can
    never mistake a failed conversion for reusable state.
    """
    decision = policy.check(source, target)
    if decision.status is Compatibility.REUSABLE:
        return value
    if decision.status is not Compatibility.TRANSFORMABLE:
        raise ConversionFailure(decision)
    produced = apply(decision.transform, value)
    if expected is not None:
        verify(decision.transform, produced, expected)
    return produced
