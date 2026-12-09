"""Optional OpenTelemetry spans for the step lifecycle.

The SDK is optional: without a configured provider ``get_tracer`` returns a
non-recording tracer, so every span collapses to a no-op and serving only pays
for building the attribute dict.
"""

from contextlib import nullcontext

INSTRUMENTATION = "memt_stack.inference"


def default_tracer(name=INSTRUMENTATION):
    try:
        from opentelemetry import trace
    except ImportError:
        return None
    return trace.get_tracer(name)


class RuntimeTracer:
    """Thin span factory; attributes stay primitives so both backends accept them."""

    def __init__(self, tracer=None):
        self.tracer = default_tracer() if tracer is None else tracer

    def span(self, name, attributes=None, **extra):
        if self.tracer is None:
            return nullcontext()
        values = dict(attributes or {})
        values.update(extra)
        return self.tracer.start_as_current_span(
            name,
            attributes={
                key: value for key, value in values.items() if value is not None
            },
        )
