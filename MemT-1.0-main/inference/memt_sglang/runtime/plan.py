"""Read-only batch planning against SGLang 0.5.16's duck-typed fields."""

from dataclasses import dataclass

from memt_sglang.protocol import MemoryRequest


@dataclass(frozen=True)
class Sample:
    request: MemoryRequest
    start: int
    stop: int
    prefix_length: int
    decode: bool
    slot: int
    memory_read: bool


@dataclass(frozen=True)
class StepPlan:
    samples: tuple[Sample, ...]
    token_count: int

    @classmethod
    def from_batch(cls, batch, prepared, memory_read) -> "StepPlan":
        # fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1:
        # forward_batch_info.py:454,476-477,493; DP idle conversion:1273-1324.
        mode = batch.forward_mode
        original_mode = getattr(batch, "_original_forward_mode", None) or mode
        rids = batch.rids or []
        if mode.is_idle() or original_mode.is_idle():
            return cls((), 0)
        records = [prepared.get(rid) for rid in rids]
        # When SGLang has materialized a native Req, verify that the memory
        # execution context attached at _create_generation_req is the exact
        # PreparedRequest indexed by the native request ID.
        for rid, record in zip(rids, records, strict=False):
            if record is not None and record.native_req is not None:
                if record.native_req.rid != rid:
                    raise ValueError("Native Req / Memory context identity mismatch")
                if getattr(record.native_req, "memt_context", None) is not record:
                    raise ValueError("Native Req lost its prepared Memory context")
        if not any(record is not None and not record.complete for record in records):
            return cls((), 0)
        decode = mode.is_decode()
        if not decode and not mode.is_extend():
            raise ValueError("MemT requires eager extend or decode batches")
        if decode:
            lengths, prefixes = [1] * len(rids), [0] * len(rids)
        else:
            lengths = batch.extend_seq_lens_cpu
            prefixes = batch.extend_prefix_lens_cpu
        if (
            lengths is None
            or prefixes is None
            or len(lengths) < len(rids)
            or len(prefixes) < len(rids)
        ):
            raise ValueError("Missing CPU request lengths for MemT planning")
        samples, touched, offset = [], set(), 0
        for record, length, prefix in zip(records, lengths, prefixes, strict=False):
            if (
                type(length) is not int
                or length < 1
                or type(prefix) is not int
                or prefix < 0
            ):
                raise ValueError("Invalid request token span")
            if record is not None and not record.complete:
                request = record.request
                if request.session in touched:
                    raise ValueError("A step must contain independent MemT sessions")
                touched.add(request.session)
                if request.operation == "commit" and decode:
                    raise ValueError("commit cannot decode")
                if request.operation == "commit" and (
                    prefix != 0 or length != request.length
                ):
                    raise ValueError(
                        "Commit was split or has a cached prefix; no state published"
                    )
                samples.append(
                    Sample(
                        request,
                        offset,
                        offset + length,
                        prefix,
                        decode,
                        record.slot,
                        memory_read[request.session],
                    )
                )
            offset += length
        non_padding = getattr(batch, "num_token_non_padded_cpu", None)
        if non_padding is not None and offset > non_padding:
            raise ValueError("Request spans include padding tokens")
        return cls(tuple(samples), offset)
