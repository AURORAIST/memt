from dataclasses import dataclass


@dataclass(frozen=True)
class ResourceBudget:
    """Limits for the managed pool, Host working data and local backing store."""

    device_bytes: int = 16 << 20
    host_payload_bytes: int = 64 << 20
    pinned_bytes: int = 8 << 20
    storage_bytes: int = 16 << 30
    cached_metadata_entries: int = 65_536

    def __post_init__(self):
        for name in ("device_bytes", "host_payload_bytes", "pinned_bytes",
                     "storage_bytes", "cached_metadata_entries"):
            value = getattr(self, name)
            minimum = 0 if name == "pinned_bytes" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.pinned_bytes >= self.host_payload_bytes:
            raise ValueError("Host budget must also leave room for pageable working data")
