"""MemT extensions; importing this package does not load the serving engine."""

from importlib import metadata

__version__ = "0.1.0"

_REQUIRED_SGLANG_SESSION_APIS = (
    "register_lifecycle_observer",
    "unregister_lifecycle_observer",
    "reset_state",
)


def require_sglang() -> None:
    """Validate the SGLang fork by required API, not an upstream version pin."""
    try:
        installed_version = metadata.version("sglang")
    except metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "MemT serving requires the AURORAIST/sglang memt-integration fork; "
            "install that checkout before installing memt-sglang[server]."
        ) from error

    try:
        from sglang.srt.session.session_controller import SessionController
    except ImportError as error:
        raise RuntimeError(
            "Installed SGLang does not expose the MemT Session lifecycle API "
            f"(distribution version: {installed_version})."
        ) from error

    missing = [
        name
        for name in _REQUIRED_SGLANG_SESSION_APIS
        if not hasattr(SessionController, name)
    ]
    if missing:
        raise RuntimeError(
            "Installed SGLang is missing required MemT lifecycle APIs: "
            f"{', '.join(missing)}. Install the AURORAIST/sglang "
            "memt-integration branch."
        )
