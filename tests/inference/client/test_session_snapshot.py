"""Saving an idle session exports its published state without an empty writer."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from memt_stack.inference.client import MemTSession
from memt_stack.inference.client.native import MemTClientError


@pytest.mark.parametrize("has_memory", [False, True])
def test_idle_save_uses_published_snapshot(has_memory):
    client = Mock()
    client.has_unreleased_lease.return_value = False
    client.capabilities.return_value = {"snapshot_identity": "model", "epoch": 0}
    client.create_session.return_value = "session"
    client.lease.return_value = MagicMock()
    client.lease.return_value.__enter__.return_value = "lease"
    client.control.return_value = {"snapshot_id": "saved.safetensors"}
    client.transaction.side_effect = AssertionError("idle save must not begin a writer")
    session = MemTSession(
        client, SimpleNamespace(identity="model", encoding="test"), None
    )
    session._has_memory = has_memory
    assert session.save_state() == {
        "path": "saved.safetensors",
        "publication": "published",
    }
    client.control.assert_called_once_with(
        "session",
        "export",
        lease="lease",
        file=None,
        encoding="test",
        overwrite=False,
    )
    assert session._has_memory is has_memory
    assert not session.uncertain


def test_idle_save_requires_confirmed_snapshot_id():
    client = Mock()
    client.has_unreleased_lease.return_value = False
    client.capabilities.return_value = {"snapshot_identity": "model", "epoch": 0}
    client.create_session.return_value = "session"
    client.lease.return_value = MagicMock()
    client.control.return_value = {}
    session = MemTSession(
        client, SimpleNamespace(identity="model", encoding="test"), None
    )
    with pytest.raises(MemTClientError, match="Snapshot ID"):
        session.save_state()
    client.transaction.assert_not_called()
