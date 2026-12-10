# 快照的导入导出：解析写入者、校验内容哈希并处理副本一致性。

"""Snapshot persistence handlers."""

import os

from memt_stack.inference.protocol import (
    SNAPSHOT_FORMAT,
    SessionError,
    validate_boolean,
)
from memt_stack.inference.runtime.config import state_backend, state_directory
from memt_stack.inference.runtime.session import session_kv
from memt_stack.inference.runtime.state.safetensors import snapshot_path
from memt_stack.inference.runtime.state.snapshot import (
    export_state,
    fingerprint_state,
    import_state,
)


class SnapshotControlMixin:
    def _persistence_options(self):
        return {
            "directory": state_directory(),
            "identity": os.environ.get("MEMT_HF_SNAPSHOT_IDENTITY"),
            "backend": state_backend(),
        }

    def _restore_snapshot(self, session):
        """Load this rank's snapshot for ``session`` if one exists."""
        options = self._persistence_options()
        directory, identity = options["directory"], options["identity"]
        if not directory or not identity:
            return False
        snapshot_id = f"{session}.safetensors"
        if not os.path.isfile(os.path.join(directory, snapshot_id)):
            return False
        try:
            import_state(
                self.sessions.states,
                self.sessions.sessions[session],
                snapshot_id,
                **options,
            )
        except (OSError, ValueError):
            # The snapshot vanished or does not match this server; the session
            # itself was created successfully, so serve it without memory.
            return False
        return True

    def _restore_kv(self, session):
        """Rebuild this rank's KV for ``session`` from an evicted copy."""
        options = self._persistence_options()
        if not options["directory"] or not options["identity"]:
            return False
        try:
            return session_kv.restore(
                self.scheduler,
                session,
                directory=options["directory"],
                identity=options["identity"],
                rank=self.scheduler.ps.attn_tp_rank,
            )
        except (OSError, ValueError):
            # A corrupt or vanished copy is a cache miss: the session was
            # created successfully and simply starts without KV.
            return False

    def _snapshot_handle(self, envelope, *, require_transaction):
        session = envelope["session"]
        self.sessions.require(session)
        transaction = envelope.get("transaction")
        if transaction is not None:
            handle = self.sessions.transaction(session, transaction).candidate
        elif require_transaction or session in self.sessions.transactions:
            raise SessionError("Import or pending writes require a transaction")
        else:
            handle = self.sessions.sessions[session]
        if self.sessions.has_active_request(session):
            raise SessionError("Snapshot requires no active request")
        return handle

    @staticmethod
    def _snapshot_options(envelope):
        if envelope["encoding"] != os.environ["MEMT_MEMORY_ENCODING"]:
            raise ValueError("Snapshot codec does not match the server's HF identity")
        return {
            "directory": os.environ.get("MEMT_STATE_DIRECTORY"),
            "identity": os.environ["MEMT_HF_SNAPSHOT_IDENTITY"],
        }

    def _import(self, envelope):
        options = self._snapshot_options(envelope)
        expected_hash = envelope.get("content_hash")
        if expected_hash is not None:
            if not isinstance(expected_hash, str) or not expected_hash:
                raise ValueError("content_hash must be a nonempty string")
            options["expected_hash"] = expected_hash

        def prepare():
            return self._snapshot_handle(envelope, require_transaction=True), options

        handle, options = self.runtime.ranks.run("prepare snapshot import", prepare)
        if self.runtime.ranks.size == 1:
            return import_state(
                self.sessions.states, handle, envelope["file"], **options
            )
        from memt_stack.inference.runtime.rank.recovery import import_replica_snapshot

        return import_replica_snapshot(self.runtime, handle, envelope["file"], options)

    def _export(self, envelope):
        handle = self._snapshot_handle(envelope, require_transaction=False)
        record = self.sessions.states.resolve(handle)
        has_memory = record.has_memory
        if self.scheduler.ps.attn_tp_rank == 0:
            return export_state(
                self.sessions.states,
                handle,
                envelope["file"],
                overwrite=validate_boolean(
                    envelope.get("overwrite", False), "overwrite"
                ),
                **self._snapshot_options(envelope),
            )
        # Non-writer replicas agree with rank 0's result from local payload
        # metadata, so the group never disagrees on the cataloged identity.
        size, digest = fingerprint_state(self.sessions.states, handle)
        return {
            "snapshot_id": envelope["file"],
            "file": envelope["file"],
            "format": SNAPSHOT_FORMAT,
            "has_memory": has_memory,
            "bytes": size,
            "content_hash": digest,
            "version": record.content_version,
        }

    def _snapshot_delete(self, envelope):
        """Remove a locally written snapshot that the catalog rejected."""
        if self.scheduler.ps.attn_tp_rank == 0:
            path = snapshot_path(
                os.environ.get("MEMT_STATE_DIRECTORY"), envelope["file"]
            )
            path.unlink(missing_ok=True)
        return {"deleted": True, "file": envelope["file"]}
