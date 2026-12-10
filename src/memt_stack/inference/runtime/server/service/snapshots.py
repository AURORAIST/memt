# 快照动作：导出并向目录登记、导入前校验内容哈希、清理被拒文件。

"""Snapshot export/import handlers."""

import logging
from uuid import uuid4

from memt_stack.inference.protocol import SessionError, validate_boolean
from memt_stack.inference.runtime.state_agent import AgentError, ControlPlaneUnavailable

logger = logging.getLogger(__name__)


class SnapshotMixin:
    async def _export(self, payload, session, state):
        arguments = {
            "file": uuid4().hex + ".safetensors"
            if payload.get("file") is None
            else payload["file"],
            "encoding": payload.get("encoding"),
        }
        if payload.get("transaction") is not None:
            arguments["transaction"] = payload["transaction"]
        arguments = self._string_arguments(**arguments)
        overwrite = validate_boolean(payload.get("overwrite", False), "overwrite")
        transaction = arguments.get("transaction")
        try:
            if self.state_control is not None:
                self._require_control_lease(session, state)
            result = await self._call(
                state,
                "export",
                session,
                **arguments,
                overwrite=overwrite,
            )
            if self.state_control is not None:
                await self._catalog_snapshot(session, state, result)
            return result
        except (SessionError, ValueError):
            # A failed export must not leave the catalog transaction open: the
            # client rolls the local Candidate back and would retry `begin`.
            if self.state_control is not None:
                self._abort_control_transaction(session, state, transaction)
            raise

    async def _catalog_snapshot(self, session, state, result):
        """Register the worker-written file so later imports are authorized."""
        snapshot_id = result.get("snapshot_id")
        digest = result.get("content_hash")
        if not isinstance(snapshot_id, str) or not isinstance(digest, str):
            raise SessionError("Worker did not report the snapshot content identity")
        try:
            self.state_control.create_snapshot(
                session,
                snapshot_id=snapshot_id,
                size=int(result.get("bytes", 0)),
                content_hash=digest,
                lease=state.control_lease,
                version=result.get("version"),
            )
        except ControlPlaneUnavailable as error:
            # The file is written but the reply was lost. Keep it: a later
            # export retry with the same name reconciles through the 409 path.
            raise SessionError(
                "State control plane is unavailable; the snapshot is not cataloged"
            ) from error
        except AgentError as error:
            if error.status == 409 and self._snapshot_matches(
                session, snapshot_id, result
            ):
                return
            await self._discard_snapshot(state, session, snapshot_id)
            raise SessionError(
                f"State control plane rejected the snapshot: {error}"
            ) from error

    def _snapshot_matches(self, session, snapshot_id, result):
        try:
            record = self.state_control.get_snapshot(session, snapshot_id)
        except AgentError:
            return False
        return (
            record.get("content_hash") == result.get("content_hash")
            and int(record.get("bytes", -1)) == int(result.get("bytes", -2))
        )

    async def _discard_snapshot(self, state, session, snapshot_id):
        try:
            await self._call(state, "snapshot_delete", session, file=snapshot_id)
        except Exception as error:
            logger.warning(
                "Snapshot cleanup failed for %s/%s: %s", session, snapshot_id, error
            )

    async def _import(self, payload, session, state):
        arguments = self._string_arguments(
            **{key: payload.get(key) for key in ("transaction", "file", "encoding")}
        )
        if self.state_control is None:
            return await self._call(state, "import", session, **arguments)
        transaction = arguments.get("transaction")
        try:
            self._require_control_lease(session, state)
            try:
                record = self.state_control.get_snapshot(session, arguments["file"])
            except ControlPlaneUnavailable as error:
                raise SessionError(
                    "State control plane is unavailable; imports are disabled "
                    "until it recovers"
                ) from error
            except AgentError as error:
                raise SessionError(
                    f"State control plane has no such snapshot: {error}"
                ) from error
            digest = record.get("content_hash")
            if not isinstance(digest, str) or not digest:
                raise SessionError("Cataloged snapshot has no content hash")
            return await self._call(
                state, "import", session, **arguments, content_hash=digest
            )
        except (SessionError, ValueError):
            self._abort_control_transaction(session, state, transaction)
            raise
