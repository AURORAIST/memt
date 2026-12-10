"""Agent 驻留字节与节点上报。"""


class StateReportOperations:
    def report_state(self, principal, session_id, request):
        session = self._owned_session(principal, session_id)
        if request.lease is not None:
            self._require_lease(session_id, request.lease)
        self.store.update_session_state(
            session_id,
            resident_bytes=request.resident_bytes,
            node_id=request.node_id,
            now=self.clock(),
        )
        return {
            "session_id": session_id,
            "resident_bytes": request.resident_bytes,
            "node_id": request.node_id or session["node_id"],
        }
