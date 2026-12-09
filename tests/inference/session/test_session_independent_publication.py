"""Independent Session transactions may publish without touching each other."""

import unittest

from memt_stack.inference.protocol import TransactionStatus
from memt_stack.inference.runtime.session.worker_sessions import WorkerSessions
from tests.inference.fixtures.state_fixtures import pool


class IndependentSessionPublicationTests(unittest.TestCase):
    def setUp(self):
        self.pool = pool()
        self.sessions = WorkerSessions(self.pool)
        self.sessions.create("session-a")
        self.sessions.create("session-b")
        self.published = dict(self.sessions.sessions)

    def _complete_candidate(self, session, transaction, nonce):
        self.sessions.begin(session, transaction)
        rid = f"memt|{session}|commit:1|{nonce}"
        self.sessions.prepare(rid, transaction)
        self.sessions.advance(rid, 1)
        self.sessions.fence(session)
        return self.sessions.transactions[session].candidate

    def test_publish_is_independent_across_sessions(self):
        candidate_a = self._complete_candidate("session-a", "txn-a", "receipt-a")
        candidate_b = self._complete_candidate("session-b", "txn-b", "receipt-b")

        self.sessions.publish("session-a", "txn-a")

        self.assertEqual(self.sessions.sessions["session-a"], candidate_a)
        self.assertEqual(self.sessions.sessions["session-b"], self.published["session-b"])
        self.assertEqual(
            self.sessions.status("session-b")["status"], TransactionStatus.OPEN
        )
        self.sessions.states.resolve(candidate_b)

        self.sessions.publish("session-b", "txn-b")

        self.assertEqual(self.sessions.sessions["session-a"], candidate_a)
        self.assertEqual(self.sessions.sessions["session-b"], candidate_b)
        self.assertEqual(self.sessions.published_generations["session-a"], 1)
        self.assertEqual(self.sessions.published_generations["session-b"], 1)
        self.assertEqual(self.sessions.status("session-a")["status"], TransactionStatus.PUBLISHED)
        self.assertEqual(self.sessions.status("session-b")["status"], TransactionStatus.PUBLISHED)

    def test_aborting_one_session_preserves_other_open_candidate(self):
        candidate_a = self._complete_candidate("session-a", "txn-a", "receipt-a")
        candidate_b = self._complete_candidate("session-b", "txn-b", "receipt-b")

        self.sessions.abort("session-a", "txn-a")

        self.assertEqual(self.sessions.sessions["session-a"], self.published["session-a"])
        self.assertEqual(self.sessions.sessions["session-b"], self.published["session-b"])
        self.assertEqual(
            self.sessions.status("session-b")["status"], TransactionStatus.OPEN
        )
        self.sessions.states.resolve(candidate_b)

        self.sessions.publish("session-b", "txn-b")
        self.assertEqual(self.sessions.sessions["session-b"], candidate_b)
        self.assertEqual(self.sessions.sessions["session-a"], self.published["session-a"])
        self.assertNotEqual(candidate_a, self.sessions.sessions["session-a"])


if __name__ == "__main__":
    unittest.main()
