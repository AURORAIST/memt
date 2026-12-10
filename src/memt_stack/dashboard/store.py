"""看板共享状态：摘要、曲线、事件与会话索引。"""

import threading
from collections import OrderedDict, deque


class Store:
    def __init__(self, window_seconds=1800, max_events=4000):
        self.lock = threading.Lock()
        self.summary = None
        self.series = deque(maxlen=window_seconds)
        self.events = deque(maxlen=max_events)
        self.sessions = OrderedDict()
        self._seq = 0

    def next_seq(self):
        with self.lock:
            self._seq += 1
            return self._seq

    def set_summary(self, summary, series_point):
        with self.lock:
            self.summary = summary
            self.series.append(series_point)

    def add_event(self, event):
        with self.lock:
            event["seq"] = self._seq = self._seq + 1
            self.events.append(event)
            session = event.get("session")
            if session:
                entry = self.sessions.get(session)
                if entry is None:
                    entry = {
                        "session": session,
                        "tenant": event.get("tenant") or "",
                        "first_seen": event.get("received"),
                        "requests": 0,
                        "errors": 0,
                        "last_path": event.get("path"),
                        "last_status": None,
                        "active": 0,
                    }
                    self.sessions[session] = entry
                    if len(self.sessions) > 500:
                        self.sessions.popitem(last=False)
                entry["requests"] += 1
                entry["last_seen"] = event.get("received")
                entry["last_path"] = event.get("path")
                if event.get("tenant"):
                    entry["tenant"] = event["tenant"]
                if event.get("error"):
                    entry["errors"] += 1
                if event.get("finished") is None:
                    entry["active"] += 1
            return event

    def finish_event(self, event):
        with self.lock:
            session = event.get("session")
            entry = self.sessions.get(session) if session else None
            if entry and entry.get("active", 0) > 0 and event.get("error"):
                entry["active"] -= 1
            elif entry and entry.get("active", 0) > 0:
                entry["active"] -= 1
            if entry:
                entry["last_status"] = event.get("status")
                entry["last_seen"] = event.get("finished") or event.get("received")

    def snapshot(self):
        with self.lock:
            return {
                "summary": self.summary,
                "series": list(self.series),
                "events": list(self.events),
                "sessions": list(self.sessions.values()),
            }
