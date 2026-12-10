# 本地合并策略：按请求数、token 数或截止时间决定是否放行。

"""Local query coalescing decision."""


class QueryCoalescer:
    def __init__(self, config):
        self.config = config
        self.first_seen = {}
        self.last_release = None
        self.poll_calls = 0
        self.poll_wall_ms = self.poll_cpu_ms = 0.0

    def clear(self):
        self.first_seen.clear()
        self.last_release = None
        self.poll_calls = 0
        self.poll_wall_ms = self.poll_cpu_ms = 0.0

    def decide(self, requests, now):
        # Prune removed/cancelled IDs; arrivals cannot extend an older deadline.
        self.first_seen = {rid: self.first_seen.get(rid, now) for rid, _ in requests}
        count, tokens = len(requests), sum(length for _, length in requests)
        elapsed_ms = (now - min(self.first_seen.values())) * 1000
        if count >= self.config.target_requests:
            reason = "request_target"
        elif tokens >= self.config.target_tokens:
            reason = "token_target"
        elif elapsed_ms >= self.config.wait_ms:
            reason = "deadline"
        else:
            reason = "wait"
        return dict(
            wait=reason == "wait",
            reason=reason,
            requests=count,
            deadline=min(self.first_seen.values()) + self.config.wait_ms / 1000,
            tokens=tokens,
            elapsed_ms=elapsed_ms,
        )
