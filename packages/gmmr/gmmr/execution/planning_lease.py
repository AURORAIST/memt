"""Internal transferable reservation on the Runtime planning ledger."""

from ..errors import ResourceBudgetExceeded


class PlanningLease:
    def __init__(self, runtime, entries):
        self.runtime = runtime
        self.entries = 0
        if not runtime._try_reserve_planning_entries(entries):
            raise ResourceBudgetExceeded("Ready Tile metadata budget exhausted")
        self.entries = entries

    def take(self, runtime):
        if runtime is not self.runtime or not self.entries:
            raise RuntimeError("PlanningLease is unavailable or belongs to another Runtime")
        entries = self.entries
        self.entries = 0
        return entries

    def close(self):
        if self.entries:
            self.runtime._release_planning_entries(self.entries)
            self.entries = 0
