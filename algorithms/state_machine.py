"""Finite state machine for a transport mission: the simple comparison for behavior trees and learned planners."""
import numpy as np

from behavior_tree import FAILURE, RUNNING, SUCCESS, deliveries, script_controller
from classic_kit import outcome

INFO = dict(
    type="rule_based_comparator", family="mission execution",
    name="Mission state machine", paper="Harel, Statecharts: a visual formalism for complex systems, 1987",
    function="planning.task_skill_planning", nodes=["E08"], inputs="transition table, skills, shared data", outputs="active state, SUCCESS, FAILURE or RUNNING",
    origin="new", limits="every new exception needs new transitions; no hierarchy and no parallel states")


class StateMachine:
    """table: {state: (skill, state after success, state after failure)}. guards: [(test, state)] checked before every step."""

    def __init__(self, table, start, guards=(), retries=5):
        self.table, self.state, self.guards, self.n, self.failed = table, start, guards, retries, 0

    def tick(self, b):
        for test, state in self.guards:
            if test(b, self.state):
                self.state = state
                break
        skill, good, bad = self.table[self.state]
        s = skill(b)
        if s == SUCCESS:
            self.state, self.failed = good, 0
        elif s == FAILURE:
            self.failed += 1
            if self.failed > self.n:
                return FAILURE
            self.state = bad
        return RUNNING


def mission_controller(k, jobs):
    table = dict(to_shelf=(k["shelf"], "pick", "to_shelf"), pick=(k["pick"], "to_station", "to_shelf"),
                 to_station=(k["station"], "place", "to_station"), place=(k["place"], "to_shelf", "to_shelf"),
                 to_dock=(k["dock"], "charge", "to_dock"), charge=(k["charge"], "resume", "charge"),
                 resume=(lambda b: SUCCESS if b["holding"] else FAILURE, "to_station", "to_shelf"))
    low = lambda b, state: b["battery"] < 30 and state not in ("to_dock", "charge")
    return StateMachine(table, "to_shelf", [(low, "to_dock")]).tick


def check(seed, n=300):
    v, r = (np.mean([deliveries(np.random.default_rng([seed, i]), c) for i in range(n)]) for c in (mission_controller, script_controller))
    return outcome("missions completed", v, r, "higher",
                   notes=f"{n} missions of 3 deliveries with grasp failures and a battery, the same as for the behavior tree; reference: a fixed script")
