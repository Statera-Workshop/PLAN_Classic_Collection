"""Behavior tree: sequence, fallback, retry, condition and action nodes."""
import numpy as np

from classic_kit import outcome

INFO = dict(
    type="algorithm", family="mission execution",
    name="Behavior tree", paper="Colledanchise & Ogren, Behavior Trees in Robotics and AI, 2018",
    function="planning.task_skill_planning", nodes=["E08"], inputs="tree of conditions and skills, shared blackboard",
    outputs="SUCCESS, FAILURE or RUNNING at every tick", origin="new (NAV_Exec_BehaviorTree checks BehaviorTree.CPP)",
    limits="teaching version in Python; use BehaviorTree.CPP or py_trees on a robot")

SUCCESS, FAILURE, RUNNING = "SUCCESS", "FAILURE", "RUNNING"


class Condition:
    def __init__(self, test):
        self.test = test

    def tick(self, bb):
        return SUCCESS if self.test(bb) else FAILURE


class Action(Condition):
    """step(bb) -> SUCCESS, FAILURE or RUNNING."""

    def tick(self, bb):
        return self.test(bb)


class Sequence:
    """Reactive sequence: every tick starts at the first child, so conditions stay checked."""
    stop = (FAILURE, RUNNING)
    done = SUCCESS

    def __init__(self, *children):
        self.children = children

    def tick(self, bb):
        for c in self.children:
            s = c.tick(bb)
            if s in self.stop:
                return s
        return self.done


class Fallback(Sequence):
    stop = (SUCCESS, RUNNING)
    done = FAILURE


class Retry:
    def __init__(self, child, n):
        self.child, self.n, self.used = child, n, 0

    def tick(self, bb):
        s = self.child.tick(bb)
        if s == FAILURE and self.used < self.n:
            self.used += 1
            return RUNNING
        if s == SUCCESS:
            self.used = 0
        return s


def skills(rng):
    """Skills of a transport robot with a battery and a gripper that fails in 30 % of the attempts."""
    def go(place):
        def f(b):
            if b["at"] == place:
                return SUCCESS
            b["battery"] -= 6
            b["at"] = place if rng.random() < 0.4 else "way"
            return RUNNING
        return f

    def pick(b):
        b["battery"] -= 1
        b["holding"] = rng.random() < 0.7
        return SUCCESS if b["holding"] else FAILURE

    def place(b):
        if not b["holding"]:
            return FAILURE
        b["holding"], b["left"] = False, b["left"] - 1
        return SUCCESS

    def charge(b):
        b["battery"] = min(100, b["battery"] + 10)
        b["charging"] = b["battery"] < 95
        return RUNNING if b["charging"] else SUCCESS
    return dict(dock=go("dock"), shelf=go("shelf"), station=go("station"), pick=pick, place=place, charge=charge)


def tree_controller(k, jobs):
    battery_ok = Condition(lambda b: b["battery"] >= 30 and not b.get("charging", False))
    return Fallback(Condition(lambda b: b["left"] == 0), Sequence(
        Fallback(battery_ok, Sequence(Action(k["dock"]), Action(k["charge"]))),
        Fallback(Condition(lambda b: b["holding"]), Sequence(Action(k["shelf"]), Retry(Action(k["pick"]), 5))),
        Action(k["station"]), Action(k["place"]))).tick


def script_controller(k, jobs):
    """Reference: the same skills in a fixed order."""
    todo = [k[n] for _ in range(jobs) for n in ("shelf", "pick", "station", "place")]

    def tick(b):
        s = todo[0](b)
        if s == SUCCESS:
            todo.pop(0)
        return FAILURE if s == FAILURE else RUNNING
    return tick


def deliveries(rng, controller, jobs=3, max_ticks=400):
    """controller(skills, jobs) -> tick(blackboard) -> state. True when every box is delivered in time."""
    bb, tick = dict(battery=60.0, at="dock", holding=False, left=jobs), controller(skills(rng), jobs)
    for _ in range(max_ticks):
        if bb["battery"] <= 0 or tick(bb) == FAILURE:
            return False
        if bb["left"] == 0:
            return True
    return False


def check(seed, n=300):
    v, r = (np.mean([deliveries(np.random.default_rng([seed, i]), c) for i in range(n)]) for c in (tree_controller, script_controller))
    return outcome("missions completed", v, r, "higher",
                   notes=f"{n} missions of 3 deliveries with grasp failures and a battery; reference: a fixed script of the same skills")
