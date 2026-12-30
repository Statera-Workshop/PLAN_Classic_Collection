"""RRT*: RRT with parent choice and rewiring, so that paths get shorter with more samples."""
from bench import compare_planner
from classic_kit import outcome
from rrt import rrt

INFO = dict(
    type="algorithm", family="sampling-based planning",
    name="RRT*", paper="Karaman & Frazzoli, Sampling-based algorithms for optimal motion planning, IJRR 2011",
    function="planning.path_motion_planning", nodes=["E09", "E11"], inputs="occupancy grid, start, goal", outputs="waypoints",
    origin="PLAN_Classic_RRTStar", limits="fixed rewiring radius; costs of rewired subtrees are not propagated")


def rrt_star(occ, s, g, rng, n=3000):
    return rrt(occ, s, g, rng, star=True, n=n)


def check(seed, n=25):
    v, r, rel = compare_planner(rrt_star, seed, n)
    return outcome("planning success", v, r, "higher",
                   notes=f"{n} random maps, path length / A* = {rel:.3f}; reference: the straight line is free")
