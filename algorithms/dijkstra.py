"""Dijkstra search on an occupancy grid: A* without a heuristic."""
from astar import astar
from bench import compare_planner
from classic_kit import outcome

INFO = dict(
    type="algorithm", family="grid search",
    name="Dijkstra", paper="Dijkstra, A note on two problems in connexion with graphs, 1959",
    function="planning.path_motion_planning", nodes=["E09"], inputs="occupancy grid, start cell, goal cell", outputs="cell path",
    origin="PLAN_Classic_Dijkstra", limits="expands more cells than A* for the same path length")


def dijkstra(occ, s, g):
    return astar(occ, s, g, heuristic=False)


def check(seed):
    v, r, rel = compare_planner(lambda occ, s, g, rng: dijkstra(occ, s, g), seed)
    return outcome("planning success", v, r, "higher", ok=abs(rel - 1) < 1e-6,
                   notes=f"100 random maps, path length / A* = {rel:.3f}; reference: the straight line is free")
