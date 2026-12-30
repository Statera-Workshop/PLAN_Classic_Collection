# PLAN_Classic_Collection

Classic planning, prediction, task allocation and fleet coordination: 26 algorithms and 2 rule-based comparators for language and vision-language models in one repository, one file per algorithm, all with the same layout. Part of the Physical AI
Spider Grid (PAI-SG) of the Statera Working Group.

| | |
|---|---|
| Learning paradigm | non_learning |
| Function families | M07 planning, M10 multi-robot coordination, M04 prediction, M06 command understanding |
| Software nodes | E03, E05, E06, E08, E09, E10, E11, E18, F01, F02, F04, F06 (where the output is used) |
| Check level | **S, first-pass check** on small simulated problems. It is not a benchmark, not a performance claim and not evidence for a real robot. |

## Results

Seed 777. "Seeds" counts how many of the seeds 777-781 pass; every seed is a new problem set. An algorithm passes when it
beats the simple reference named in its file and meets the extra condition in `check()`.

<!-- results:begin -->
| Algorithm | Type | Function | SW nodes | Metric | Value | Reference | Verdict | Seeds |
|---|---|---|---|---|---:|---:|---|---|
| [Antipodal grasp](algorithms/antipodal_grasp.py) | algorithm | `planning.grasp_planning` | E11 E05 | stable grasps (higher is better) | 0.9875 | 0.47 | pass | 5/5 |
| [A*](algorithms/astar.py) | algorithm | `planning.path_motion_planning` | E09 | planning success (higher is better) | 1 | 0.38 | pass | 5/5 |
| [Auction assignment](algorithms/auction.py) | algorithm | `interaction_coordination.multi_robot_coordination` | F01 | mean travel distance of the fleet (m) (lower is better) | 292.8 | 321.4 | pass | 5/5 |
| [Behavior tree](algorithms/behavior_tree.py) | algorithm | `planning.task_skill_planning` | E08 | missions completed (higher is better) | 0.8267 | 0.03 | pass | 5/5 |
| [Conflict-Based Search](algorithms/cbs.py) | algorithm | `interaction_coordination.multi_robot_coordination` | F02 | conflict-free solution rate (higher is better) | 0.9667 | 0.05 | pass | 5/5 |
| [Rule-based command parser](algorithms/command_parser.py) | rule based comparator | `semantics.text_language` | E18 F06 | commands with correct intent and slots (higher is better) | 0.804 | 0.268 | pass | 5/5 |
| [Constant-motion prediction](algorithms/constant_motion_prediction.py) | algorithm | `prediction.trajectory_forecast` | E06 F04 | mean error over 3 s (m), constant velocity (lower is better) | 0.7339 | 1.933 | pass | 5/5 |
| [Dijkstra](algorithms/dijkstra.py) | algorithm | `planning.path_motion_planning` | E09 | planning success (higher is better) | 1 | 0.38 | pass | 5/5 |
| [D* Lite](algorithms/dstar_lite.py) | algorithm | `planning.path_motion_planning` | E09 | cell expansions / A* from scratch (lower is better) | 0.5561 | 1 | pass | 5/5 |
| [Exponential smoothing (Holt-Winters)](algorithms/exponential_smoothing.py) | algorithm | `prediction.time_series_forecast` | F04 F01 | mean error of the next day (orders per hour) (lower is better) | 2.964 | 4.152 | pass | 5/5 |
| [Hungarian assignment](algorithms/hungarian.py) | algorithm | `interaction_coordination.multi_robot_coordination` | F01 E03 | mean travel distance of the fleet (m) (lower is better) | 292.8 | 321.4 | pass | 5/5 |
| [Hybrid A*](algorithms/hybrid_astar.py) | algorithm | `planning.path_motion_planning` | E09 E10 | planning success (higher is better) | 0.7333 | 0.2 | pass | 5/5 |
| [MILP task assignment](algorithms/milp_task_assignment.py) | algorithm | `interaction_coordination.multi_robot_coordination` | F01 | mean cost (s driving + 5 x delay) (lower is better) | 275.2 | 628.3 | pass | 5/5 |
| [ORCA](algorithms/orca.py) | algorithm | `interaction_coordination.multi_robot_coordination` | E10 F02 | collision-free arrival rate (scenes) (higher is better) | 0.8667 | 0 | pass | 5/5 |
| [PIBT](algorithms/pibt.py) | algorithm | `interaction_coordination.multi_robot_coordination` | F02 | finished transport tasks (higher is better) | 558.3 | 8 | pass | 5/5 |
| [Prioritized planning](algorithms/prioritized_planning.py) | algorithm | `interaction_coordination.multi_robot_coordination` | F02 | conflict-free solution rate (higher is better) | 1 | 0 | pass | 5/5 |
| [PRM](algorithms/prm.py) | algorithm | `planning.path_motion_planning` | E09 E11 | planning success (higher is better) | 0.99 | 0.38 | pass | 5/5 |
| [Quintic trajectory](algorithms/quintic_trajectory.py) | algorithm | `planning.path_motion_planning` | E10 E11 | mean peak jerk (m/s^3) (lower is better) | 15.42 | 1768 | pass | 5/5 |
| [RRT](algorithms/rrt.py) | algorithm | `planning.path_motion_planning` | E09 E11 | planning success (higher is better) | 1 | 0.38 | pass | 5/5 |
| [RRT-Connect](algorithms/rrt_connect.py) | algorithm | `planning.path_motion_planning` | E11 | planning success (higher is better) | 0.9833 | 0.4 | pass | 5/5 |
| [RRT*](algorithms/rrt_star.py) | algorithm | `planning.path_motion_planning` | E09 E11 | planning success (higher is better) | 1 | 0.32 | pass | 5/5 |
| [Sequential single-item auction](algorithms/sequential_auction.py) | algorithm | `interaction_coordination.multi_robot_coordination` | F01 | total travel distance (m) (lower is better) | 339.6 | 572.8 | pass | 5/5 |
| [SIPP](algorithms/sipp.py) | algorithm | `planning.path_motion_planning` | E09 F02 | safe arrival rate (higher is better) | 1 | 0.6333 | pass | 5/5 |
| [Social force model](algorithms/social_force.py) | algorithm | `prediction.trajectory_forecast` | E06 F04 | people with a contact closer than 0.5 m (lower is better) | 0.09722 | 0.8514 | pass | 5/5 |
| [Mission state machine](algorithms/state_machine.py) | rule based comparator | `planning.task_skill_planning` | E08 | missions completed (higher is better) | 0.8333 | 0.03 | pass | 5/5 |
| [Theta*](algorithms/theta_star.py) | algorithm | `planning.path_motion_planning` | E09 | path length / grid A* (lower is better) | 0.9537 | 1 | pass | 5/5 |
| [Timed elastic band](algorithms/timed_elastic_band.py) | algorithm | `planning.path_motion_planning` | E10 | collision-free trajectories inside the limits (higher is better) | 1 | 0.24 | pass | 5/5 |
| [TOPP-RA](algorithms/topp_ra.py) | algorithm | `planning.path_motion_planning` | E10 E11 | mean duration (s) (lower is better) | 3.758 | 6.773 | pass | 5/5 |
<!-- results:end -->

Details of every run: `results/NAME.json`. The same table for scripts: `catalog.csv`.

## Use

```bash
pip install -r requirements.txt   # Python 3.10 or newer
python run.py --list          # algorithms, function, software nodes
python run.py --algo antipodal_grasp
python run.py --all --repeats 4
```

Copy the file of one algorithm together with `classic_kit.py`, and the files it imports, into your project. `bench.py` holds only the simulated
problems of the checks and small shared helpers.

## Layout

| Path | Content |
|---|---|
| `algorithms/NAME.py` | the algorithm, `INFO` (type, family, paper, function, nodes, inputs, outputs, origin, limits) and `check(seed)` |
| `algorithms/bench.py` | simulated robots, sensors and maps |
| `classic_kit.py`, `run.py` | shared helpers and runner, identical in all eight collections |
| `library_check.py`, `library_check.csv` | comparison with standard libraries; packages in `requirements-check.txt` |
| `catalog.csv`, `results/` | written by `python run.py --all --write` |
| `origin.csv` | algorithms that existed as single repositories, with the original result |
| `external.csv` | algorithms that need an external package or ROS 2, with a link to their repository |

## Origin

10 of the 26 algorithms come from single repositories of this organisation, which stay online with their first results.
On the original problem set 10 give the same value. See `origin.csv`.

## Comparison with standard libraries

Same input, this code against the package. It shows that the calculation is right on these inputs, not how well the method works.

| Code | Package | Compared quantity | Largest difference | Result |
|---|---|---|---:|---|
| `astar` | networkx 3.7 | path length (cells) | 7.11e-14 | agree |
| `dijkstra` | networkx 3.7 | path length (cells) | 7.11e-14 | agree |
| `hungarian` | scipy 1.18.1 | total cost (m) | 0.00e+00 | agree |
| `auction` | scipy 1.18.1 | extra cost (m) | 7.16e-02 | agree |
| `topp_ra` | toppra 0.6.11 | relative duration | 7.57e-09 | agree |
| `hybrid_astar` | ompl 2.0.3 | Dubins length (m) | 7.11e-15 | agree |
| `exponential_smoothing` | statsmodels 0.15.0 | errors of 240 h, forecast of 23 h (orders) | 1.07e-14 | agree |

The other algorithms have no library comparison yet; the comparators have no reference package.

## External packages

Not copied into this repository:

| Name | Package | First-pass check | Note |
|---|---|---|---|
| OMPL | ompl (Python wheel) | [PLAN_Classic_OMPL](https://github.com/Statera-Workshop/PLAN_Classic_OMPL): planning success 1 | rrt_connect.py is a small native version |
| Smac state lattice | Nav2 (ROS 2) | [PLAN_Classic_SmacLattice](https://github.com/Statera-Workshop/PLAN_Classic_SmacLattice): valid path rate 1 | hybrid_astar.py is the nearest native algorithm |
| BehaviorTree.CPP | behaviortree_cpp (C++) | [NAV_Exec_BehaviorTree](https://github.com/Statera-Workshop/NAV_Exec_BehaviorTree): trees with identical ticks 1 | behavior_tree.py is a small native version |
| MoveIt 2 | moveit (ROS 2) | [NAV_Exec_MoveIt2](https://github.com/Statera-Workshop/NAV_Exec_MoveIt2): valid plan rate 1 |  |

## Before use on a robot

Read `limits` in the file of the algorithm. The code has no real-time guarantee, no input checks and no safety function.

## Licence

MIT (see `LICENSE`), except the linear programs in `algorithms/orca.py`: a port of RVO2 under the Apache License 2.0. NumPy and SciPy are installed separately (BSD).
