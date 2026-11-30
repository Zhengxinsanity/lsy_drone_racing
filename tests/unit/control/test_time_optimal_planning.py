"""Checks for deterministic uncertainty margins and online path repair."""

import numpy as np

from lsy_drone_racing.control.path_planning import PathPlanner
from lsy_drone_racing.control.time_optimal_planning import TimeOptimalPlanner


def observation():
    center = np.array([[1.4, 0.0, 1.0]])
    quaternion = np.array([[0.0, 0.0, 0.0, 1.0]])
    return {
        "pos": np.array([-1.4, 0.0, 1.0]),
        "vel": np.zeros(3),
        "gates_pos": center,
        "gates_quat": quaternion,
        "gate_frame_positions": center.copy(),
        "gate_frame_quaternions": quaternion.copy(),
        "path_position_bounds": np.array([[-2.6, 2.6], [-2.0, 1.8], [-0.1, 2.0]]),
        "obstacles_pos": np.empty((0, 3)),
        "obstacles_visited": np.empty(0, dtype=bool),
        "gate_sequence_observed": np.ones(1, dtype=bool),
    }


def test_nominal_obstacle_requires_more_clearance():
    planner = TimeOptimalPlanner(PathPlanner(), uncertainty_margin=0.05)
    obs = observation()
    obs["obstacles_pos"] = np.array([[0.0, 0.33, 1.0]])
    obs["obstacles_visited"] = np.array([False])
    section = np.column_stack((np.linspace(-1, 1, 99), np.zeros(99), np.ones(99)))
    np.testing.assert_allclose(planner.obstacle_radii(obs), [0.35])
    assert not planner.clear(section, obs)
    obs["obstacles_visited"][0] = True
    assert planner.clear(section, obs)


def test_local_repair_preserves_straight_route_when_obstacle_is_clear():
    planner = PathPlanner()
    repair = TimeOptimalPlanner(planner)
    obs = observation()
    reference = planner.plan_trajectory(obs)
    obs["obstacles_pos"] = np.array([[0.0, 0.6, 1.0]])
    obs["obstacles_visited"] = np.array([True])
    result = repair.local_repair(obs, reference, 0.0, 0, obs["gates_quat"])

    assert result is not None
    np.testing.assert_allclose(result.waypoints[:, 1], 0.0, atol=1e-8)
    np.testing.assert_allclose(result.waypoints[0], obs["pos"])
    assert len(result.gate_thetas) == 1


def test_local_gate_correction_follows_new_reported_center():
    planner = PathPlanner()
    repair = TimeOptimalPlanner(planner)
    obs = observation()
    reference = planner.plan_trajectory(obs)
    obs["gates_pos"] = obs["gates_pos"] + np.array([0, 0.06, 0])
    obs["gate_frame_positions"] = obs["gates_pos"]
    result = repair.local_repair(obs, reference, 0.0, 0, obs["gates_quat"])

    assert result is not None
    np.testing.assert_allclose(result.arc_spline(result.gate_thetas[0]), obs["gates_pos"][0], atol=0.015)


def test_obstacle_on_centerline_requires_a_bypass():
    planner = PathPlanner()
    repair = TimeOptimalPlanner(planner)
    obs = observation()
    reference = planner.plan_trajectory(obs)
    obs["obstacles_pos"] = np.array([[0.0, 0.0, 1.0]])
    obs["obstacles_visited"] = np.ones(1, dtype=bool)
    result = repair.local_repair(obs, reference, 0.0, 0, obs["gates_quat"])

    assert result is not None
    points = result.arc_spline(np.linspace(0, result.arc_spline.x[-1], 501))
    assert repair.clear(points, obs)
    assert np.max(np.abs(points[:, 1])) >= 0.30


def test_preflight_join_keeps_the_original_first_gate_approach():
    planner = PathPlanner()
    repair = TimeOptimalPlanner(planner)
    obs = observation()
    obs["gates_pos"] = np.array([[0.0, 0.0, 1.0], [1.5, 0.0, 1.0]])
    obs["gates_quat"] = np.tile(obs["gates_quat"], (2, 1))
    obs["gate_frame_positions"] = obs["gates_pos"]
    obs["gate_frame_quaternions"] = obs["gates_quat"]
    obs["gate_sequence_observed"] = np.ones(2, dtype=bool)
    reference = planner.plan_trajectory(obs)
    x = np.linspace(-1.4, 1.92, 251)
    y = np.where((x > 0) & (x < 1.5), 0.06 * np.sin(np.pi * x / 1.5)**2, 0.0)
    alternate = repair._make_result(np.column_stack((x, y, np.ones_like(x))), obs, reference)
    assert alternate is not None
    combined = repair._join_takeoff(reference, alternate, obs)
    assert combined is not None
    before_first = combined.arc_spline(np.linspace(0, combined.gate_thetas[0] - 0.1, 30))
    np.testing.assert_allclose(before_first[:, 1], 0.0, atol=1e-7)
    assert len(combined.gate_thetas) == 2
