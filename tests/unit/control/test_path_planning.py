import numpy as np

from lsy_drone_racing.control.path_planning import PathConfig, PathPlanner


def test_obstacle_avoidance_detours_when_path_crosses_obstacle_head_on():
    planner = PathPlanner(PathConfig(safety_distance=0.3, obstacle_clearance_margin=0.02))
    waypoints = np.array([[-1.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
    obstacle = np.array([[0.0, 0.0, 1.0]])

    _, adjusted_waypoints = planner.avoid_obstacles(
        waypoints,
        obstacle,
        trajectory_duration=30.0,
        sampling_freq=50.0,
    )
    trajectory = planner.create_spline(30.0, adjusted_waypoints)
    samples = np.linspace(trajectory.x[0], trajectory.x[-1], 5000)
    minimum_clearance = np.linalg.norm(
        trajectory(samples)[:, :2] - obstacle[0, :2],
        axis=1,
    ).min()

    assert minimum_clearance >= planner.config.safety_distance
    assert minimum_clearance < planner.config.safety_distance + 0.05


def test_obstacle_avoidance_handles_nearby_obstacles():
    planner = PathPlanner(PathConfig(safety_distance=0.15))
    waypoints = np.array([[-1.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
    obstacles = np.array([[-0.2, 0.0, 1.0], [0.2, 0.0, 1.0]])

    _, adjusted_waypoints = planner.avoid_obstacles(
        waypoints,
        obstacles,
        trajectory_duration=30.0,
        sampling_freq=50.0,
    )
    trajectory = planner.create_spline(30.0, adjusted_waypoints)
    samples = np.linspace(trajectory.x[0], trajectory.x[-1], 5000)
    path = trajectory(samples)
    clearances = [
        np.linalg.norm(path[:, :2] - obstacle[:2], axis=1).min()
        for obstacle in obstacles
    ]

    assert min(clearances) >= planner.config.safety_distance


def test_obstacle_avoidance_honors_per_obstacle_clearance():
    planner = PathPlanner(PathConfig(safety_distance=0.3, obstacle_clearance_margin=0.02))
    waypoints = np.array([[-1.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
    obstacle = np.array([[0.0, 0.0, 1.0]])

    _, adjusted_waypoints = planner.avoid_obstacles(
        waypoints,
        obstacle,
        trajectory_duration=30.0,
        sampling_freq=50.0,
        obstacle_safety_distances=np.array([0.45]),
    )
    trajectory = planner.create_spline(30.0, adjusted_waypoints)
    samples = np.linspace(trajectory.x[0], trajectory.x[-1], 5000)
    minimum_clearance = np.linalg.norm(
        trajectory(samples)[:, :2] - obstacle[0, :2],
        axis=1,
    ).min()

    assert minimum_clearance >= 0.45
    assert minimum_clearance < 0.5


def test_gate_side_bar_obstacles_leave_the_gate_center_open():
    planner = PathPlanner(PathConfig(gate_bar_clearance=0.14))
    gate_position = np.array([[0.0, 0.0, 1.0]])
    gate_quaternion = np.array([[0.0, 0.0, 0.0, 1.0]])
    obs = {
        "pos": np.array([-1.0, 0.0, 1.0]),
        "gates_pos": gate_position,
        "gates_quat": gate_quaternion,
        "obstacles_pos": np.empty((0, 3)),
        "gate_frame_positions": gate_position,
        "gate_frame_quaternions": gate_quaternion,
    }

    result = planner.plan_trajectory(
        obs,
        trajectory_duration=3.0,
        sampling_freq=20.0,
        for_mpcc=False,
    )
    trajectory_points = result.spline(np.linspace(0.0, 3.0, 1000))
    minimum_bar_clearance = np.linalg.norm(
        trajectory_points[:, None, :] - result.obstacle_positions[None, :, :],
        axis=2,
    ).min()
    minimum_gate_center_distance = np.linalg.norm(
        trajectory_points - gate_position[0],
        axis=1,
    ).min()

    assert minimum_bar_clearance >= planner.config.gate_bar_clearance
    assert minimum_gate_center_distance < 0.01


def test_obstacle_3d_mask_uses_vertical_clearance():
    planner = PathPlanner(PathConfig(safety_distance=0.14))
    waypoints = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    obstacle = np.array([[0.0, 0.0, 0.0]])

    _, adjusted_waypoints = planner.avoid_obstacles(
        waypoints,
        obstacle,
        trajectory_duration=3.0,
        sampling_freq=20.0,
        obstacle_3d_mask=np.array([True]),
    )
    trajectory = planner.create_spline(3.0, adjusted_waypoints)
    samples = trajectory(np.linspace(0.0, 3.0, 1000))
    minimum_clearance = np.linalg.norm(samples - obstacle[0], axis=1).min()

    assert minimum_clearance >= planner.config.safety_distance


def test_add_detour_waypoints_avoids_premature_gate_plane_crossing():
    planner = PathPlanner(PathConfig(num_intermediate_points=3))
    gate_positions = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    gate_normals = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    gate_y_axes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    gate_z_axes = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    waypoints = planner.generate_waypoints(
        np.array([1.5, -1.0, 0.0]),
        gate_positions,
        gate_normals,
    )

    adjusted = planner.add_detour_waypoints(
        waypoints,
        gate_positions,
        gate_normals,
        gate_y_axes,
        gate_z_axes,
    )

    assert any(np.allclose(point, [0.0, 0.65, 0.0]) for point in adjusted)
    np.testing.assert_allclose(
        planner._debug_info["gate_approach_detours"][0]["detour_waypoint"],
        [0.0, 0.65, 0.0],
    )

    trajectory = planner.create_spline(30.0, adjusted)
    samples = trajectory(np.linspace(0.0, 30.0, 20_001))
    crossings = []
    for before, after in zip(samples[:-1], samples[1:]):
        if before[0] * after[0] < 0:
            alpha = -before[0] / (after[0] - before[0])
            crossings.append(before + alpha * (after - before))

    assert len(crossings) == 2
    assert abs(crossings[0][1]) >= 0.45
    np.testing.assert_allclose(crossings[1], [0.0, 0.0, 0.0], atol=1e-3)
