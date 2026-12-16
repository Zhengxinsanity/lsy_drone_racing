import numpy as np
from scipy.interpolate import CubicSpline

from lsy_drone_racing.control.path_planning import PathConfig, PathPlanner


def test_speed_profile_spreads_braking_and_acceleration_away_from_local_limit():
    planner = PathPlanner()
    arc = np.arange(5, dtype=float)
    spline = CubicSpline(arc, np.column_stack([arc, np.zeros((len(arc), 2))]))

    speeds = planner.compute_speed_profile(
        spline, arc, np.array([10, 10, 1, 10, 10]), 3.0, 1.0, 2.0
    )

    np.testing.assert_allclose(speeds**2, [9.0, 5.0, 1.0, 3.0, 5.0])


def test_repeated_gate_has_distinct_progress_coordinates():
    planner = PathPlanner()
    arc = np.arange(7, dtype=float)
    points = np.array([
        [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
    ])
    spline = CubicSpline(arc, points)

    gate_thetas, _ = planner.get_gate_parameters(spline, points[[1, 3, 5]])

    np.testing.assert_allclose(gate_thetas, [1.0, 3.0, 5.0])


def test_terminal_extension_preserves_path_and_tangent():
    class SplineWithBackend(CubicSpline):
        pass

    planner = PathPlanner()
    arc = np.array([0.0, 0.5, 1.0])
    points = np.column_stack([arc, arc**2, np.zeros(len(arc))])
    spline = SplineWithBackend(arc, points, extrapolate=False)
    spline.backend_namespace = np

    extended = planner.extend_spline(spline, 0.25)

    assert spline.x[-1] == 1.0
    assert extended.extrapolate is False
    assert extended.x[-1] == 1.25
    np.testing.assert_allclose(extended(arc), spline(arc))
    np.testing.assert_allclose(extended(1.25), spline(1.0) + 0.25 * spline(1.0, 1))


def test_finish_runout_is_extended_only_when_clear():
    planner = PathPlanner()
    obs = {
        "pos": np.array([-1.0, 0.0, 1.0]),
        "gates_pos": np.array([[0.0, 0.0, 1.0]]),
        "gates_quat": np.array([[0.0, 0.0, 0.0, 1.0]]),
        "obstacles_pos": np.empty((0, 3)),
        "final_gate_observed": True,
    }
    clear = planner.plan_trajectory(obs, mpcc_extension_length=0.25)
    obs["obstacles_pos"] = np.array([[1.05, 0.0, 1.0]])
    blocked = planner.plan_trajectory(obs, mpcc_extension_length=0.25)

    np.testing.assert_allclose(clear.arc_spline.x[-1] - clear.total_length, 0.70)
    np.testing.assert_allclose(blocked.arc_spline.x[-1] - blocked.total_length, 0.25)


def test_final_turn_candidates_keep_the_penultimate_gate_crossing_centered(monkeypatch):
    planner = PathPlanner()
    centers = np.array([[0.0, 0.0, 1.0], [-2.0, 1.0, 1.0]])
    normals = np.tile([1.0, 0.0, 0.0], (2, 1))
    waypoints = planner.generate_waypoints(np.array([-1.0, 0.0, 1.0]), centers, normals)

    def pick_tilted_turn(start, end, preferred, candidates, *args):
        return candidates[0] if preferred.ndim == 2 else preferred

    monkeypatch.setattr(planner, "_select_detour", pick_tilted_turn)
    result = planner.add_detour_waypoints(
        waypoints, centers, normals, np.tile([0.0, 1.0, 0.0], (2, 1)),
        np.tile([0.0, 0.0, 1.0], (2, 1)), obstacle_positions=np.empty((0, 3)),
    )

    np.testing.assert_array_equal(result[2], centers[0])
    assert result[1, 0] < centers[0, 0] < result[3, 0]
    assert not np.allclose(result[3], waypoints[3])


def test_shortcut_below_another_gate_avoids_its_stand():
    planner = PathPlanner()
    identity = np.array([[0.0, 0.0, 0.0, 1.0]])
    obs = {
        "pos": np.array([-1.0, 0.0, 0.65]),
        "gates_pos": np.array([[1.5, 0.0, 0.65]]),
        "gates_quat": identity,
        "obstacles_pos": np.empty((0, 3)),
        "gate_frame_positions": np.array([[0.0, 0.0, 1.2]]),
        "gate_frame_quaternions": identity,
    }

    result = planner.plan_trajectory(obs, trajectory_duration=3.0)
    points = result.arc_spline(np.linspace(0.0, result.total_length, 2000))

    assert np.linalg.norm(points[:, :2], axis=1).min() >= 0.22


def test_gate_detour_selects_clear_side_when_preferred_side_is_blocked():
    planner = PathPlanner()
    preferred = np.array([0.0, -0.65, 1.0])
    alternate = np.array([0.0, 0.65, 1.0])
    selected = planner._select_detour(
        [np.array([-1.0, 0.0, 1.0])],
        [np.array([1.0, 0.0, 1.0])],
        preferred,
        np.array([alternate]),
        preferred[None, :],
        clearances=None,
        use_3d=None,
        position_bounds=None,
    )
    np.testing.assert_array_equal(selected, alternate)


def test_sector_time_scoring_can_replace_a_blocked_turn_with_a_clear_one():
    planner = PathPlanner()
    blocked = np.array([0.0, 0.0, 1.0])
    clear = np.array([0.0, 0.85, 1.0])
    scored = []

    def estimate_time(points, curvature):
        scored.append(points)
        return 1.0

    selected = planner._select_detour(
        [np.array([-1.0, 0.0, 1.0])],
        [np.array([1.0, 0.0, 1.0])],
        blocked,
        np.array([[0.0, 0.15, 1.0], clear]),
        blocked[None, :],
        None,
        None,
        None,
        refine_clear_corridor=True,
        estimate_time=estimate_time,
    )
    np.testing.assert_array_equal(selected, clear)
    assert len(scored) == 1


def test_adjacent_gate_shaping_preserves_unconfirmed_gate_and_crossing_centers(monkeypatch):
    planner = PathPlanner()
    centers = np.array([[0.0, 0.0, 1.0], [2.0, 1.0, 1.0]])
    normals = np.tile([1.0, 0.0, 0.0], (2, 1))
    waypoints = planner.generate_waypoints(np.array([-1.0, -1.0, 1.0]), centers, normals)

    def select(start, end, reference, alternatives, *args, **kwargs):
        assert alternatives.shape[1:] == (6, 3)
        return alternatives[1]

    monkeypatch.setattr(planner, "_select_detour", select)
    shaped = planner._shape_gate_chain(
        waypoints, centers, normals, np.array([True, False]), np.empty((0, 3)),
        None, None, None,
    )

    np.testing.assert_array_equal(shaped[[2, 5]], centers)
    np.testing.assert_array_equal(shaped[4:], waypoints[4:])
    assert shaped[1, 0] == waypoints[1, 0]
    assert not np.allclose(shaped[3], waypoints[3])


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


def test_smooth_bypass_reduces_curvature_and_estimated_time_at_the_same_clearance():
    waypoints = np.array([[-1.2, 0.0, 1.0], [1.2, 0.0, 1.0]])
    obstacles = np.array([[0.0, 0.0, 1.0]])
    metrics = []
    for smooth in (False, True):
        planner = PathPlanner(PathConfig(smooth_obstacle_detours=smooth))
        _, adjusted = planner.avoid_obstacles(waypoints, obstacles, sampling_freq=65.0)
        curve = planner.reparametrize_by_arclength(planner.create_spline(30.0, adjusted))
        arc = np.linspace(0.0, curve.x[-1], 401)
        clearance = np.linalg.norm(curve(arc)[:, :2], axis=1).min()
        curvature = planner.compute_curvature(curve, arc).max()
        speeds = planner.compute_speed_profile(curve, arc, np.full(len(arc), 3.5), 7.8, 3.5, 4.2)
        time = np.sum(2 * np.diff(arc) / (speeds[1:] + speeds[:-1]))
        metrics.append((clearance, curvature, time))

    legacy, smooth = metrics
    assert smooth[0] >= 0.30
    assert smooth[1] < legacy[1] * 0.5
    assert smooth[2] < legacy[2]


def test_isolated_obstacle_bypass_has_lower_peak_curvature_at_same_clearance():
    planner = PathPlanner()
    waypoints = np.array([[-2.6, 0.0, 1.0], [2.6, 0.0, 1.0]])
    obstacle = np.array([[0.0, 0.0, 1.0]])
    distant_gates = np.array([[-3.0, 0.0, 1.0], [3.0, 0.0, 1.0]])
    peaks = []
    clearances = []
    for protected in (None, distant_gates):
        _, adjusted = planner.avoid_obstacles(
            waypoints, obstacle, sampling_freq=65.0, protected_positions=protected,
        )
        curve = planner.create_spline(30.0, adjusted)
        samples = np.linspace(curve.x[0], curve.x[-1], 4001)
        peaks.append(planner.compute_curvature(curve, samples).max())
        clearances.append(np.linalg.norm(curve(samples)[:, :2], axis=1).min())

    assert peaks[1] < 0.8 * peaks[0]
    assert min(clearances) >= planner.config.safety_distance
    np.testing.assert_allclose(clearances[1], clearances[0], atol=0.002)


def test_isolated_bypass_does_not_expand_near_a_previously_passed_frame():
    planner = PathPlanner()
    waypoints = np.array([[-2.6, 0.0, 1.0], [2.6, 0.0, 1.0]])
    obstacle_and_frame = np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 0.0]])
    use_3d = np.array([False, True])
    _, reference = planner.avoid_obstacles(
        waypoints, obstacle_and_frame, obstacle_3d_mask=use_3d,
    )
    _, guarded = planner.avoid_obstacles(
        waypoints, obstacle_and_frame, obstacle_3d_mask=use_3d,
        protected_positions=np.array([[3.0, 0.0, 1.0]]),
    )
    np.testing.assert_allclose(guarded, reference)


def test_smooth_bypass_keeps_original_avoidance_near_a_gate():
    planner = PathPlanner()
    waypoints = np.array([[-1.2, 0.0, 1.0], [1.2, 0.0, 1.0]])
    obstacles = np.array([[0.0, 0.0, 1.0]])
    gates = np.array([[0.65, 0.0, 1.0]])
    _, legacy = planner.avoid_obstacles(waypoints, obstacles, smooth_detours=False)
    _, protected = planner.avoid_obstacles(waypoints, obstacles, protected_positions=gates)
    np.testing.assert_allclose(protected, legacy)


def test_smooth_bypass_does_not_start_inside_the_reserved_prefix():
    planner = PathPlanner()
    waypoints = np.array([[-1.2, 0.0, 1.0], [1.2, 0.0, 1.0]])
    obstacles = np.array([[0.0, 0.0, 1.0]])
    _, legacy = planner.avoid_obstacles(waypoints, obstacles, smooth_detours=False)
    _, protected = planner.avoid_obstacles(waypoints, obstacles, retain_prefix=0.5)
    np.testing.assert_allclose(protected, legacy)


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


def test_detour_compares_required_time_saving_against_original():
    planner = PathPlanner()
    preferred = np.array([0.0, 1.0, 1.0])
    candidates = np.array([[0.0, 0.48, 1.0], [0.0, 0.42, 1.0]])

    selected = planner._select_detour(
        [np.array([-1.0, 0.0, 1.0])],
        [np.array([1.0, 0.0, 1.0])],
        preferred,
        candidates,
        np.empty((0, 3)),
        None,
        None,
        None,
        min_savings=0.1,
    )

    np.testing.assert_array_equal(selected, candidates[1])


def test_late_gate_correction_begins_before_the_original_entry(monkeypatch):
    planner = PathPlanner()
    original = planner.add_detour_waypoints
    gate_entries = []

    def record_entry(waypoints, *args, **kwargs):
        gate_entries.append(waypoints[1].copy())
        return original(waypoints, *args, **kwargs)

    monkeypatch.setattr(planner, "add_detour_waypoints", record_entry)
    obs = {
        "pos": np.array([-0.66, 0.2, 1.0]),
        "vel": np.array([1.6, 0.0, 0.0]),
        "gates_pos": np.array([[0.0, 0.0, 1.0]]),
        "gates_quat": np.array([[0.0, 0.0, 0.0, 1.0]]),
        "gate_sequence_observed": np.array([True]),
        "obstacles_pos": np.empty((0, 3)),
    }
    planner.plan_trajectory(obs)
    planner.plan_trajectory({**obs, "gate_sequence_observed": np.array([False])})
    planner.plan_trajectory({**obs, "vel": np.array([1.6, -0.48, 0.0])})

    assert gate_entries[0][0] > gate_entries[1][0]
    np.testing.assert_allclose(gate_entries[0][1:], [0.0, 1.0])
    np.testing.assert_allclose(gate_entries[1], gate_entries[2])


def test_replan_retains_aligned_momentum_before_a_distant_gate(monkeypatch):
    planner = PathPlanner()
    initial = np.array([-1.0, 0.0, 1.0])
    obs = {
        "pos": initial,
        "vel": np.array([2.0, 0.25, 0.0]),
        "gates_pos": np.array([[1.0, 0.0, 1.0]]),
        "gates_quat": np.array([[0.0, 0.0, 0.0, 1.0]]),
        "gate_sequence_observed": np.array([False]),
        "obstacles_pos": np.empty((0, 3)),
    }
    original = planner.avoid_obstacles
    paths = []

    def record_path(waypoints, obstacles, **kwargs):
        paths.append(waypoints)
        return original(waypoints, obstacles, **kwargs)

    monkeypatch.setattr(planner, "avoid_obstacles", record_path)
    planner.plan_trajectory(obs)
    aligned = paths[-1]
    np.testing.assert_allclose(aligned[1], initial + 0.16 * obs["vel"])

    planner.plan_trajectory({**obs, "vel": np.array([0.0, 2.0, 0.0])})
    np.testing.assert_allclose(aligned[2:], paths[-1][1:])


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


def test_planning_reduces_clearance_only_for_isolated_observed_obstacles(monkeypatch):
    planner = PathPlanner(PathConfig(observed_obstacle_clearance_reduction=0.04))
    gate_position = np.array([[0.0, 0.0, 1.0]])
    gate_quaternion = np.array([[0.0, 0.0, 0.0, 1.0]])
    avoid_obstacles = planner.avoid_obstacles
    clearances = []

    def record_clearance(*args, **kwargs):
        clearances.append(kwargs["obstacle_safety_distances"])
        return avoid_obstacles(*args, **kwargs)

    monkeypatch.setattr(planner, "avoid_obstacles", record_clearance)
    obs = {
        "pos": np.array([-1.0, 0.0, 1.0]),
        "gates_pos": gate_position,
        "gates_quat": gate_quaternion,
        "obstacles_pos": np.array([
            [-0.5, 1.65, 1.0], [-0.5, -1.0, 1.0], [0.10, 0.52, 1.0],
            [-2.0, -1.0, 1.0], [-2.32, -1.0, 1.0],
        ]),
        "obstacles_visited": np.array([True, False, True, True, True]),
        "gate_frame_positions": gate_position,
        "gate_frame_quaternions": gate_quaternion,
    }
    planner.plan_trajectory(obs)

    obstacle_clearance = planner.config.safety_distance
    np.testing.assert_allclose(clearances[0][:6], [
        obstacle_clearance - planner.config.observed_obstacle_clearance_reduction,
        obstacle_clearance + planner.config.unobserved_obstacle_margin,
        obstacle_clearance,
        obstacle_clearance,
        obstacle_clearance,
        planner.config.gate_bar_clearance,
    ])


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
