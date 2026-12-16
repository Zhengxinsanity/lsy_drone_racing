import numpy as np
import pytest
from casadi import MX, Function, gradient
from scipy.interpolate import CubicSpline

from lsy_drone_racing.control import mpcc_controller
from lsy_drone_racing.control.mpcc_controller import MPCCConfig, MPCCController
from lsy_drone_racing.control.path_planning import PathConfig, PathPlanner


def _controller_for_environment_change() -> MPCCController:
    controller = MPCCController.__new__(MPCCController)
    controller._last_gate_positions = None
    controller._last_gate_quaternions = None
    controller._last_obstacle_positions = None
    controller._gate_detected_flags = np.zeros(2, dtype=bool)
    controller._gate_real_positions = np.full((2, 3), np.nan)
    return controller


def test_replans_only_when_observed_geometry_changes():
    controller = _controller_for_environment_change()
    obs = {
        "gates_visited": np.array([False, False]),
        "gates_pos": np.array([[0.0, 0.0, 0.7], [1.0, 0.0, 1.2]]),
        "gates_quat": np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]),
        "obstacles_pos": np.array([[0.5, 0.5, 1.55]]),
    }

    assert not controller._detect_environment_change(obs)

    obs["gates_visited"][0] = True
    assert not controller._detect_environment_change(obs)
    np.testing.assert_array_equal(controller._gate_real_positions[0], obs["gates_pos"][0])

    obs["gates_pos"][0, 0] += 0.1
    assert controller._detect_environment_change(obs)

    obs["gates_quat"][0, 2] = 0.1
    assert controller._detect_environment_change(obs)

    obs["obstacles_pos"][0, 1] += 0.1
    assert controller._detect_environment_change(obs)


def test_render_callback_draws_path_and_current_setpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = MPCCController.__new__(MPCCController)
    controller.arc_trajectory = CubicSpline(
        [0.0, 1.0],
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
    )
    controller.last_theta = 0.25
    drawn: dict[str, tuple] = {}

    def capture_line(
        sim: object, points: np.ndarray, rgba: tuple[float, ...]
    ) -> None:
        drawn["line"] = (sim, points, rgba)

    def capture_points(
        sim: object, points: np.ndarray, rgba: tuple[float, ...], size: float
    ) -> None:
        drawn["points"] = (sim, points, rgba, size)

    monkeypatch.setattr(mpcc_controller, "draw_line", capture_line)
    monkeypatch.setattr(mpcc_controller, "draw_points", capture_points)
    sim = object()

    controller.render_callback(sim)

    line_sim, trajectory_points, line_color = drawn["line"]
    point_sim, setpoint, point_color, point_size = drawn["points"]
    assert line_sim is sim
    assert point_sim is sim
    assert trajectory_points.shape == (150, 3)
    assert line_color == (0.0, 1.0, 0.0, 1.0)
    np.testing.assert_allclose(setpoint, [[0.25, 0.25, 0.25]])
    assert point_color == (1.0, 0.0, 0.0, 1.0)
    assert point_size == 0.02


def test_clearance_cost_penalizes_predictions_inside_obstacle_clearance():
    controller = MPCCController.__new__(MPCCController)
    position = MX.sym("position", 3)
    controller.px, controller.py, controller.pz = (position[i] for i in range(3))
    controller.obstacle_geometry = MX.sym("obstacle_geometry", 3)
    cost = Function(
        "clearance_cost",
        [position, controller.obstacle_geometry],
        [controller._build_clearance_cost()],
    )
    obstacle = np.array([4.0, 4.0, 0.26])
    assert float(cost([4.30, 4.0, 1.0], obstacle)) == 0.0
    assert float(cost([4.12, 4.0, 1.0], obstacle)) > 0.0


def test_faster_gate_exit_preserves_approach_limit():
    controller = MPCCController.__new__(MPCCController)
    controller.mpcc_cfg = MPCCConfig()
    arc = np.array([0.65, 1.0, 1.35])
    normal = np.full(len(arc), controller.mpcc_cfg.max_progress_speed)
    faster = normal.copy()
    controller._apply_gate_limit(normal, arc, 1.0, observed=True)
    controller._apply_gate_limit(faster, arc, 1.0, observed=True, faster_exit=True)
    np.testing.assert_array_equal(normal[:2], faster[:2])
    assert faster[-1] > normal[-1]


def test_bypass_speedup_requires_clearance_and_low_curvature():
    controller = MPCCController.__new__(MPCCController)
    controller.mpcc_cfg = MPCCConfig()
    controller.path_cfg = PathConfig()
    controller._cached_obstacles = np.array([[0.0, 0.0, 1.0]])
    controller._cached_gate_centers = np.array([[2.0, 0.0, 1.0]])
    controller._cached_obstacle_observed = np.array([True])
    points = np.array([[0.0, 0.30, 1.0], [0.0, 0.43, 1.0], [0.0, -0.43, 1.0]])
    curvature = np.array([0.3, 0.6, 2.4])
    normal_limits = np.full(3, controller.mpcc_cfg.max_progress_speed)
    boosted_limits = normal_limits.copy()
    controller._apply_obstacle_limits(normal_limits, points, controller._cached_obstacles)
    controller._apply_obstacle_limits(
        boosted_limits, points, controller._cached_obstacles, curvature,
    )
    np.testing.assert_array_equal(boosted_limits[[0, 2]], normal_limits[[0, 2]])
    assert boosted_limits[1] > normal_limits[1]

    controller._cached_obstacle_observed[0] = False
    unknown_limits = np.full(3, controller.mpcc_cfg.max_progress_speed)
    controller._apply_obstacle_limits(
        unknown_limits, points, controller._cached_obstacles, curvature,
    )
    np.testing.assert_array_equal(unknown_limits, normal_limits)


def test_sector_time_accounts_for_gate_visibility_and_obstacle_clearance():
    controller = MPCCController.__new__(MPCCController)
    controller.mpcc_cfg = MPCCConfig()
    controller.path_cfg = PathConfig()
    controller.path_planner = PathPlanner(controller.path_cfg)
    x = np.linspace(-1.2, 1.2, 81)
    points = np.column_stack((x, np.zeros_like(x), np.ones_like(x)))
    gates = np.array([[-0.6, 0.0, 1.0], [0.6, 0.0, 1.0]])
    curvature = np.zeros_like(x)
    clear = np.empty((0, 3))
    confirmed = np.array([True, True])

    nominal = controller._estimate_sector_time(points, curvature, gates, confirmed, clear)
    unobserved = controller._estimate_sector_time(
        points, curvature, gates, np.array([True, False]), clear
    )
    near_obstacle = controller._estimate_sector_time(
        points, curvature, gates, confirmed, np.array([[0.0, 0.32, 1.0]])
    )
    assert nominal < unobserved
    assert nominal < near_obstacle


def test_stall_replan_requires_sustained_loss_of_flight_and_path_progress():
    controller = MPCCController.__new__(MPCCController)
    controller.mpcc_cfg = MPCCConfig(stall_replan_time=0.5)
    controller._ctrl_freq = 10
    controller._stalled_ticks = 0
    controller._u_warm = [np.zeros(5)]

    for _ in range(4):
        assert not controller._path_is_stalled(np.zeros(3))
    assert not controller._path_is_stalled(np.array([0.4, 0.0, 0.0]))
    controller._u_warm[0][4] = 1.0
    assert not controller._path_is_stalled(np.zeros(3))
    controller._u_warm[0][4] = 0.0
    for _ in range(4):
        assert not controller._path_is_stalled(np.zeros(3))
    assert controller._path_is_stalled(np.zeros(3))


def test_speed_cost_distinguishes_progress_reward_and_physical_speed_limit():
    controller = MPCCController.__new__(MPCCController)
    controller.mpcc_cfg = MPCCConfig(q_sync=0.0, q_slip=0.0)
    controller.model_traj_length = 0.1
    controller.model_arc_step = 0.05
    controller.px, controller.py, controller.pz = (
        MX.sym(name) for name in ("px", "py", "pz")
    )
    controller.vx, controller.vy, controller.vz = (
        MX.sym(name) for name in ("vx", "vy", "vz")
    )
    controller.roll, controller.pitch, controller.yaw = (
        MX.sym(name) for name in ("roll", "pitch", "yaw")
    )
    controller.df_cmd, controller.dr_cmd, controller.dp_cmd, controller.dy_cmd = (
        MX.sym(name) for name in ("df", "dr", "dp", "dy")
    )
    controller.v_theta_cmd = MX.sym("v_theta_cmd")
    controller.theta = MX.sym("theta")
    controller.pd_list = MX.sym("pd_list", 6)
    controller.tp_list = MX.sym("tp_list", 6)
    controller.qc_dyn = MX.sym("qc_dyn", 2)
    controller.qc_obs = MX.sym("qc_obs", 2)
    controller.v_ref_list = MX.sym("v_ref_list", 2)

    cost = controller._build_cost_expression()
    speed_gradient = Function(
        "speed_gradient",
        [
            controller.px,
            controller.py,
            controller.pz,
            controller.vx,
            controller.vy,
            controller.vz,
            controller.roll,
            controller.pitch,
            controller.yaw,
            controller.df_cmd,
            controller.dr_cmd,
            controller.dp_cmd,
            controller.dy_cmd,
            controller.v_theta_cmd,
            controller.theta,
            controller.pd_list,
            controller.tp_list,
            controller.qc_dyn,
            controller.qc_obs,
            controller.v_ref_list,
        ],
        [gradient(cost, controller.v_theta_cmd), gradient(cost, controller.vx)],
    )
    arguments = [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        np.zeros(6),
        np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        np.array([0.4, 0.4]),
        np.zeros(2),
        np.full(2, controller.mpcc_cfg.max_progress_speed),
    ]

    gate_only_slope, physical_slope = map(float, speed_gradient(*arguments))
    arguments[-2] = np.full(2, 0.2)
    obstacle_slope, _ = map(float, speed_gradient(*arguments))

    assert gate_only_slope == pytest.approx(-controller.mpcc_cfg.mu_speed)
    assert obstacle_slope > gate_only_slope
    assert physical_slope == pytest.approx(0.0)

    # The predicted speed exceeds the reference by 0.5 m/s near a gate.
    arguments[3] = 3.5
    arguments[-2] = np.zeros(2)
    arguments[-1] = np.full(2, 3.0)
    _, gate_braking_slope = map(float, speed_gradient(*arguments))
    assert gate_braking_slope == pytest.approx(0.4 * controller.mpcc_cfg.q_tangent_speed_cap)

    arguments[-3] = np.zeros(2)
    _, clear_braking_slope = map(float, speed_gradient(*arguments))
    assert clear_braking_slope == pytest.approx(0.0)

    # Speed protection also acts on lateral motion away from gates and obstacles.
    arguments[3] = 3.0
    arguments[4] = 2.4
    actual_speed = np.hypot(arguments[3], arguments[4])
    guard_speed = controller.mpcc_cfg.vel_bounds[1] - controller.mpcc_cfg.speed_guard_margin
    expected_slope = (
        2 * controller.mpcc_cfg.q_speed_guard * (actual_speed - guard_speed)
        * arguments[3] / actual_speed
    )
    _, overspeed_slope = map(float, speed_gradient(*arguments))
    assert overspeed_slope == pytest.approx(expected_slope)

    arguments[-1] = np.full(2, 4.25)
    _, open_track_slope = map(float, speed_gradient(*arguments))
    assert 0.0 < open_track_slope < overspeed_slope

    arguments[-3] = np.full(2, 0.4)
    _, gate_approach_slope = map(float, speed_gradient(*arguments))
    assert gate_approach_slope == pytest.approx(overspeed_slope)
