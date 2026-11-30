import numpy as np
import pytest
from casadi import MX, Function, gradient
from scipy.interpolate import CubicSpline

from lsy_drone_racing.control import mpcc_controller
from lsy_drone_racing.control.mpcc_controller import MPCCConfig, MPCCController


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
