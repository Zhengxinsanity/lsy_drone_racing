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


def test_speed_cost_does_not_slow_at_gates_but_still_slows_near_obstacles():
    controller = MPCCController.__new__(MPCCController)
    controller.mpcc_cfg = MPCCConfig()
    controller.model_traj_length = 0.1
    controller.model_arc_step = 0.05
    controller.px, controller.py, controller.pz = (
        MX.sym(name) for name in ("px", "py", "pz")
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

    cost = controller._build_cost_expression()
    speed_gradient = Function(
        "speed_gradient",
        [
            controller.px,
            controller.py,
            controller.pz,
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
        ],
        [gradient(cost, controller.v_theta_cmd)],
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
        1.0,
        0.0,
        np.zeros(6),
        np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        np.array([0.4, 0.4]),
        np.zeros(2),
    ]

    gate_only_slope = float(speed_gradient(*arguments))
    arguments[-1] = np.full(2, 0.2)
    obstacle_slope = float(speed_gradient(*arguments))

    assert gate_only_slope == pytest.approx(-controller.mpcc_cfg.mu_speed)
    assert obstacle_slope > gate_only_slope
