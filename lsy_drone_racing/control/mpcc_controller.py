"""
MPCC Controller for Drone Racing

Features:
- Model Predictive Contouring Control (MPCC) using acados
- Modular path planning via path_planning module
- Dynamic replanning when environment changes
- Configurable speed/stability trade-offs
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional
from dataclasses import dataclass

import numpy as np
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
from casadi import MX, cos, sin, vertcat, dot, DM, sqrt, fmax, floor, if_else
from crazyflow.sim.visualize import draw_line, draw_points
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

# Import path planning module
from lsy_drone_racing.control.path_planning import PathPlanner, PathConfig
from lsy_drone_racing.control.time_optimal_planning import TimeOptimalPlanner

# Import drone racing framework
from crazyflow.dynamics import Dynamics, load_params
from lsy_drone_racing.control import Controller

if TYPE_CHECKING:
    from crazyflow import Sim
    from numpy.typing import NDArray


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class MPCCConfig:
    """Configuration for MPCC controller."""
    # MPC Horizon
    N_horizon: int = 35                    # 0.02 s per node at the Level 3 control rate
    T_horizon: float = 0.7                 # Horizon time (seconds)
    
    # Arc-length model
    model_arc_step: float = 0.05            # Arc length discretization
    model_traj_length: float = 30.0         # Trajectory length in model
    
    # Cost function weights (tunable for speed/stability trade-off)
    # Higher values = more tracking accuracy (stability)
    # Lower values = more speed
    q_lag: float = 80.0                    # Lag error weight
    q_lag_peak: float = 500.0              # Lag error weight at gates
    q_contour: float = 120.0               # Contour error weight
    q_contour_peak: float = 1800.0         # Contour error weight near gates and obstacles
    q_attitude: float = 1.0                # Attitude regularization
    
    # Control smoothness
    r_thrust: float = 0.14                  # Thrust rate penalty
    r_roll: float = 0.17                    # Roll rate penalty
    r_pitch: float = 0.17                   # Pitch rate penalty
    r_yaw: float = 0.50                    # Yaw rate penalty
    
    # Speed incentive
    mu_speed: float = 30.0
    w_speed_obstacle: float = 6.0
    q_sync: float = 6.0
    q_slip: float = 3.0
    q_speed_cap: float = 20.0
    q_tangent_speed_cap: float = 65.0
    q_speed_guard: float = 800.0
    speed_guard_margin: float = 0.50
    speed_error_gain: float = 35.0         # Brake if the prediction is off the racing line
    max_progress_speed: float = 4.25
    max_gate_speed: float = 1.72
    max_observed_gate_speed: float = 2.58
    max_finish_gate_speed: float = 2.8
    min_clearance_speed: float = 1.65
    lateral_accel: float = 9.8
    forward_accel: float = 5.2
    braking_accel: float = 5.1
    
    # Safety bounds
    pos_bounds: tuple = (
        (-2.6, 2.6),                        # X bounds
        (-2.0, 1.8),                        # Y bounds
        (-0.1, 2.0),                        # Z bounds
    )
    vel_bounds: tuple = (-1.0, 4.2)         # Velocity bounds (m/s)
    
    # Path planning
    planned_duration: float = 30.0          # Nominal trajectory duration
    terminal_extension: float = 0.25
    replan_delay_ticks: int = 2
    stall_replan_time: float = 0.36
    
    # Logging settings
    log_interval: int = 100                 # Print debug info every N ticks


# =============================================================================
# MPCC Controller
# =============================================================================

class MPCCController(Controller):
    """
    Model Predictive Contouring Control for Drone Racing.
    
    This controller optimizes both tracking accuracy and progress speed
    along a pre-planned trajectory using nonlinear MPC.
    """
    
    def __init__(
        self,
        obs: dict[str, NDArray[np.floating]],
        info: dict,
        config: dict,
        mpcc_config: Optional[MPCCConfig] = None,
        path_config: Optional[PathConfig] = None
    ):
        """
        Initialize the MPCC controller.
        
        Args:
            obs: Initial observation.
            info: Initial environment info.
            config: Race configuration.
            mpcc_config: MPCC configuration. Uses defaults if None.
            path_config: Path planning configuration. Uses defaults if None.
        """
        super().__init__(obs, info, config)
        
        # Configurations
        self.mpcc_cfg = mpcc_config or MPCCConfig()
        self.path_cfg = path_config or PathConfig(observed_obstacle_clearance_reduction=0.04)
        
        # Controller state
        self._ctrl_freq = config.env.freq
        self._step_count = 0
        self.finished = False
        
        # Load dynamics parameters
        self._dyn_params = load_params(Dynamics.so_rpy, config.sim.drone)
        self._mass = float(self._dyn_params["mass"])
        self._gravity = -float(self._dyn_params["gravity_vec"][-1])
        self.hover_thrust = self._mass * self._gravity
        
        # Initialize path planner
        self.path_planner = PathPlanner(self.path_cfg)
        controller_options = config.get("controller", {})
        planning_mode = controller_options.get("planning_mode", "legacy")
        if planning_mode not in {"legacy", "time_optimal"}:
            raise ValueError(f"Unknown MPCC planning mode: {planning_mode!r}")
        self._time_planner = (
            TimeOptimalPlanner(
                self.path_planner, float(controller_options.get("obstacle_uncertainty_margin", 0.05))
            )
            if planning_mode == "time_optimal" else None
        )
        self._using_optimized_path = False
        self._planned_passes = 0
        
        # Environment change detection
        self._last_gate_positions = None
        self._last_gate_quaternions = None
        self._last_obstacle_positions = None
        self._replan_due = None
        self._stalled_ticks = 0
        
        # Gate detection tracking
        num_gates = len(obs['gates_pos'])
        self._gate_detected_flags = np.zeros(num_gates, dtype=bool)
        self._gate_real_positions = np.full((num_gates, 3), np.nan)
        
        # Plan initial trajectory
        self._plan_trajectory(obs, preflight=True)
        
        # MPC parameters
        self.N = self.mpcc_cfg.N_horizon
        self.T = self.mpcc_cfg.T_horizon
        self.dt = self.T / self.N
        self.model_arc_step = self.mpcc_cfg.model_arc_step
        self.model_traj_length = self.mpcc_cfg.model_traj_length
        
        # Build MPCC solver
        self._build_solver()
        
        # Initialize control states
        self.last_theta = 0.0
        self.last_f_collective = self.hover_thrust
        self.last_f_cmd = self.hover_thrust
        self.last_rpy_cmd = np.zeros(3)
        
        # Current observation (for debug)
        self._current_pos = obs["pos"].copy()
        self._last_obs_snapshot = {}
        print(f"[MPCC] Initialized. Horizon: N={self.N}, T={self.T:.2f}s")
        print(f"[MPCC] Arc trajectory length: {self.arc_trajectory.x[-1]:.2f}")
    
    # =========================================================================
    # Trajectory Planning
    # =========================================================================
    
    def _plan_trajectory(self, obs: dict[str, NDArray[np.floating]], *, preflight: bool = False):
        """Plan or replan the trajectory."""
        print(f"[MPCC] Planning trajectory at T={self._step_count / self._ctrl_freq:.2f}s")
    
        obs_planning = obs.copy()
        gate_sequence = np.asarray(obs["gate_sequence"], dtype=int)
        n_gates_passed = int(np.asarray(obs["n_gates_passed"]).item())
        remaining_gates = gate_sequence[n_gates_passed:]
        obs_planning["pos"] = obs["pos"].copy()
        obs_planning["path_position_bounds"] = np.asarray(self.mpcc_cfg.pos_bounds)
        obs_planning["gate_sequence_observed"] = np.asarray(obs["gates_visited"])[remaining_gates]
        obs_planning["final_gate_observed"] = bool(
            len(remaining_gates) and obs["gates_visited"][remaining_gates[-1]]
        )
        obs_planning["gates_pos"] = obs["gates_pos"][remaining_gates]
        obs_planning["gates_quat"] = obs["gates_quat"][remaining_gates]
        directions = obs.get("gate_sequence_direction")
        if directions is not None:
            obs_planning["gate_sequence_direction"] = np.asarray(directions)[n_gates_passed:]
        # Avoid all reported frames, including nominal poses before a gate is observed.
        obs_planning["gate_frame_positions"] = obs["gates_pos"]
        obs_planning["gate_frame_quaternions"] = obs["gates_quat"]
        result = None
        replaced = True
        if self._time_planner is not None and self._using_optimized_path and not preflight:
            result = self._repair_optimized_path(obs, obs_planning, n_gates_passed, remaining_gates)
            if result is not None:
                replaced = result is not self._trajectory_result
                print("[MPCC] Updated local trajectory" if replaced else "[MPCC] Kept clear trajectory")
            else:
                print("[MPCC] Local correction did not pass checks; using legacy path")
        if result is None:
            result = self.path_planner.plan_trajectory(
                obs_planning,
                trajectory_duration=self.mpcc_cfg.planned_duration,
                sampling_freq=self._ctrl_freq,
                for_mpcc=True,
                mpcc_extension_length=self.mpcc_cfg.terminal_extension,
                sector_time=self._estimate_sector_time,
            )
            self._using_optimized_path = False
            if self._time_planner is not None and preflight:
                faster = self._time_planner.preflight(
                    obs_planning, result, self.mpcc_cfg.max_progress_speed
                )
                if faster is not None:
                    print("[MPCC] Accepted preflight time-optimal trajectory")
                    self._using_optimized_path = True
                    result = faster
                else:
                    print("[MPCC] Preflight optimization did not pass checks; using legacy path")
        if replaced:
            self._planned_passes = n_gates_passed
        
        # Store full result
        self._trajectory_result = result
        
        # Store results
        self.trajectory = result.spline
        self.arc_trajectory = result.arc_spline
        self.waypoints = result.waypoints
        self.total_arc_length = result.total_length
        
        # Cache for cost computation
        self._cached_gate_centers = obs["gates_pos"].copy()
        self._cached_gate_quaternions = obs["gates_quat"].copy()
        self._cached_gate_observed = np.asarray(obs["gates_visited"])[
            gate_sequence[self._planned_passes:]
        ].copy()
        self._cached_obstacles = obs["obstacles_pos"].copy()
        self._cached_obstacle_observed = np.asarray(
            obs.get("obstacles_visited", np.zeros(len(self._cached_obstacles), dtype=bool)),
            dtype=bool,
        ).copy()
        return replaced

    def _repair_optimized_path(self, obs, obs_planning, gates_passed, remaining_gates):
        """Keep a valid reference unchanged or patch it using the reported geometry."""
        planner = self._time_planner
        same_gates = (
            np.allclose(obs["gates_pos"], self._cached_gate_centers)
            and np.allclose(obs["gates_quat"], self._cached_gate_quaternions)
        )
        if same_gates:
            end = self.arc_trajectory.x[-1]
            start = min(self.last_theta, end)
            next_gate = self._trajectory_result.gate_thetas[gates_passed - self._planned_passes]
            if start < next_gate:
                arc = np.linspace(start, end, max(3, int(np.ceil((end - start) / 0.022)) + 1))
                points = self.arc_trajectory(arc)
                if planner.clear(np.vstack((obs["pos"], points)), obs_planning):
                    return self._trajectory_result
        return planner.local_repair(
            obs_planning, self._trajectory_result, self.last_theta,
            gates_passed - self._planned_passes, self._cached_gate_quaternions[remaining_gates],
        )
    
    # =========================================================================
    # MPCC Solver Construction
    # =========================================================================
    
    def _build_solver(self):
        """Build the acados MPCC solver."""
        # Build dynamics model
        model = self._build_dynamics_model()
        
        # Build OCP
        ocp = AcadosOcp()
        ocp.model = model
        
        self.nx = model.x.rows()
        self.nu = model.u.rows()
        ocp.solver_options.N_horizon = self.N
        
        # External cost
        ocp.cost.cost_type = "EXTERNAL"
        ocp.model.cost_expr_ext_cost = self._build_cost_expression() + self._build_clearance_cost()
        
        # State constraints
        thrust_min = float(self._dyn_params["thrust_min"]) * 4.0
        thrust_max = float(self._dyn_params["thrust_max"]) * 4.0
        
        # [f, f_cmd, r_cmd, p_cmd, y_cmd]
        ocp.constraints.lbx = np.array([thrust_min, thrust_min, -1.57, -1.57, -1.57])
        ocp.constraints.ubx = np.array([thrust_max, thrust_max, 1.57, 1.57, 1.57])
        ocp.constraints.idxbx = np.array([9, 10, 11, 12, 13])
        
        # Input constraints
        # [df_cmd, dr_cmd, dp_cmd, dy_cmd, v_theta_cmd]
        ocp.constraints.lbu = np.array([-10.0, -10.0, -10.0, -10.0, 0.0])
        ocp.constraints.ubu = np.array([10.0, 10.0, 10.0, 10.0, self.mpcc_cfg.max_progress_speed])
        ocp.constraints.idxbu = np.array([0, 1, 2, 3, 4])
        
        # Initial state (will be overwritten)
        ocp.constraints.x0 = np.zeros(self.nx)
        
        # Parameters
        param_vec = self._encode_trajectory_params()
        ocp.parameter_values = param_vec
        
        # Solver options
        ocp.solver_options.qp_solver = "FULL_CONDENSING_HPIPM"
        ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
        ocp.solver_options.regularize_method = "PROJECT"
        ocp.solver_options.integrator_type = "ERK"
        ocp.solver_options.nlp_solver_type = "SQP_RTI"
        ocp.solver_options.tol = 1e-5
        ocp.solver_options.qp_solver_cond_N = self.N
        ocp.solver_options.qp_solver_warm_start = 1
        ocp.solver_options.qp_solver_iter_max = 20
        ocp.solver_options.nlp_solver_max_iter = 50
        ocp.solver_options.tf = self.T
        
        # Create solver
        self.solver = AcadosOcpSolver(ocp, json_file="mpcc_racing.json", verbose=False)
        self.ocp = ocp
    
    def _build_dynamics_model(self) -> AcadosModel:
        """Build the quadrotor dynamics model."""
        model_name = "mpcc_drone_racing"
        
        # Dynamic parameters
        mass = self._mass
        gravity = self._gravity

        # Rate model parameters derived from drone-models
        k = np.array(self._dyn_params["rpy_coef"], dtype=float)          # [k_roll, k_pitch, k_yaw]
        d = np.array(self._dyn_params["rpy_rates_coef"], dtype=float)    # [d_roll, d_pitch, d_yaw]
        b = np.array(self._dyn_params["cmd_rpy_coef"], dtype=float)      # [b_roll, b_pitch, b_yaw]

        eps = 1e-9  # avoid divide-by-zero
        a = -k / (d + eps)
        beta = -b / (d + eps)

        params_roll_rate  = [float(a[0]), float(beta[0])]
        params_pitch_rate = [float(a[1]), float(beta[1])]
        params_yaw_rate   = [float(a[2]), float(beta[2])]
        
        # State variables
        self.px = MX.sym("px")
        self.py = MX.sym("py")
        self.pz = MX.sym("pz")
        self.vx = MX.sym("vx")
        self.vy = MX.sym("vy")
        self.vz = MX.sym("vz")
        self.roll = MX.sym("roll")
        self.pitch = MX.sym("pitch")
        self.yaw = MX.sym("yaw")
        self.f_collective = MX.sym("f_collective")
        self.f_cmd = MX.sym("f_cmd")
        self.r_cmd = MX.sym("r_cmd")
        self.p_cmd = MX.sym("p_cmd")
        self.y_cmd = MX.sym("y_cmd")
        self.theta = MX.sym("theta")  # Progress along path
        
        # Input variables
        self.df_cmd = MX.sym("df_cmd")
        self.dr_cmd = MX.sym("dr_cmd")
        self.dp_cmd = MX.sym("dp_cmd")
        self.dy_cmd = MX.sym("dy_cmd")
        self.v_theta_cmd = MX.sym("v_theta_cmd")  # Progress speed
        
        # State and input vectors
        states = vertcat(
            self.px, self.py, self.pz,
            self.vx, self.vy, self.vz,
            self.roll, self.pitch, self.yaw,
            self.f_collective, self.f_cmd,
            self.r_cmd, self.p_cmd, self.y_cmd,
            self.theta
        )
        inputs = vertcat(
            self.df_cmd, self.dr_cmd, self.dp_cmd, self.dy_cmd,
            self.v_theta_cmd
        )
        
        # Dynamics equations
        thrust = self.f_collective
        inv_mass = 1.0 / mass
        
        # Acceleration from thrust
        ax = inv_mass * thrust * (
            cos(self.roll) * sin(self.pitch) * cos(self.yaw)
            + sin(self.roll) * sin(self.yaw)
        )
        ay = inv_mass * thrust * (
            cos(self.roll) * sin(self.pitch) * sin(self.yaw)
            - sin(self.roll) * cos(self.yaw)
        )
        az = inv_mass * thrust * cos(self.roll) * cos(self.pitch) - gravity
        
        # Continuous dynamics
        f_dyn = vertcat(
            self.vx,
            self.vy,
            self.vz,
            ax,
            ay,
            az,
            params_roll_rate[0] * self.roll + params_roll_rate[1] * self.r_cmd,
            params_pitch_rate[0] * self.pitch + params_pitch_rate[1] * self.p_cmd,
            params_yaw_rate[0] * self.yaw + params_yaw_rate[1] * self.y_cmd,
            10.0 * (self.f_cmd - self.f_collective),
            self.df_cmd,
            self.dr_cmd,
            self.dp_cmd,
            self.dy_cmd,
            self.v_theta_cmd
        )
        
        # Parameters for trajectory (positions, tangents, cost weights)
        n_samples = len(np.arange(0.0, self.model_traj_length, self.model_arc_step))
        self.pd_list = MX.sym("pd_list", 3 * n_samples)
        self.tp_list = MX.sym("tp_list", 3 * n_samples)
        self.qc_dyn = MX.sym("qc_dyn", n_samples)
        self.qc_obs = MX.sym("qc_obs", n_samples)
        self.v_ref_list = MX.sym("v_ref_list", n_samples)
        self.obstacle_geometry = MX.sym("obstacle_geometry", 3 * len(self._cached_obstacles))
        params = vertcat(
            self.pd_list, self.tp_list, self.qc_dyn, self.qc_obs, self.v_ref_list,
            self.obstacle_geometry,
        )
        
        # Build model
        model = AcadosModel()
        model.name = model_name
        model.f_expl_expr = f_dyn
        model.x = states
        model.u = inputs
        model.p = params
        
        return model
    
    def _piecewise_linear_interp(self, theta, theta_vec, flattened_points, dim: int = 3):
        """CasADi-friendly linear interpolation."""
        M = len(theta_vec)
        idx_float = (theta - theta_vec[0]) / (theta_vec[-1] - theta_vec[0]) * (M - 1)
        
        idx_low = floor(idx_float)
        idx_high = idx_low + 1
        alpha = if_else(idx_float < 0, 0, if_else(idx_float > M - 1, 1, idx_float - idx_low))
        
        idx_low = if_else(idx_low < 0, 0, if_else(idx_low>= M, M - 1, idx_low))
        idx_high = if_else(idx_high < 0, 0, if_else(idx_high >= M, M - 1, idx_high))
        
        p_low = vertcat(*[flattened_points[dim * idx_low + i] for i in range(dim)])
        p_high = vertcat(*[flattened_points[dim * idx_high + i] for i in range(dim)])
        
        return (1.0 - alpha) * p_low + alpha * p_high
    
    def _estimate_sector_time(self, points, curvature, gates, observed, obstacles):
        """Score neighboring gate paths using the controller's speed limits."""
        cfg = self.mpcc_cfg
        ds = np.linalg.norm(np.diff(points, axis=0), axis=1)
        arc = np.r_[0.0, np.cumsum(ds)]
        limit = np.full(len(arc), cfg.vel_bounds[1] - cfg.speed_guard_margin)
        distances = np.linalg.norm(points[:, None] - gates[None, :], axis=-1)
        for index, known in zip(np.argmin(distances, axis=0), observed, strict=True):
            self._apply_gate_limit(limit, arc, arc[index], known)
        self._apply_obstacle_limits(limit, points, obstacles)
        limit[[0, -1]] = np.minimum(limit[[0, -1]], 2.2)
        speed_squared = np.minimum(limit**2, cfg.lateral_accel / np.maximum(curvature, 1e-6))
        self.path_planner._apply_acceleration_limits(
            speed_squared, ds, cfg.forward_accel, cfg.braking_accel
        )
        speed = np.sqrt(speed_squared)
        return float(np.sum(2 * ds / np.maximum(speed[:-1] + speed[1:], 0.1)))

    def _apply_gate_limit(
        self, limits, arc, center, observed, speed=None, zone=None, faster_exit=False,
    ):
        cfg = self.mpcc_cfg
        if speed is None:
            speed = cfg.max_observed_gate_speed if observed else cfg.max_gate_speed
        if zone is None:
            zone = 0.48 if observed else 0.54
        if faster_exit:
            zone = np.where(arc > center, 0.30, zone)
        weight = np.exp(-((arc - center) / zone) ** 2)
        np.minimum(
            limits, cfg.max_progress_speed - (cfg.max_progress_speed - speed) * weight, out=limits,
        )

    def _apply_obstacle_limits(self, limits, points, obstacles, curvature=None):
        cfg = self.mpcc_cfg
        if curvature is not None:
            gate_distance = np.linalg.norm(
                points[:, None, :2] - self._cached_gate_centers[None, :, :2], axis=-1,
            )
            gate_distance = np.min(gate_distance, axis=1, initial=np.inf)
            gate_clearance_weight = np.clip((gate_distance - 0.85) / 0.28, 0, 1)
        for index, obstacle in enumerate(obstacles):
            distance = np.linalg.norm(points[:, :2] - obstacle[:2], axis=1)
            fraction = np.clip((distance - self.path_cfg.safety_distance) / 0.25, 0, 1)
            candidate = cfg.min_clearance_speed + (
                cfg.max_progress_speed - cfg.min_clearance_speed
            ) * fraction
            if curvature is not None and self._allows_bypass_speedup(index):
                clearance = np.clip((distance - self.path_cfg.safety_distance - 0.04) / 0.13, 0, 1)
                straightness = np.clip((2.3 - curvature) / 1.3, 0, 1)
                candidate += 0.55 * clearance * straightness * gate_clearance_weight
            np.minimum(limits, candidate, out=limits)

    def _allows_bypass_speedup(self, index):
        """Check that the measured obstacle is separate from other track geometry."""
        if not self._cached_obstacle_observed[index]:
            return False
        center = self._cached_obstacles[index, :2]
        gates = np.linalg.norm(self._cached_gate_centers[:, :2] - center, axis=1)
        neighbors = np.linalg.norm(self._cached_obstacles[:, :2] - center, axis=1)
        return bool(np.all(gates >= 1.15) and np.count_nonzero(neighbors < 0.85) == 1)

    def _encode_trajectory_params(self) -> np.ndarray:
        """Encode trajectory for MPCC cost function."""
        theta_samples = np.arange(0.0, self.model_traj_length, self.model_arc_step)
        theta_eval = np.clip(theta_samples, 0.0, self.arc_trajectory.x[-1])
        
        # Sample positions and tangents
        pd_vals = self.arc_trajectory(theta_eval)
        tp_vals = self.arc_trajectory.derivative(1)(theta_eval)
        tp_vals[theta_samples > self.arc_trajectory.x[-1]] = 0.0
        
        # Share the proximity weight for tracking and physical speed control.
        qc_dyn = np.zeros_like(theta_samples)
        qc_obs_values = np.zeros_like(theta_samples)
        
        # Gate proximity
        for gate_center in self._cached_gate_centers:
            d_gate = np.linalg.norm(pd_vals - gate_center, axis=-1)
            qc_gate = 0.4 * np.exp(-4.0 * d_gate**2)
            qc_dyn = np.maximum(qc_dyn, qc_gate)
        
        # Obstacle proximity
        for obst_center in self._cached_obstacles:
            d_obs_xy = np.linalg.norm(pd_vals[:, :2] - obst_center[:2], axis=-1)
            qc_obs = 0.2 * np.exp(-4.0 * d_obs_xy**2)
            qc_dyn = np.maximum(qc_dyn, qc_obs)
            qc_obs_values = np.maximum(qc_obs_values, qc_obs)
        
        cfg = self.mpcc_cfg
        end = float(self.arc_trajectory.x[-1])
        arc = np.r_[theta_samples[theta_samples < end], end]
        limits = np.full(len(arc), cfg.max_progress_speed)
        gate_thetas = self._trajectory_result.gate_thetas
        curvature = self.path_planner.compute_curvature(self.arc_trajectory, arc)
        for index, (gate_theta, observed) in enumerate(
            zip(gate_thetas, self._cached_gate_observed)
        ):
            gate_speed = cfg.max_observed_gate_speed if observed else cfg.max_gate_speed
            if (
                observed
                and index == len(gate_thetas) - 1
                and end - self._trajectory_result.total_length > cfg.terminal_extension + 1e-6
            ):
                gate_speed = max(gate_speed, cfg.max_finish_gate_speed)
            approach_zone = 0.48 if observed else 0.54
            if self._using_optimized_path and not observed and self._planned_passes + index > 0:
                gate_speed = min(gate_speed, 1.75)
                approach_zone = 0.55
            exit_samples = (arc >= gate_theta) & (arc <= gate_theta + 0.34)
            faster_exit = (
                observed and index < len(gate_thetas) - 1
                and np.any(exit_samples) and np.all(curvature[exit_samples] < 1.15)
            )
            self._apply_gate_limit(
                limits, arc, gate_theta, observed, gate_speed, approach_zone, faster_exit,
            )
        points = self.arc_trajectory(arc)
        self._apply_obstacle_limits(limits, points, self._cached_obstacles, curvature)
        limits[-1] = 0.0
        speed_profile = self.path_planner.compute_speed_profile(
            self.arc_trajectory, arc, limits, cfg.lateral_accel, cfg.forward_accel, cfg.braking_accel
        )
        return np.concatenate([
            pd_vals.reshape(-1),
            tp_vals.reshape(-1),
            qc_dyn,
            qc_obs_values,
            np.interp(theta_samples, arc, speed_profile),
            self._obstacle_geometry_params(),
        ])

    def _obstacle_geometry_params(self):
        radii = np.where(
            self._cached_obstacle_observed,
            self.path_cfg.measured_obstacle_clearance(),
            self.path_cfg.safety_distance,
        )
        return np.column_stack((self._cached_obstacles[:, :2], radii)).reshape(-1)

    def _build_clearance_cost(self):
        """Penalize predicted vehicle positions that cut into physical obstacle clearance."""
        position = vertcat(self.px, self.py, self.pz)
        cost = MX(0)
        for start in range(0, self.obstacle_geometry.numel(), 3):
            dxdy = position[:2] - self.obstacle_geometry[start:start + 2]
            distance = sqrt(dot(dxdy, dxdy) + 1e-8)
            cost += 3600.0 * fmax(self.obstacle_geometry[start + 2] - distance, 0.0) ** 2
        return cost
    
    def _build_cost_expression(self):
        """Build MPCC stage cost expression."""
        cfg = self.mpcc_cfg
        
        position = vertcat(self.px, self.py, self.pz)
        attitude = vertcat(self.roll, self.pitch, self.yaw)
        control = vertcat(self.df_cmd, self.dr_cmd, self.dp_cmd, self.dy_cmd)
        
        theta_grid = np.arange(0.0, self.model_traj_length, self.model_arc_step)
        
        # Interpolate trajectory at current theta
        pd_theta = self._piecewise_linear_interp(self.theta, theta_grid, self.pd_list)
        tp_theta = self._piecewise_linear_interp(self.theta, theta_grid, self.tp_list)
        qc_theta = self._piecewise_linear_interp(self.theta, theta_grid, self.qc_dyn, dim=1)
        qc_obs_theta = self._piecewise_linear_interp(
            self.theta, theta_grid, self.qc_obs, dim=1
        )
        v_ref = self._piecewise_linear_interp(self.theta, theta_grid, self.v_ref_list, dim=1)
        
        # Compute tracking errors
        tp_unit = tp_theta / sqrt(dot(tp_theta, tp_theta) + 1e-12)
        velocity = vertcat(self.vx, self.vy, self.vz)
        v_tangent = dot(velocity, tp_unit)
        v_lateral = velocity - v_tangent * tp_unit
        e_theta = position - pd_theta
        e_lag = dot(tp_unit, e_theta) * tp_unit  # Lag error (along path)
        e_contour = e_theta - e_lag              # Contour error (perpendicular)
        contour_squared = dot(e_contour, e_contour)
        
        # Tracking cost (with dynamic weights near gates)
        Q_w = cfg.q_attitude * DM(np.eye(3))
        track_cost = (
            (cfg.q_lag + cfg.q_lag_peak * qc_theta) * dot(e_lag, e_lag)
            + (cfg.q_contour + cfg.q_contour_peak * qc_theta) * contour_squared
            + attitude.T @ Q_w @ attitude
        )
        
        # Control smoothness cost
        R_df = DM(np.diag([cfg.r_thrust, cfg.r_roll, cfg.r_pitch, cfg.r_yaw]))
        smooth_cost = control.T @ R_df @ control
        
        tracking_speed_cap = v_ref / (1 + cfg.speed_error_gain * qc_theta * contour_squared)
        speed_cost = (
            -cfg.mu_speed * self.v_theta_cmd
            + cfg.w_speed_obstacle * qc_obs_theta * (self.v_theta_cmd**2)
            + cfg.q_sync * (v_tangent - self.v_theta_cmd) ** 2
            + cfg.q_slip * dot(v_lateral, v_lateral)
            + cfg.q_speed_cap * fmax(self.v_theta_cmd - tracking_speed_cap, 0.0) ** 2
            + cfg.q_tangent_speed_cap * qc_theta * fmax(v_tangent - tracking_speed_cap, 0.0) ** 2
        )
        
        # Brake before disturbances or tracking lag can reach the hard speed cutoff.
        # Spend the extra speed budget only where the reference is fast and clear.
        open_track = fmax(1.0 - qc_theta / 0.12, 0.0)
        fast_reference = fmax(v_ref - 3.55, 0.0) / 0.60
        fast_reference = 1.0 - fmax(1.0 - fast_reference, 0.0)
        speed_guard = cfg.vel_bounds[1] - cfg.speed_guard_margin
        speed_guard += 0.10 * open_track * fast_reference
        physical_speed = sqrt(dot(velocity, velocity) + 1e-12)
        overspeed_cost = cfg.q_speed_guard * fmax(physical_speed - speed_guard, 0.0) ** 2
        return track_cost + smooth_cost + speed_cost + overspeed_cost
    
    # =========================================================================
    # Environment Change Detection
    # =========================================================================
    
    def _detect_environment_change(self, obs: dict[str, NDArray[np.bool_]]) -> bool:
        """Detect changes to observed gate and obstacle geometry."""
        curr_gates = np.array(obs.get("gates_visited", []), dtype=bool)
        gate_positions = np.asarray(obs["gates_pos"])
        gate_quaternions = np.asarray(obs["gates_quat"])
        obstacle_positions = np.asarray(obs["obstacles_pos"])

        def changed(current: NDArray, previous: NDArray | None) -> bool:
            return previous is not None and (
                current.shape != previous.shape
                or not np.allclose(current, previous, rtol=0.0, atol=1e-5)
            )

        # Visited flags can change without any geometry change in randomized tracks.
        geometry_changed = (
            changed(gate_positions, self._last_gate_positions)
            or changed(gate_quaternions, self._last_gate_quaternions)
            or changed(obstacle_positions, self._last_obstacle_positions)
        )
        
        # Update gate detection status and record real positions
        for i, is_visited in enumerate(curr_gates):
            if is_visited and not self._gate_detected_flags[i]:
                # Gate newly detected - record its real position
                self._gate_detected_flags[i] = True
                self._gate_real_positions[i] = obs['gates_pos'][i]
                print(f"[GATE DETECTED] Gate {i+1} at real position: "
                      f"[{obs['gates_pos'][i][0]:.3f}, {obs['gates_pos'][i][1]:.3f}, {obs['gates_pos'][i][2]:.3f}]")
        
        self._last_gate_positions = gate_positions.copy()
        self._last_gate_quaternions = gate_quaternions.copy()
        self._last_obstacle_positions = obstacle_positions.copy()
        
        return bool(geometry_changed)

    def _replan_is_urgent(self, obs: dict, target_gate: int) -> bool:
        """Apply corrections for the target gate and nearby obstacles immediately."""
        if (
            not np.allclose(obs["gates_pos"][target_gate], self._cached_gate_centers[target_gate])
            or not np.allclose(
                obs["gates_quat"][target_gate], self._cached_gate_quaternions[target_gate]
            )
        ):
            return True
        obstacles = obs["obstacles_pos"][:, :2]
        changed = np.linalg.norm(obstacles - self._cached_obstacles[:, :2], axis=1) > 1e-5
        travel_time = np.linspace(0.0, self.T, 6)
        predicted = obs["pos"][:2] + travel_time[:, None] * obs["vel"][:2]
        distance = np.linalg.norm(predicted[:, None] - obstacles[None, :], axis=-1)
        return bool(np.any((distance < self.path_cfg.safety_distance + 0.15) & changed))

    def _path_is_stalled(self, velocity: NDArray[np.floating]) -> bool:
        """Detect sustained loss of both flight speed and path progress."""
        stalled = (
            hasattr(self, "_u_warm")
            and np.linalg.norm(velocity) < 0.30
            and self._u_warm[0][4] < 0.15
        )
        self._stalled_ticks = self._stalled_ticks + 1 if stalled else 0
        return self._stalled_ticks >= max(1, int(np.ceil(
            self.mpcc_cfg.stall_replan_time * self._ctrl_freq
        )))

    def _remap_warm_start(self, x_now: np.ndarray) -> None:
        """Retain the physical state guess and recompute its arc-length coordinates."""
        end = min(self.arc_trajectory.x[-1], self.mpcc_cfg.max_progress_speed * self.T)
        arc = np.linspace(0.0, end, max(2, int(np.ceil(end / self.model_arc_step)) + 1))
        points = self.arc_trajectory(arc)
        self._x_warm[0] = x_now.copy()
        theta = 0.0
        for i in range(1, self.N + 1):
            state = self._x_warm[i].copy()
            nearest = arc[np.argmin(np.sum((points - state[:3]) ** 2, axis=1))]
            state[14] = np.clip(nearest, theta, theta + self.dt * self.mpcc_cfg.max_progress_speed)
            control = self._u_warm[i - 1].copy()
            control[4] = (state[14] - theta) / self.dt
            self._x_warm[i] = state
            self._u_warm[i - 1] = control
            theta = state[14]
    
    # =========================================================================
    # Safety Checks
    # =========================================================================
    
    def _check_position_bounds(self, pos: NDArray[np.floating]) -> bool:
        """Check if position is within safe bounds."""
        bounds = self.mpcc_cfg.pos_bounds
        for i, (low, high) in enumerate(bounds):
            if pos[i] < low or pos[i] > high:
                return False
        return True
    
    def _check_velocity_bounds(self, vel: NDArray[np.floating]) -> bool:
        """Check if velocity is within safe bounds."""
        speed = np.linalg.norm(vel)
        low, high = self.mpcc_cfg.vel_bounds
        return low < speed < high
    
    # =========================================================================
    # Main Control Loop
    # =========================================================================
    
    def compute_control(
        self,
        obs: dict[str, NDArray[np.floating]],
        info: dict | None = None
    ) -> NDArray[np.floating]:
        """
        Compute control command using MPCC.
        
        Args:
            obs: Current observation.
            info: Optional additional info.
            
        Returns:
            Control command [roll_cmd, pitch_cmd, yaw_cmd, thrust_cmd].
        """
        self._current_pos = obs["pos"].copy()
        snapshot_keys = (
            "pos",
            "vel",
            "gate_sequence",
            "n_gates_passed",
            "gates_pos",
            "gates_quat",
            "gates_visited",
            "obstacles_pos",
            "obstacles_visited",
        )
        self._last_obs_snapshot = {
            key: np.array(obs[key], copy=True) for key in snapshot_keys if key in obs
        }
        
        gates_passed = int(obs["n_gates_passed"])
        gate_sequence = obs["gate_sequence"]
        if gates_passed >= len(gate_sequence):
            self.finished = True
            return np.array([*self.last_rpy_cmd, self.last_f_cmd], dtype=np.float32)

        # Collect nonurgent updates over a few ticks so they share a single replan.
        if self._detect_environment_change(obs) and self._replan_due is None:
            self._replan_due = self._step_count + self.mpcc_cfg.replan_delay_ticks
        replanned = self._replan_due is not None and (
            self._step_count >= self._replan_due
            or self._replan_is_urgent(obs, int(gate_sequence[gates_passed]))
        )
        stalled = self._path_is_stalled(obs["vel"])
        if replanned or stalled:
            if stalled:
                print("[MPCC] Path progress stalled, replanning from measured position")
                self._using_optimized_path = False
                self.__dict__.pop("_x_warm", None)
                self.__dict__.pop("_u_warm", None)
            else:
                print("[MPCC] Environment change detected, replanning...")
            replanned = self._plan_trajectory(obs)
            self._replan_due = None
            self._stalled_ticks = 0
            if replanned:
                # A replacement spline starts at the measured position.
                self.last_theta = 0.0
            param_vec = self._encode_trajectory_params()
            for k in range(self.N + 1):
                self.solver.set(k, "p", param_vec)
        
        # Convert quaternion to Euler angles
        quat = obs["quat"]
        roll, pitch, yaw = Rotation.from_quat(quat).as_euler("xyz")
        
        # Build current state
        x_now = np.concatenate([
            obs["pos"],
            obs["vel"],
            np.array([roll, pitch, yaw]),
            np.array([self.last_f_collective, self.last_f_cmd]),
            self.last_rpy_cmd,
            np.array([self.last_theta])
        ])
        
        # Warm start
        if not hasattr(self, "_x_warm"):
            self._x_warm = [x_now.copy() for _ in range(self.N + 1)]
            self._u_warm = [np.zeros(self.nu) for _ in range(self.N)]
        else:
            self._x_warm = self._x_warm[1:] + [self._x_warm[-1]]
            self._u_warm = self._u_warm[1:] + [self._u_warm[-1]]
            if replanned:
                self._remap_warm_start(x_now)
        
        # Set initial guess
        for i in range(self.N):
            self.solver.set(i, "x", self._x_warm[i])
            self.solver.set(i, "u", self._u_warm[i])
        self.solver.set(self.N, "x", self._x_warm[self.N])
        
        # Fix initial state
        self.solver.set(0, "lbx", x_now)
        self.solver.set(0, "ubx", x_now)
        
        # Check termination conditions
        if not self._check_position_bounds(obs["pos"]):
            self.finished = True
            print(
                "[MPCC] Finished: position out of bounds "
                f"at {np.round(obs['pos'], 3).tolist()}"
            )
        
        if not self._check_velocity_bounds(obs["vel"]):
            self.finished = True
            print("[MPCC] Finished: velocity out of bounds")
        
        # Solve MPC
        status = self.solver.solve()
        if status != 0:
            print(f"[MPCC] Solver returned status {status}")
            self.__dict__.pop("_x_warm", None)
            self.__dict__.pop("_u_warm", None)
            self._step_count += 1
            return np.array([*self.last_rpy_cmd, self.last_f_cmd], dtype=np.float32)
        
        # Extract solution
        self._x_warm = [self.solver.get(i, "x") for i in range(self.N + 1)]
        self._u_warm = [self.solver.get(i, "u") for i in range(self.N)]
        
        x_next = self.solver.get(1, "x")
        
        # Update last commands
        self.last_f_collective = float(x_next[9])
        self.last_f_cmd = float(x_next[10])
        self.last_rpy_cmd = np.array(x_next[11:14])
        self.last_theta = min(float(x_next[14]), self.arc_trajectory.x[-1])
        
        # Build output command [roll, pitch, yaw, thrust]
        cmd = np.array([
            self.last_rpy_cmd[0],
            self.last_rpy_cmd[1],
            self.last_rpy_cmd[2],
            self.last_f_cmd
        ], dtype=np.float32)
        
        # Periodic logging
        if self._step_count % self.mpcc_cfg.log_interval == 0:
            print(f"[MPCC] T={self._step_count / self._ctrl_freq:.2f}s, "
                  f"theta={self.last_theta:.2f}/{self.arc_trajectory.x[-1]:.2f}, "
                  f"cmd=[{cmd[0]:.2f}, {cmd[1]:.2f}, {cmd[2]:.2f}, {cmd[3]:.2f}]")
        
        self._step_count += 1
        return cmd
    
    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: dict[str, NDArray[np.floating]],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict
    ) -> bool:
        """Called after each step."""
        gates_passed = int(np.asarray(obs["n_gates_passed"]).item())
        total_gates = len(obs["gate_sequence"])
        if gates_passed >= total_gates:
            self.finished = True
        if (terminated or truncated) and not self.finished and gates_passed < total_gates:
            snapshot = self._last_obs_snapshot
            pos = snapshot.get("pos")
            vel = snapshot.get("vel")
            gate_sequence = snapshot.get("gate_sequence")
            target_gate_id = None
            target_gate_distance = None
            if gate_sequence is not None and gates_passed < len(gate_sequence):
                target_gate_id = int(gate_sequence[gates_passed])
                gates_pos = snapshot.get("gates_pos")
                if (
                    pos is not None
                    and gates_pos is not None
                    and 0 <= target_gate_id < len(gates_pos)
                ):
                    target_gate_distance = float(
                        np.linalg.norm(pos - gates_pos[target_gate_id])
                    )

            nearest_gate_id = None
            nearest_gate_distance = None
            nearest_gate_local_position = None
            gates_pos = snapshot.get("gates_pos")
            gates_quat = snapshot.get("gates_quat")
            gates_visited = snapshot.get("gates_visited")
            if (
                pos is not None
                and gates_pos is not None
                and gates_visited is not None
                and np.any(gates_visited)
            ):
                known_gate_ids = np.flatnonzero(np.asarray(gates_visited, dtype=bool))
                gate_distances = np.linalg.norm(gates_pos[known_gate_ids] - pos, axis=1)
                nearest_gate_index = int(np.argmin(gate_distances))
                nearest_gate_id = int(known_gate_ids[nearest_gate_index])
                nearest_gate_distance = float(gate_distances[nearest_gate_index])
                if gates_quat is not None:
                    nearest_gate_local_position = Rotation.from_quat(
                        gates_quat[nearest_gate_id]
                    ).inv().apply(pos - gates_pos[nearest_gate_id])

            nearest_obstacle_id = None
            nearest_obstacle_distance = None
            obstacles_pos = snapshot.get("obstacles_pos")
            obstacles_visited = snapshot.get("obstacles_visited")
            if (
                pos is not None
                and obstacles_pos is not None
                and obstacles_visited is not None
                and np.any(obstacles_visited)
            ):
                known_obstacle_ids = np.flatnonzero(
                    np.asarray(obstacles_visited, dtype=bool)
                )
                obstacle_distances = np.linalg.norm(
                    obstacles_pos[known_obstacle_ids, :2] - pos[:2], axis=1
                )
                nearest_obstacle_index = int(np.argmin(obstacle_distances))
                nearest_obstacle_id = int(known_obstacle_ids[nearest_obstacle_index])
                nearest_obstacle_distance = float(
                    obstacle_distances[nearest_obstacle_index]
                )
            gate_distance_text = (
                None
                if nearest_gate_distance is None
                else round(nearest_gate_distance, 3)
            )
            gate_local_position_text = (
                None
                if nearest_gate_local_position is None
                else np.round(nearest_gate_local_position, 3).tolist()
            )
            obstacle_distance_text = (
                None
                if nearest_obstacle_distance is None
                else round(nearest_obstacle_distance, 3)
            )

            print(
                "[MPCC] Episode ended before all gates: "
                f"terminated={terminated}, truncated={truncated}, "
                f"gates={gates_passed}/{total_gates}, "
                f"last_pos={None if pos is None else np.round(pos, 3).tolist()}, "
                f"speed={None if vel is None else round(float(np.linalg.norm(vel)), 3)}, "
                f"target_gate={target_gate_id}, "
                f"target_gate_distance="
                f"{None if target_gate_distance is None else round(target_gate_distance, 3)}, "
                f"nearest_known_gate={nearest_gate_id}:{gate_distance_text}, "
                f"gate_local_pos={gate_local_position_text}, "
                f"nearest_known_obstacle={nearest_obstacle_id}:{obstacle_distance_text}"
            )
        return self.finished
    
    def episode_callback(self):
        """Called at episode reset."""
        print("[MPCC] Episode reset")
        self._step_count = 0
        self.finished = False
        self._replan_due = None
        self._stalled_ticks = 0
        self._last_obs_snapshot = {}
        
        # Clear cached states
        for attr in [
            "_last_gate_positions",
            "_last_gate_quaternions",
            "_last_obstacle_positions",
            "_x_warm",
            "_u_warm",
        ]:
            if hasattr(self, attr):
                delattr(self, attr)
        
        # Reset control states
        self.last_theta = 0.0
        self.last_f_collective = self.hover_thrust
        self.last_f_cmd = self.hover_thrust
        self.last_rpy_cmd = np.zeros(3)

    def render_callback(self, sim: Sim):
        """Render the planned path and the current MPCC reference point."""
        if self.arc_trajectory is None:
            return

        theta_samples = np.linspace(
            self.arc_trajectory.x[0], self.arc_trajectory.x[-1], 150
        )
        trajectory_points = np.asarray(self.arc_trajectory(theta_samples))
        draw_line(sim, trajectory_points, rgba=(0.0, 1.0, 0.0, 1.0))

        theta = np.clip(self.last_theta, theta_samples[0], theta_samples[-1])
        setpoint = np.asarray(self.arc_trajectory(theta)).reshape(1, 3)
        draw_points(sim, setpoint, rgba=(1.0, 0.0, 0.0, 1.0), size=0.02)
    
    # =========================================================================
    # Debug Methods
    # =========================================================================
    
    def get_debug_lines(self):
        """Return line segments for visualization."""
        debug_lines = []
        
        # Full arc-length path
        if hasattr(self, "arc_trajectory"):
            try:
                full_path = self.arc_trajectory(self.arc_trajectory.x)
                debug_lines.append(
                    (full_path, np.array([0.5, 0.5, 0.5, 0.7]), 2.0, 2.0)
                )
            except Exception:
                pass
        
        # Predicted trajectory
        if hasattr(self, "_x_warm"):
            try:
                pred_states = np.array([x[:3] for x in self._x_warm])
                debug_lines.append(
                    (pred_states, np.array([1.0, 0.1, 0.1, 0.95]), 3.0, 3.0)
                )
            except Exception:
                pass
        
        # Line to current reference
        if hasattr(self, "last_theta") and hasattr(self, "arc_trajectory"):
            try:
                target = self.arc_trajectory(self.last_theta)
                segment = np.stack([self._current_pos, target])
                debug_lines.append(
                    (segment, np.array([0.0, 0.0, 1.0, 1.0]), 1.0, 1.0)
                )
            except Exception:
                pass
        
        return debug_lines
    
    def get_trajectory(self) -> CubicSpline:
        """Get the current trajectory spline."""
        return self.trajectory
    
    def get_arc_trajectory(self) -> CubicSpline:
        """Get the arc-length parameterized trajectory."""
        return self.arc_trajectory
    
    def get_progress(self) -> float:
        """Get current progress ratio (0-1)."""
        if hasattr(self, "arc_trajectory"):
            return self.last_theta / self.arc_trajectory.x[-1]
        return 0.0
