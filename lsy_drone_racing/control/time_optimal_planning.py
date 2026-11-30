"""Experimental preflight time optimization and deterministic local path repair."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from lsy_drone_racing.control.path_planning import PathPlanner, TrajectoryResult


class TimeOptimalPlanner:
    """Plan from the reported map and keep the legacy planner as a fallback."""

    def __init__(self, planner: PathPlanner, uncertainty_margin: float = 0.05):
        self.planner = planner
        if not np.isfinite(uncertainty_margin) or uncertainty_margin < 0:
            raise ValueError("obstacle_uncertainty_margin must be finite and non-negative")
        self.uncertainty_margin = uncertainty_margin

    def obstacle_radii(self, obs: dict) -> np.ndarray:
        """Use extra clearance for obstacles whose position is still nominal."""
        known = obs.get("obstacles_visited", np.zeros(len(obs["obstacles_pos"]), dtype=bool))
        return self.planner.config.safety_distance + self.uncertainty_margin * ~np.asarray(
            known, dtype=bool
        )

    @staticmethod
    def gate_normals(obs: dict) -> np.ndarray:
        normals = Rotation.from_quat(obs["gates_quat"]).as_matrix()[:, :, 0]
        return normals * np.asarray(obs.get("gate_sequence_direction", np.ones(len(normals))))[:, None]

    def clear(self, points: np.ndarray, obs: dict) -> bool:
        """Check sampled positions against arena bounds, posts and gate frames."""
        bounds = obs["path_position_bounds"]
        if not np.all(np.isfinite(points)) or np.any(
            (points < bounds[:, 0] - 1e-6) | (points > bounds[:, 1] + 1e-6)
        ):
            return False
        obstacles = obs["obstacles_pos"]
        distances = np.linalg.norm(points[:, None, :2] - obstacles[None, :, :2], axis=-1)
        if np.any(distances < self.obstacle_radii(obs)):
            return False
        cfg = self.planner.config
        frames = Rotation.from_quat(obs["gate_frame_quaternions"]).as_matrix()
        for center, frame in zip(obs["gate_frame_positions"], frames, strict=True):
            x, y, z = ((points - center) @ frame).T
            over_y = np.maximum(np.abs(y) - 0.36, 0)
            over_z = np.maximum(np.abs(z) - 0.36, 0)
            for side in (-0.28, 0.28):
                if np.any(x**2 + (z - side)**2 + over_y**2 < cfg.gate_bar_clearance**2):
                    return False
                if np.any(x**2 + (y - side)**2 + over_z**2 < cfg.gate_bar_clearance**2):
                    return False
            stand_z = np.maximum(np.maximum(z + 0.36, -1.36 - z), 0)
            if np.any(x**2 + y**2 + stand_z**2 < cfg.gate_stand_clearance**2):
                return False
        return True

    @staticmethod
    def gate_crossings(
        arc: np.ndarray, points: np.ndarray, centers: np.ndarray, normals: np.ndarray
    ) -> np.ndarray | None:
        """Find every ordered crossing, including repeated visits to one gate."""
        crossings = []
        first = 0
        for center, normal in zip(centers, normals, strict=True):
            offset = points - center
            signed = offset @ normal
            hits = np.flatnonzero((signed[:-1] <= 0) & (signed[1:] > 0))
            for i in hits[hits >= first]:
                fraction = -signed[i] / (signed[i + 1] - signed[i])
                lateral = offset[i] + fraction * (offset[i + 1] - offset[i])
                if np.linalg.norm(lateral) <= 0.075:
                    crossings.append(arc[i] + fraction * (arc[i + 1] - arc[i]))
                    first = i + 1
                    break
            else:
                return None
        return np.asarray(crossings)

    def _make_result(
        self, points: np.ndarray, obs: dict, reference: TrajectoryResult
    ) -> TrajectoryResult | None:
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        keep = np.r_[True, steps > 1e-8]
        if np.count_nonzero(keep) < 2:
            return None
        arc = np.r_[0.0, np.cumsum(steps)][keep]
        points = points[keep]
        path = CubicSpline(arc, points)
        samples = np.linspace(0, arc[-1], max(3, int(np.ceil(arc[-1] / 0.022)) + 1))
        positions = path(samples)
        normals = self.gate_normals(obs)
        gates = self.gate_crossings(samples, positions, obs["gates_pos"], normals)
        if gates is None or not self.clear(positions, obs):
            return None
        return replace(
            reference, spline=path, arc_spline=path, waypoints=points, total_length=float(arc[-1]),
            gate_thetas=gates, gate_positions=np.array(obs["gates_pos"], copy=True),
            gate_normals=normals, obstacle_positions=np.array(obs["obstacles_pos"], copy=True),
        )

    def preflight(
        self, obs: dict, reference: TrajectoryResult, max_speed: float,
    ) -> TrajectoryResult | None:
        """Solve once at startup from nominal/observed geometry, never during a control tick."""
        import casadi as ca

        if reference.arc_spline is None or not len(obs["gates_pos"]):
            return None
        guess = np.r_[0.0, reference.gate_thetas]
        if np.any(np.diff(guess) <= 0.05):
            return None
        sections = len(obs["gates_pos"])
        intervals = 8
        count = sections * intervals
        opt = ca.Opti()
        time = opt.variable(sections)
        pos = opt.variable(3, count + 1)
        vel = opt.variable(3, count + 1)
        acc = opt.variable(3, count)
        normals = self.gate_normals(obs)
        confirmed = np.asarray(obs["gate_sequence_observed"], dtype=bool)
        opt.subject_to(opt.bounded(0.1, time, 5.0))
        opt.subject_to(pos[:, 0] == obs["pos"])
        opt.subject_to(vel[:, 0] == obs["vel"])
        opt.subject_to(ca.sum1(vel**2) <= max_speed**2)
        opt.subject_to(ca.sum1(acc**2) <= 10.0**2)
        samples = [pos]
        for section, (center, normal) in enumerate(zip(obs["gates_pos"], normals, strict=True)):
            h = time[section] / intervals
            lo = section * intervals
            hi = lo + intervals
            p, v, a = pos[:, lo:hi], vel[:, lo:hi], acc[:, lo:hi]
            opt.subject_to(pos[:, lo + 1:hi + 1] == p + h * v + 0.5 * h**2 * a)
            opt.subject_to(vel[:, lo + 1:hi + 1] == v + h * a)
            for fraction in (0.2, 0.4, 0.6, 0.8):
                dt = fraction * h
                samples.append(p + dt * v + 0.5 * dt**2 * a)
            offset = pos[:, hi] - center
            opt.subject_to(ca.dot(offset, normal) == 0)
            opt.subject_to(ca.sumsqr(offset) <= 0.035**2)
            axial = ca.dot(vel[:, hi], normal)
            opt.subject_to(axial >= 0.2)
            if not confirmed[section]:
                # Leave time to respond to the real gate pose and limit entry obliquity.
                opt.subject_to(ca.sumsqr(vel[:, hi]) <= 2.05**2)
                opt.subject_to(ca.sumsqr(vel[:, hi] - axial * normal) <= (0.4 * axial)**2)
        samples = ca.horzcat(*samples)
        for i, (lower, upper) in enumerate(obs["path_position_bounds"]):
            opt.subject_to(opt.bounded(float(lower), samples[i, :], float(upper)))
        for obstacle, radius in zip(obs["obstacles_pos"], self.obstacle_radii(obs), strict=True):
            opt.subject_to(ca.sum1((samples[:2, :] - obstacle[:2])**2) >= (radius + 0.009)**2)
        cfg = self.planner.config
        frames = Rotation.from_quat(obs["gate_frame_quaternions"]).as_matrix()
        for center, frame in zip(obs["gate_frame_positions"], frames, strict=True):
            local = ca.DM(frame.T) @ (samples - center)
            x, y, z = local[0, :], local[1, :], local[2, :]
            over_y = ca.fmax(ca.fabs(y) - 0.36, 0)
            over_z = ca.fmax(ca.fabs(z) - 0.36, 0)
            for side in (-0.28, 0.28):
                opt.subject_to(x**2 + (z - side)**2 + over_y**2 >= (cfg.gate_bar_clearance + 0.009)**2)
                opt.subject_to(x**2 + (y - side)**2 + over_z**2 >= (cfg.gate_bar_clearance + 0.009)**2)
            stand_z = ca.fmax(ca.fmax(z + 0.36, -1.36 - z), 0)
            opt.subject_to(x**2 + y**2 + stand_z**2 >= (cfg.gate_stand_clearance + 0.009)**2)
        opt.minimize(ca.sum1(time))
        arc = np.r_[np.concatenate([
            np.linspace(a, b, intervals, endpoint=False) for a, b in zip(guess[:-1], guess[1:])
        ]), guess[-1]]
        opt.set_initial(time, np.clip(np.diff(guess) / 2, 0.12, 4.9))
        opt.set_initial(pos, reference.arc_spline(arc).T)
        opt.set_initial(vel, 2 * reference.arc_spline(arc, 1).T)
        opt.solver("ipopt", {"print_time": False}, {
            "print_level": 0, "sb": "yes", "max_iter": 200, "max_cpu_time": 3.0,
        })
        try:
            solution = opt.solve()
        except RuntimeError:
            return None
        times = np.r_[0, np.cumsum(np.repeat(solution.value(time) / intervals, intervals))]
        motion = CubicHermiteSpline(times, solution.value(pos).T, solution.value(vel).T)
        dense = motion(np.linspace(0, times[-1], max(401, int(times[-1] / 0.01) + 1)))
        direction = motion(times[-1], 1)
        direction /= max(np.linalg.norm(direction), 1e-6)
        for exit_length in (0.65, 0.42, 0.25):
            tail = dense[-1] + np.linspace(0.02, exit_length, 24)[:, None] * direction
            candidate = self._make_result(np.vstack((dense, tail)), obs, reference)
            if candidate is not None:
                candidate = self._join_takeoff(reference, candidate, obs)
                if candidate is not None and candidate.total_length < reference.total_length:
                    return candidate
        return None

    def _join_takeoff(self, reference, candidate, obs):
        """Preserve the legacy takeoff and blend into the optimized second sector."""
        if len(reference.gate_thetas) < 2:
            return None
        ref_gate, ref_next = reference.gate_thetas[:2]
        opt_gate, opt_next = candidate.gate_thetas[:2]
        blend_fraction = 0.64
        ref_end = ref_gate + blend_fraction * (ref_next - ref_gate)
        opt_end = opt_gate + blend_fraction * (opt_next - opt_gate)
        u = np.linspace(0, 1, max(25, int(np.ceil(max(ref_end - ref_gate, opt_end - opt_gate) / 0.02))))
        weight = (10 * u**3 - 15 * u**4 + 6 * u**5)[:, None]
        prefix = reference.arc_spline(np.linspace(0, ref_gate, max(3, int(ref_gate / 0.02) + 1)))
        existing = reference.arc_spline(ref_gate + u * (ref_end - ref_gate))
        optimized = candidate.arc_spline(opt_gate + u * (opt_end - opt_gate))
        bridge = (1 - weight) * existing + weight * optimized
        suffix_end = candidate.arc_spline.x[-1]
        suffix = candidate.arc_spline(np.linspace(
            opt_end, suffix_end, max(3, int(np.ceil((suffix_end - opt_end) / 0.02)) + 1)
        ))
        return self._make_result(np.vstack((prefix, bridge[1:], suffix[1:])), obs, reference)

    def local_repair(
        self,
        obs: dict,
        reference: TrajectoryResult,
        theta: float,
        passed_since_plan: int,
        previous_quaternions: np.ndarray,
    ) -> TrajectoryResult | None:
        """Trim the reference, shift observed gates, and repair at most one local span."""
        if passed_since_plan < 0 or reference.arc_spline is None:
            return None
        gate_arc = reference.gate_thetas[passed_since_plan:]
        previous_centers = reference.gate_positions[passed_since_plan:]
        if not len(gate_arc) or len(gate_arc) != len(obs["gates_pos"]):
            return None
        old_path = reference.arc_spline
        end = old_path.x[-1]
        near_end = min(theta + 0.2, gate_arc[0] - 0.025)
        near_start = max(0.0, theta - 0.25)
        if near_end <= near_start:
            return None
        window = np.linspace(near_start, near_end, 21)
        near = old_path(window)
        distances = np.linalg.norm(near - obs["pos"], axis=1)
        best = int(np.argmin(distances))
        if distances[best] > 0.25:
            return None
        start = window[best]
        arc = np.linspace(start, end, max(3, int(np.ceil((end - start) / 0.028)) + 1))
        points = old_path(arc)
        rotations = Rotation.from_quat(obs["gates_quat"]) * Rotation.from_quat(
            previous_quaternions
        ).inv()
        original = points.copy()
        for i, (gate_s, before, after, rotation) in enumerate(zip(
            gate_arc, previous_centers, obs["gates_pos"], rotations, strict=True
        )):
            shift = after - before
            if np.linalg.norm(shift) < 1e-5 and rotation.magnitude() < 1e-5:
                continue
            if np.linalg.norm(shift) > 0.27:
                return None
            neighbor = min(
                gate_s - gate_arc[i - 1] if i else np.inf,
                gate_arc[i + 1] - gate_s if i + 1 < len(gate_arc) else np.inf,
            )
            width = min(0.72, 0.49 * neighbor)
            weight = np.maximum(0, 1 - ((arc - gate_s) / width)**2)**3
            points += weight[:, None] * (rotation.apply(original - before) + after - original)
        width = min(0.4, 0.65 * (gate_arc[0] - start))
        u = np.clip((arc - start) / width, 0, 1)
        points += (1 - 3 * u**2 + 2 * u**3)[:, None] * (obs["pos"] - points[0])

        candidate = self._make_result(points, obs, reference)
        if candidate is not None:
            return candidate
        return self._repair_obstacle_span(arc, points, gate_arc, obs, reference)

    def _repair_obstacle_span(self, arc, points, gate_arc, obs, reference):
        radii = self.obstacle_radii(obs)
        origins = obs["obstacles_pos"][:, :2]
        distances = np.linalg.norm(points[:, None, :2] - origins, axis=-1)
        hits = distances < radii
        colliding = np.flatnonzero(np.any(hits, axis=0))
        if len(colliding) != 1:
            return None
        obstacle = int(colliding[0])
        near = np.flatnonzero(hits[:, obstacle])
        first = max(0, np.searchsorted(arc, arc[near[0]] - 0.28) - 1)
        last = min(len(arc) - 1, int(np.searchsorted(arc, arc[near[-1]] + 0.28)))
        if first == 0 or last <= first + 2 or np.any(
            (gate_arc > arc[first] - 0.12) & (gate_arc < arc[last] + 0.12)
        ):
            return None
        if arc[last] - arc[first] > 2.1:
            return None
        u = (arc[first:last + 1] - arc[first]) / (arc[last] - arc[first])
        chord = (1 - u[:, None]) * points[first] + u[:, None] * points[last]
        direction = (points[last] - points[first])[:2]
        if np.linalg.norm(direction) < 1e-6:
            return None
        normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
        span = points[first:last + 1]
        weight = np.sin(np.pi * u)[:, None]**2
        center = len(span) // 2
        options = [span + weight * (chord - span)]
        for sign in (-1, 1):
            via = span[center].copy()
            via[:2] = origins[obstacle] + sign * (radii[obstacle] + 0.075) * normal
            options.append(span + weight * (via - span[center]))
        valid = []
        for option in options:
            repaired = points.copy()
            repaired[first:last + 1] = option
            result = self._make_result(repaired, obs, reference)
            if result is not None:
                valid.append(result)
        return min(valid, key=lambda result: result.total_length, default=None)
