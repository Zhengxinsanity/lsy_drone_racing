"""
Path Planning Module for Drone Racing
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, List, Tuple, Optional
from dataclasses import dataclass, field
from pathlib import Path
from itertools import product

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from numpy.typing import NDArray

    SectorTime = Callable[[NDArray, NDArray, NDArray, NDArray, NDArray], float]


# =============================================================================
# Data Classes for Configuration
# =============================================================================

@dataclass
class PathConfig:
    """Configuration for path planning."""
    # Waypoint generation
    approach_distance: float = 0.42         # Distance before/after gate center
    num_intermediate_points: int = 3        # Entry, center and exit
    
    # Detour settings
    angle_threshold: float = 120.0          # Angle threshold for backtracking detection (degrees)
    detour_distance: float = 0.65           # Distance from gate center for detour
    
    # Obstacle avoidance
    safety_distance: float = 0.3            # Minimum distance from obstacles (meters)
    obstacle_clearance_margin: float = 0.02  # Small buffer beyond the hard safety distance
    unobserved_obstacle_margin: float = 0.04
    observed_obstacle_clearance_reduction: float = 0.0
    smooth_obstacle_detours: bool = True     # Prefer gradual bypasses for cylindrical obstacles
    gate_bar_clearance: float = 0.23         # Clearance around the gate side bars (meters)
    gate_stand_clearance: float = 0.24       # Clearance around the post under the gate
    
    # Arc-length reparameterization
    arc_step: float = 0.05                  # Arc length sampling step
    arc_epsilon: float = 1e-5               # Convergence threshold
    
    # Trajectory extension
    extend_length: float = 0.1              # Extension length at trajectory end
    finish_braking_extension: float = 0.45  # Extra runout only if the finish exit is clear

    def measured_obstacle_clearance(self) -> float:
        return max(0.0, self.safety_distance - self.observed_obstacle_clearance_reduction)


@dataclass
class TrajectoryResult:
    """Result of trajectory planning."""
    spline: CubicSpline                     # Main trajectory spline
    arc_spline: Optional[CubicSpline]       # Arc-length parameterized spline
    waypoints: NDArray[np.floating]         # Original waypoints
    total_length: float                     # Total arc length
    gate_thetas: Optional[NDArray]          # Arc-length parameters at gates
    gate_positions: Optional[NDArray] = None  # Gate positions
    gate_normals: Optional[NDArray] = None    # Gate normals
    obstacle_positions: Optional[NDArray] = None  # Obstacle positions
    trajectory_duration: float = 30.0         # Trajectory duration


# =============================================================================
# Composite Spline for Multi-Stage Trajectories
# =============================================================================

class CompositeSpline:
    """Composite spline combining two trajectory segments."""
    
    def __init__(self, first: CubicSpline, second: CubicSpline, offset: float):
        self.trajectory_1 = first
        self.trajectory_2 = second
        self.offset = offset
        self.x = np.concatenate([first.x, second.x + offset])
    
    def __call__(self, t):
        if np.isscalar(t):
            return self.trajectory_1(t) if t < self.offset else self.trajectory_2(t - self.offset)
        return np.array([self(t_i) for t_i in t])
    
    def derivative(self, order: int = 1):
        return CompositeSpline(
            self.trajectory_1.derivative(order),
            self.trajectory_2.derivative(order),
            self.offset,
        )


# =============================================================================
# Gate Frame Utilities
# =============================================================================

class GateFrameExtractor:
    """Utility class for extracting gate coordinate frames from quaternions."""
    
    @staticmethod
    def extract_frames(
        gates_quaternions: NDArray[np.floating]
    ) -> Tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
        """
        Extract complete local coordinate frames for each gate.
        
        Args:
            gates_quaternions: Array of gate orientations as quaternions [x, y, z, w].
            
        Returns:
            Tuple of (normals, y_axes, z_axes):
            - normals: Gate normal vectors (x-axis, penetration direction)
            - y_axes: Gate width direction (left-right)
            - z_axes: Gate height direction (up-down)
        """
        rotations = Rotation.from_quat(gates_quaternions)
        rotation_matrices = rotations.as_matrix()
        
        normals = rotation_matrices[:, :, 0]   # First column: normal (x-axis)
        y_axes = rotation_matrices[:, :, 1]    # Second column: width (y-axis)
        z_axes = rotation_matrices[:, :, 2]    # Third column: height (z-axis)
        
        return normals, y_axes, z_axes
    
    @staticmethod
    def extract_normals(gates_quaternions: NDArray[np.floating]) -> NDArray[np.floating]:
        """Extract only gate normal vectors."""
        rotations = Rotation.from_quat(gates_quaternions)
        rotation_matrices = rotations.as_matrix()
        return rotation_matrices[:, :, 0]


# =============================================================================
# Path Planning Core
# =============================================================================

class PathPlanner:
    """
    Main path planning class combining stability and speed optimizations.
    
    This class provides methods for:
    - Generating waypoints from gate positions
    - Adding detour waypoints for backtracking gates
    - Avoiding obstacles with safety margins
    - Arc-length parameterization for uniform speed
    - Trajectory extension for MPC prediction horizon
    """
    
    def __init__(self, config: Optional[PathConfig] = None):
        """
        Initialize the path planner.
        
        Args:
            config: Path planning configuration. Uses defaults if None.
        """
        self.config = config or PathConfig()
        self._debug_info = {}
    
    # =========================================================================
    # Waypoint Generation
    # =========================================================================
    
    def generate_waypoints(
        self,
        initial_position: NDArray[np.floating],
        gate_positions: NDArray[np.floating],
        gate_normals: NDArray[np.floating],
        approach_distance: Optional[float] = None,
        num_points: Optional[int] = None
    ) -> NDArray[np.floating]:
        """
        Generate waypoints based on gate positions.
        
        Creates multiple waypoints around each gate to ensure smooth passage.
        
        Args:
            initial_position: Starting position of the drone.
            gate_positions: Positions of all gates (N, 3).
            gate_normals: Normal vectors of all gates (N, 3).
            approach_distance: Distance before/after gate center (optional).
            num_points: Number of points around each gate (optional).
            
        Returns:
            Array of waypoints (M, 3) including initial position.
        """
        approach_dist = approach_distance or self.config.approach_distance
        n_points = num_points or self.config.num_intermediate_points
        num_gates = gate_positions.shape[0]
        
        # Shorten approach and exit lines when neighboring gates are close.
        entry = np.full(num_gates, approach_dist)
        exit = entry.copy()
        spacing = np.linalg.norm(np.diff(gate_positions, axis=0), axis=1)
        neighbor_offset = np.clip(0.3 * spacing, 0.25 * approach_dist, approach_dist)
        entry[1:] = neighbor_offset
        exit[:-1] = neighbor_offset
        if num_gates:
            # A replan inside the approach segment must not send the drone back to its start.
            distance_to_plane = np.dot(gate_positions[0] - initial_position, gate_normals[0])
            if 0 < distance_to_plane < entry[0]:
                entry[0] = 0.5 * distance_to_plane

        # Keep the gate center on the reference with symmetric sampling in each half.
        waypoints_per_gate = []
        for i in range(n_points):
            alpha = i / (n_points - 1) if n_points > 1 else 0.0
            fraction = 2 * alpha - 1
            offset = fraction * (entry if fraction < 0 else exit)
            waypoints_per_gate.append(gate_positions + offset[:, None] * gate_normals)
        
        # Reshape to (num_gates * n_points, 3)
        stacked = np.stack(waypoints_per_gate, axis=1)
        waypoints = stacked.reshape(-1, 3)
        
        # Prepend initial position
        return np.vstack([initial_position, waypoints])
    
    # =========================================================================
    # Detour Waypoint Insertion
    # =========================================================================
    
    def add_detour_waypoints(
        self,
        waypoints: NDArray[np.floating],
        gate_positions: NDArray[np.floating],
        gate_normals: NDArray[np.floating],
        gate_y_axes: NDArray[np.floating],
        gate_z_axes: NDArray[np.floating],
        num_intermediate_points: Optional[int] = None,
        angle_threshold: Optional[float] = None,
        detour_distance: Optional[float] = None,
        obstacle_positions: Optional[NDArray] = None,
        obstacle_safety_distances: Optional[NDArray] = None,
        obstacle_3d_mask: Optional[NDArray] = None,
        position_bounds: Optional[NDArray] = None,
    ) -> NDArray[np.floating]:
        """
        Add detour waypoints for gates that require backtracking.
        
        Detects when the path between consecutive gates requires going
        backwards through the current gate, and inserts detour waypoints
        to navigate around the gate.
        
        Args:
            waypoints: Original waypoints array (N, 3).
            gate_positions: Positions of all gates.
            gate_normals: Normal vectors (x-axes) of all gates.
            gate_y_axes: Y-axes (width direction) of all gates.
            gate_z_axes: Z-axes (height direction) of all gates.
            num_intermediate_points: Points per gate (for index calculation).
            angle_threshold: Angle threshold for backtracking detection (degrees).
            detour_distance: Distance from gate center for detour waypoint.
            obstacle_positions: Reported obstacles and gate geometry used to
                check alternative detours. Omit to use the geometric heuristic.
            obstacle_safety_distances: Clearance required for each obstacle.
            obstacle_3d_mask: Obstacles checked in 3D instead of the XY plane.
            position_bounds: Lower and upper position bounds along each axis.
            
        Returns:
            Modified waypoints array with detour waypoints inserted.
        """
        n_points = num_intermediate_points or self.config.num_intermediate_points
        angle_thresh = angle_threshold or self.config.angle_threshold
        detour_dist = detour_distance or self.config.detour_distance
        
        num_gates = gate_positions.shape[0]
        waypoints_list = list(waypoints)
        inserted_count = 0
        
        self._debug_info['detour_analysis'] = []
        self._debug_info['gate_approach_detours'] = []

        def choose_detour(preferred, gate_index, start, end):
            if obstacle_positions is None:
                return preferred
            center = gate_positions[gate_index]
            side = gate_y_axes[gate_index]
            above = gate_z_axes[gate_index]
            axes = np.array([
                side, -side, above, (side + above) / np.sqrt(2), (-side + above) / np.sqrt(2)
            ])
            return self._select_detour(
                start, end, preferred, center + detour_dist * axes, obstacle_positions,
                obstacle_safety_distances, obstacle_3d_mask, position_bounds,
            )
        
        for i in range(num_gates - 1):
            # Calculate indices accounting for previously inserted waypoints
            last_idx_gate_i = 1 + (i + 1) * n_points - 1 + inserted_count
            first_idx_gate_i_plus_1 = 1 + (i + 1) * n_points + inserted_count
            
            if last_idx_gate_i >= len(waypoints_list) or first_idx_gate_i_plus_1 >= len(waypoints_list):
                break
            
            # Get the two waypoints
            p1 = waypoints_list[last_idx_gate_i]
            p2 = waypoints_list[first_idx_gate_i_plus_1]

            next_gate_center = gate_positions[i + 1]
            next_gate_normal = gate_normals[i + 1]
            start_local_x = np.dot(p1 - next_gate_center, next_gate_normal)
            entry_local_x = np.dot(p2 - next_gate_center, next_gate_normal)
            if start_local_x * entry_local_x < 0:
                alpha = -start_local_x / (entry_local_x - start_local_x)
                plane_intersection = p1 + alpha * (p2 - p1)
                intersection_offset = plane_intersection - next_gate_center
                intersection_y = np.dot(intersection_offset, gate_y_axes[i + 1])
                intersection_z = np.dot(intersection_offset, gate_z_axes[i + 1])

                if abs(intersection_y) < 0.45 and abs(intersection_z) < 0.45:
                    side = np.sign(intersection_y)
                    if side == 0:
                        start_y = np.dot(p1 - next_gate_center, gate_y_axes[i + 1])
                        side = np.sign(start_y) or 1.0
                    detour_waypoint = (
                        next_gate_center + detour_dist * side * gate_y_axes[i + 1]
                    )
                    detour_waypoint = choose_detour(
                        detour_waypoint, i + 1, [p1], [p2, next_gate_center]
                    )
                    waypoints_list.insert(first_idx_gate_i_plus_1, detour_waypoint)
                    inserted_count += 1
                    self._debug_info['gate_approach_detours'].append({
                        'gate_index': i + 1,
                        'detour_waypoint': detour_waypoint.copy(),
                    })
            
            # Calculate vector from p1 to p2
            v = p2 - p1
            v_norm = np.linalg.norm(v)
            
            if v_norm < 1e-6:
                continue
            
            # Calculate angle between this vector and gate i's normal
            normal_i = gate_normals[i]
            cos_angle = np.clip(np.dot(v, normal_i) / v_norm, -1.0, 1.0)
            angle_deg = np.degrees(np.arccos(cos_angle))
            
            # Check if backtracking is detected
            if angle_deg > angle_thresh:
                gate_center = gate_positions[i]
                y_axis = gate_y_axes[i]
                z_axis = gate_z_axes[i]
                
                # Project vector onto gate plane
                v_proj = v - np.dot(v, normal_i) * normal_i
                v_proj_norm = np.linalg.norm(v_proj)
                
                if v_proj_norm < 1e-6:
                    detour_direction = y_axis
                else:
                    v_proj_y = np.dot(v_proj, y_axis)
                    v_proj_z = np.dot(v_proj, z_axis)
                    proj_angle = np.degrees(np.arctan2(v_proj_z, v_proj_y))
                    
                    # Determine detour direction based on angle
                    if -90 <= proj_angle < 45:
                        detour_direction = y_axis
                    elif 45 <= proj_angle < 135:
                        detour_direction = z_axis
                    else:
                        detour_direction = -y_axis
                
                # Calculate and insert detour waypoint
                detour_waypoint = gate_center + detour_dist * detour_direction
                next_point = waypoints_list[last_idx_gate_i + 1]
                detour_waypoint = choose_detour(
                    detour_waypoint, i, [gate_center, p1], [next_point]
                )
                if i == num_gates - 2 and n_points == 3 and obstacle_positions is not None:
                    # Bank toward the bypass while keeping a centered gate crossing.
                    first = last_idx_gate_i - 2
                    gate_triplet = np.asarray(waypoints_list[first:last_idx_gate_i + 1])
                    axial_offsets = (gate_triplet - gate_center) @ normal_i
                    toward_turn = (detour_waypoint - gate_center) / detour_dist
                    candidates = []
                    for tilt in (0.25, 0.45):
                        for exit_fraction in (0.65, 1.0):
                            offsets = axial_offsets.copy()
                            offsets[-1] *= exit_fraction
                            candidates.append(
                                gate_center + offsets[:, None] * (normal_i + tilt * toward_turn)
                            )
                    selected = self._select_detour(
                        waypoints_list[max(0, first - 2):first], [detour_waypoint, next_point],
                        gate_triplet, np.asarray(candidates), obstacle_positions,
                        obstacle_safety_distances, obstacle_3d_mask, position_bounds,
                    )
                    waypoints_list[first:last_idx_gate_i + 1] = list(selected)
                insert_position = last_idx_gate_i + 1
                waypoints_list.insert(insert_position, detour_waypoint)
                inserted_count += 1
                
                self._debug_info['detour_analysis'].append({
                    'gate_index': i,
                    'angle': angle_deg,
                    'detour_waypoint': detour_waypoint.copy()
                })
        
        return np.array(waypoints_list)

    def _select_detour(
        self,
        start: list[NDArray],
        end: list[NDArray],
        preferred: NDArray,
        candidates: NDArray,
        obstacles: NDArray,
        clearances: Optional[NDArray],
        use_3d: Optional[NDArray],
        position_bounds: Optional[NDArray],
        min_savings: float = 0.1,
        refine_clear_corridor: bool = False,
        estimate_time: Callable[[NDArray, NDArray], float] | None = None,
    ) -> NDArray:
        """Choose a locally clear turn with a lower estimated traversal time."""
        if clearances is None:
            clearances = np.full(len(obstacles), self.config.safety_distance)
        if use_3d is None:
            use_3d = np.zeros(len(obstacles), dtype=bool)
        required_clearance = clearances + self.config.obstacle_clearance_margin
        obstacle_min = obstacles - required_clearance[:, None]
        obstacle_max = obstacles + required_clearance[:, None]

        def estimate(point):
            spline = self.create_spline(1.0, np.vstack([*start, point, *end]))
            ts = np.linspace(spline.x[0], spline.x[-1], 81)
            points = spline(ts)
            if position_bounds is not None and (
                np.any(points < position_bounds[:, 0]) or np.any(points > position_bounds[:, 1])
            ):
                return np.inf
            # Cull obstacles whose clearance boxes cannot touch the sampled turn.
            overlaps = (obstacle_min <= points.max(axis=0)) & (
                obstacle_max >= points.min(axis=0)
            )
            nearby = overlaps[:, 0] & overlaps[:, 1] & (overlaps[:, 2] | ~use_3d)
            nearby_3d = use_3d[nearby]
            delta = points[:, None] - obstacles[None, nearby]
            distances = np.linalg.norm(delta[:, :, :2], axis=-1)
            distances[:, nearby_3d] = np.linalg.norm(delta[:, nearby_3d], axis=-1)
            if np.any(distances < required_clearance[nearby]):
                return np.inf
            ds = np.linalg.norm(np.diff(points, axis=0), axis=1)
            curvature = self.compute_curvature(spline, ts)
            if estimate_time is not None:
                return estimate_time(points, curvature)
            # Use one nominal speed model to compare all branches consistently.
            speed_squared = np.minimum(3.0**2, 6.5 / np.maximum(curvature, 1e-6))
            if refine_clear_corridor:
                # Equal entry and exit speed budgets for the compared sections.
                speed_squared[[0, -1]] = np.minimum(speed_squared[[0, -1]], 2.2**2)
                self._apply_acceleration_limits(speed_squared, ds, 3.5, 4.2)
            speeds = np.sqrt(speed_squared)
            return float(np.sum(2 * ds / np.maximum(speeds[:-1] + speeds[1:], 0.1)))

        best = preferred
        best_time = estimate(preferred)
        if refine_clear_corridor and estimate_time is None and not np.isfinite(best_time):
            # Leave blocked approaches to the obstacle planner. The local
            # gate optimizer only compares shapes in the same clear corridor.
            return preferred
        time_limit = best_time - min_savings
        for candidate in candidates:
            if np.allclose(candidate, preferred):
                continue
            candidate_time = estimate(candidate)
            if candidate_time < min(best_time, time_limit):
                best, best_time = candidate, candidate_time
        return best

    def _shape_gate_chain(
        self,
        waypoints: NDArray,
        centers: NDArray,
        normals: NDArray,
        confirmed: NDArray,
        obstacles: NDArray,
        clearances: Optional[NDArray],
        use_3d: Optional[NDArray],
        position_bounds: Optional[NDArray],
        sector_time: SectorTime | None = None,
        physical_obstacles: NDArray | None = None,
    ) -> NDArray:
        """Compare adjacent gate tangents together while preserving the crossing points."""
        if len(centers) < 2 or self.config.num_intermediate_points != 3:
            return waypoints

        # Match consecutive occurrences, including a gate visited twice.
        centers_indices = []
        search_start = 1
        for center in centers:
            matches = np.flatnonzero(
                np.linalg.norm(waypoints[search_start:] - center, axis=1) < 1e-6
            )
            if not len(matches):
                return waypoints
            index = search_start + int(matches[0])
            centers_indices.append(index)
            search_start = index + 2

        result = waypoints.copy()
        for i, (left, right) in enumerate(zip(centers_indices[:-1], centers_indices[1:])):
            if not (confirmed[i] or confirmed[i + 1]):
                continue
            first, last = left - 1, right + 2
            reference = result[first:last].copy()
            alternatives = []
            turn_shapes = (
                (0.25, 1.0), (0.35, 0.82), (0.18, 0.9), (0.45, 0.76), (0.52, 0.65), (0.0, 0.70),
            )
            for tilt, reach in turn_shapes:
                candidate = reference.copy()
                for index, gate in ((left, i), (right, i + 1)):
                    if not confirmed[gate]:
                        continue
                    center, normal = centers[gate], normals[gate]
                    # Follow adjacent detours as well as the next gate center.
                    before = center - result[index - 2]
                    after = result[min(index + 2, len(result) - 1)] - center
                    bisector = (
                        before / max(float(np.linalg.norm(before)), 1e-6)
                        + after / max(float(np.linalg.norm(after)), 1e-6)
                    )
                    transverse = bisector - np.dot(bisector, normal) * normal
                    transverse /= max(float(np.linalg.norm(transverse)), 1.0)
                    direction = normal + tilt * transverse
                    anchors = result[index - 1:index + 2] - center
                    offsets = anchors @ normal
                    offsets[-1] *= reach
                    candidate[index - 1 - first:index + 2 - first] = (
                        center + offsets[:, None] * direction
                    )
                alternatives.append(candidate)
            result[first:last] = self._select_detour(
                list(result[max(0, first - 2):first]), list(result[last:last + 2]),
                reference, np.asarray(alternatives), obstacles, clearances, use_3d,
                position_bounds, min_savings=0.045, refine_clear_corridor=True,
                estimate_time=(
                    lambda points, curvature: sector_time(
                        points, curvature, centers[i:i + 2], confirmed[i:i + 2],
                        physical_obstacles,
                    )
                ) if sector_time is not None else None,
            )
        return result
    
    # =========================================================================
    # Obstacle Avoidance
    # =========================================================================

    def _smooth_cylinder_bypass(
        self, points, collision, center, radius, obstacles, clearances, use_3d,
        protected_positions, bounds, retain_prefix,
    ):
        """Find a clear lateral offset with zero slope and curvature at the joins."""
        hits = np.flatnonzero(collision)
        if not len(hits) or len(hits) != hits[-1] - hits[0] + 1:
            return None
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        # Give a gradual turn more room only where it cannot interfere with gates
        # or a second obstacle. Each candidate still passes the clearance checks.
        other_posts = np.linalg.norm(obstacles[~use_3d, :2] - center[:2], axis=1)
        frame_distances = np.linalg.norm(obstacles[use_3d, :2] - center[:2], axis=1)
        isolated = (
            protected_positions is not None
            and np.all(np.linalg.norm(protected_positions[:, :2] - center[:2], axis=1) >= 1.15)
            and np.count_nonzero(other_posts < 0.85) == 1
            and np.all(frame_distances >= 0.85)
        )
        leads = ((0.6, 0.6), (0.85, 0.85), (1.1, 1.1))
        if isolated:
            leads += (
                (1.25, 1.25), (1.45, 1.45), (1.65, 1.65),
                (1.35, 0.85), (0.85, 1.35), (0.40, 1.10), (1.10, 0.40),
            )
        reference = None
        alternatives = []
        for approach, departure in leads:
            first = int(np.searchsorted(arc, arc[hits[0]] - approach))
            last = int(np.searchsorted(arc, arc[hits[-1]] + departure))
            if first < 1 or last >= len(points) - 1 or last < first + 5:
                continue
            if arc[first] < retain_prefix:
                continue
            section = points[first:last + 1]
            gate_distance = np.inf
            if protected_positions is not None:
                gate_distance = np.min(
                    np.linalg.norm(section[:, None] - protected_positions, axis=-1), initial=np.inf
                )
            if gate_distance < (0.72 if isolated else 0.9):
                continue
            chord = section[-1, :2] - section[0, :2]
            length = np.linalg.norm(chord)
            span = arc[last] - arc[first]
            if length < 0.8 * span or span < 1e-6:
                continue
            forward = chord / length
            lateral = np.array([-forward[1], forward[0]])
            offset = section[:, :2] - center[:2]
            axial = offset @ forward
            side = offset @ lateral
            affected = np.abs(axial) < radius
            if not np.any(affected):
                continue
            u = (arc[first:last + 1] - arc[first]) / span
            envelope = 4 * u * (1 - u)
            taper = envelope**3
            # The wider taper spreads the lateral shift while keeping C2 joins.
            tapers = (taper, taper * (2 - envelope)) if isolated else (taper,)
            needed = np.sqrt(radius**2 - axial[affected]**2)
            for weight, sign in product(tapers, (-1, 1)):
                if np.any(weight[affected] < 0.15):
                    continue
                original_shape = approach == departure and approach <= 1.1 and weight is taper
                gate_buffer = 0.72 if isolated and not original_shape else 0.9
                if gate_distance < gate_buffer:
                    continue
                amplitude = max(0.0, np.max((needed - sign * side[affected]) / weight[affected]))
                if amplitude > 1.75 * radius:
                    continue
                candidate = section.copy()
                candidate[:, :2] += (sign * amplitude * weight)[:, None] * lateral
                if protected_positions is not None and np.any(
                    np.linalg.norm(candidate[:, None] - protected_positions, axis=-1) < gate_buffer
                ):
                    continue
                if bounds is not None and np.any(
                    (candidate < bounds[:, 0]) | (candidate > bounds[:, 1])
                ):
                    continue
                # Check the junction against every gate frame, including passed gates.
                # Retain more tracking clearance when the shorter blend is used.
                if gate_buffer < 0.9 and np.any(use_3d):
                    frame_points = self.create_spline(1.0, candidate)
                    frame_samples = frame_points(np.linspace(0.0, frame_points.x[-1], 81))
                    frame_delta = frame_samples[:, None] - obstacles[None, use_3d]
                    if np.any(np.linalg.norm(frame_delta, axis=-1) < clearances[use_3d] + 0.11):
                        continue
                overlaps = np.all(
                    (obstacles[:, :2] - clearances[:, None] <= candidate[:, :2].max(axis=0))
                    & (obstacles[:, :2] + clearances[:, None] >= candidate[:, :2].min(axis=0)),
                    axis=1,
                )
                delta = candidate[:, None] - obstacles[overlaps]
                nearby_3d = use_3d[overlaps]
                distances = np.linalg.norm(delta[:, :, :2], axis=-1)
                distances[:, nearby_3d] = np.linalg.norm(delta[:, nearby_3d], axis=-1)
                if np.any(distances < clearances[overlaps] - 1e-8):
                    continue
                curve = self.create_spline(1.0, candidate)
                samples = np.linspace(curve.x[0], curve.x[-1], 61)
                curvature = self.compute_curvature(curve, samples)
                peak_curvature = np.max(curvature)
                if peak_curvature > 1.1 / radius:
                    continue
                sampled_points = curve(samples)
                steps = np.linalg.norm(np.diff(sampled_points, axis=0), axis=1)
                speed_squared = np.minimum(3.5**2, 7.8 / np.maximum(curvature, 1e-6))
                self._apply_acceleration_limits(speed_squared, steps, 3.5, 4.2)
                speeds = np.sqrt(speed_squared)
                elapsed = float(np.sum(2 * steps / (speeds[:-1] + speeds[1:])))
                delay = elapsed - span / 3.5
                bypass = (first, last, candidate)
                if original_shape:
                    if reference is None or delay < reference[0]:
                        reference = (delay, peak_curvature, bypass)
                if isolated:
                    alternatives.append((delay, peak_curvature, bypass))
        if reference is not None:
            # Keep the original bypass unless a gentler turn costs little extra time.
            delay, peak, bypass = reference
            gentler = [
                option for option in alternatives
                if option[1] <= 0.88 * peak and option[0] <= delay + 0.05
            ]
            if gentler:
                return min(gentler, key=lambda option: (option[1], option[0]))[2]
            return bypass
        if not alternatives:
            return None
        return min(alternatives, key=lambda option: option[0] + 0.14 * radius * option[1])[2]
    
    def avoid_obstacles(
        self,
        waypoints: NDArray[np.floating],
        obstacle_positions: NDArray[np.floating],
        safety_distance: Optional[float] = None,
        trajectory_duration: float = 30.0,
        sampling_freq: float = 100.0,
        obstacle_safety_distances: Optional[NDArray[np.floating]] = None,
        obstacle_3d_mask: Optional[NDArray[np.bool_]] = None,
        protected_positions: Optional[NDArray[np.floating]] = None,
        position_bounds: Optional[NDArray[np.floating]] = None,
        smooth_detours: Optional[bool] = None,
        retain_prefix: float = 0.0,
    ) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
        """
        Modify trajectory to avoid collisions with obstacles.
        
        Detects trajectory segments that pass too close to obstacles and
        inserts new waypoints to steer around them.
        
        Args:
            waypoints: Original waypoints.
            obstacle_positions: Positions of cylindrical obstacles.
            safety_distance: Minimum safe distance from obstacles.
            trajectory_duration: Duration for initial trajectory.
            sampling_freq: Sampling frequency for collision checking.
            obstacle_safety_distances: Optional per-obstacle minimum clearances.
            obstacle_3d_mask: Obstacles checked in 3D instead of the XY plane.
            protected_positions: Gate centers whose approaches should not be reshaped.
            position_bounds: Arena position bounds for new bypasses.
            smooth_detours: Override the configured choice of smooth bypasses.
            retain_prefix: Distance at the start kept unchanged by optional smoothing.
            
        Returns:
            Tuple of (time_parameters, modified_waypoints).
        """
        safe_dist = safety_distance or self.config.safety_distance
        if obstacle_safety_distances is None:
            safe_distances = np.full(len(obstacle_positions), safe_dist)
        else:
            safe_distances = np.asarray(obstacle_safety_distances, dtype=float)
            if safe_distances.shape != (len(obstacle_positions),):
                raise ValueError("obstacle_safety_distances must match obstacle_positions")
            if np.any(~np.isfinite(safe_distances)) or np.any(safe_distances < 0):
                raise ValueError("obstacle clearances must be finite and non-negative")
        if obstacle_3d_mask is None:
            use_3d = np.zeros(len(obstacle_positions), dtype=bool)
        else:
            use_3d = np.asarray(obstacle_3d_mask, dtype=bool)
            if use_3d.shape != (len(obstacle_positions),):
                raise ValueError("obstacle_3d_mask must match obstacle_positions")
        
        # Generate initial trajectory
        trajectory = self.create_spline(trajectory_duration, waypoints)
        
        # Sample trajectory at high resolution
        n_samples = int(sampling_freq * trajectory_duration)
        time_samples = np.linspace(0, trajectory_duration, n_samples)
        trajectory_points = trajectory(time_samples)
        detour_distances = safe_distances + max(
            0.0, self.config.obstacle_clearance_margin
        )
        
        use_smooth = self.config.smooth_obstacle_detours if smooth_detours is None else smooth_detours
        smooth_used = False
        for attempt in range(4):
            for obstacle_index, obstacle_pos in enumerate(obstacle_positions):
                detour_distance = detour_distances[obstacle_index]
                if use_3d[obstacle_index]:
                    distances = np.linalg.norm(
                        trajectory_points - obstacle_pos, axis=1
                    )
                else:
                    distances = np.linalg.norm(
                        trajectory_points[:, :2] - obstacle_pos[:2], axis=1
                    )
                if not np.any(distances < detour_distance):
                    continue

                if use_smooth and attempt == 0 and not use_3d[obstacle_index]:
                    bypass = self._smooth_cylinder_bypass(
                        trajectory_points, distances < detour_distance, obstacle_pos,
                        detour_distance, obstacle_positions, safe_distances, use_3d,
                        protected_positions, position_bounds, retain_prefix,
                    )
                    if bypass is not None:
                        first, last, section = bypass
                        trajectory_points[first:last + 1] = section
                        smooth_used = True
                        continue

                collision_free_times = []
                collision_free_waypoints = []

                is_inside_obstacle = False
                entry_index = None

                for i, inside in enumerate(distances < detour_distance):
                    if inside:
                        if not is_inside_obstacle:
                            is_inside_obstacle = True
                            entry_index = i
                    elif is_inside_obstacle:
                        exit_index = i
                        is_inside_obstacle = False

                        entry_point = trajectory_points[entry_index]
                        exit_point = trajectory_points[exit_index]
                        start_index = max(entry_index - 1, 0)
                        start_direction = trajectory_points[start_index, :2] - obstacle_pos[:2]
                        end_direction = exit_point[:2] - obstacle_pos[:2]
                        path_direction = exit_point[:2] - trajectory_points[start_index, :2]
                        path_norm = np.linalg.norm(path_direction)
                        if path_norm < 1e-6:
                            path_direction = np.array([1.0, 0.0])
                        else:
                            path_direction /= path_norm

                        if np.linalg.norm(start_direction) < 1e-6:
                            start_direction = -path_direction
                        else:
                            start_direction /= np.linalg.norm(start_direction)
                        if np.linalg.norm(end_direction) < 1e-6:
                            end_direction = path_direction
                        else:
                            end_direction /= np.linalg.norm(end_direction)

                        start_angle = np.arctan2(start_direction[1], start_direction[0])
                        end_angle = np.arctan2(end_direction[1], end_direction[0])
                        angle_delta = (end_angle - start_angle + np.pi) % (2 * np.pi) - np.pi
                        if np.isclose(abs(angle_delta), np.pi, atol=0.05):
                            angle_delta = -np.pi

                        alternate_delta = angle_delta - np.sign(angle_delta or 1.0) * 2 * np.pi
                        other_obstacles = np.delete(obstacle_positions, obstacle_index, axis=0)
                        other_detour_distances = np.delete(detour_distances, obstacle_index)
                        other_use_3d = np.delete(use_3d, obstacle_index)

                        def arc_clearance(candidate_delta: float) -> float:
                            candidate_angles = np.linspace(
                                start_angle,
                                start_angle + candidate_delta,
                                max(3, int(np.ceil(abs(candidate_delta) * detour_distance / 0.05))),
                            )
                            candidate_xy = obstacle_pos[:2] + detour_distance * np.column_stack(
                                [np.cos(candidate_angles), np.sin(candidate_angles)]
                            )
                            candidate_z = np.linspace(
                                entry_point[2], exit_point[2], len(candidate_angles)
                            )
                            candidate_points = np.column_stack([candidate_xy, candidate_z])
                            if len(other_obstacles):
                                delta = candidate_points[:, None, :] - other_obstacles[None, :, :]
                                distances = np.linalg.norm(delta[:, :, :2], axis=-1)
                                distances[:, other_use_3d] = np.linalg.norm(
                                    delta[:, other_use_3d, :], axis=-1
                                )
                                clearances = distances - other_detour_distances[None, :]
                                return float(clearances.min())
                            return np.inf

                        alternate_clearance = arc_clearance(alternate_delta)
                        if arc_clearance(angle_delta) < 0:
                            if alternate_clearance >= 0:
                                angle_delta = alternate_delta
                            elif alternate_clearance > arc_clearance(angle_delta):
                                angle_delta = alternate_delta
                        n_arc_samples = max(
                            3, int(np.ceil(abs(angle_delta) * detour_distance / 0.05))
                        )
                        arc_angles = np.linspace(
                            start_angle,
                            start_angle + angle_delta,
                            n_arc_samples,
                            endpoint=False,
                        )
                        for arc_idx, angle in enumerate(arc_angles):
                            fraction = arc_idx / n_arc_samples
                            arc_position = np.array([
                                obstacle_pos[0] + detour_distance * np.cos(angle),
                                obstacle_pos[1] + detour_distance * np.sin(angle),
                                (1 - fraction) * entry_point[2] + fraction * exit_point[2],
                            ])
                            arc_time = (
                                (1 - fraction) * time_samples[entry_index]
                                + fraction * time_samples[exit_index]
                            )
                            collision_free_times.append(arc_time)
                            collision_free_waypoints.append(arc_position)
                        collision_free_times.append(time_samples[exit_index])
                        collision_free_waypoints.append(exit_point)
                    else:
                        collision_free_times.append(time_samples[i])
                        collision_free_waypoints.append(trajectory_points[i])

                if is_inside_obstacle:
                    collision_free_times.append(time_samples[-1])
                    collision_free_waypoints.append(trajectory_points[-1])

                time_samples = np.asarray(collision_free_times)
                trajectory_points = np.asarray(collision_free_waypoints)

            trajectory = self.create_spline(trajectory_duration, trajectory_points)
            validation_times = np.linspace(0.0, trajectory_duration, max(2 * n_samples, 2000))
            validation_points = trajectory(validation_times)
            if not len(obstacle_positions):
                return time_samples, trajectory_points
            delta = validation_points[:, None, :] - obstacle_positions[None, :, :]
            clearances = np.linalg.norm(delta[:, :, :2], axis=-1)
            clearances[:, use_3d] = np.linalg.norm(delta[:, use_3d, :], axis=-1)
            within_bounds = position_bounds is None or np.all(
                (validation_points >= position_bounds[:, 0])
                & (validation_points <= position_bounds[:, 1])
            )
            if np.all(clearances >= safe_distances[None, :]) and (not smooth_used or within_bounds):
                return time_samples, trajectory_points

            time_samples = np.linspace(0.0, trajectory_duration, n_samples)
            trajectory_points = trajectory(time_samples)

        if smooth_used:
            return self.avoid_obstacles(
                waypoints,
                obstacle_positions,
                safety_distance=safety_distance,
                trajectory_duration=trajectory_duration,
                sampling_freq=sampling_freq,
                obstacle_safety_distances=obstacle_safety_distances,
                obstacle_3d_mask=obstacle_3d_mask,
                protected_positions=protected_positions,
                position_bounds=position_bounds,
                smooth_detours=False,
                retain_prefix=retain_prefix,
            )
        return time_samples, trajectory_points
    
    # =========================================================================
    # Spline Generation
    # =========================================================================
    
    def create_spline(
        self,
        duration: float,
        waypoints: NDArray[np.floating]
    ) -> CubicSpline:
        """
        Generate a cubic spline trajectory through waypoints.
        
        Uses arc-length parameterization for more uniform velocity distribution.
        
        Args:
            duration: Total time duration for the trajectory.
            waypoints: Array of 3D waypoints.
            
        Returns:
            CubicSpline object for trajectory evaluation.
        """
        segment_vectors = np.diff(waypoints, axis=0)
        segment_lengths = np.linalg.norm(segment_vectors, axis=1)
        cumulative_arc_length = np.concatenate([[0], np.cumsum(segment_lengths)])
        time_parameters = cumulative_arc_length / (cumulative_arc_length[-1] + 1e-6) * duration
        
        keep = np.r_[True, segment_lengths > 1e-8]
        return CubicSpline(time_parameters[keep], waypoints[keep])
    
    def reparametrize_by_arclength(
        self,
        trajectory: CubicSpline,
        arc_step: Optional[float] = None,
        epsilon: Optional[float] = None
    ) -> CubicSpline:
        """
        Reparametrize trajectory by arc length for uniform speed.
        
        Args:
            trajectory: Input trajectory spline.
            arc_step: Arc length sampling step.
            epsilon: Convergence threshold for iterative refinement.
            
        Returns:
            Arc-length parameterized spline.
        """
        step = arc_step or self.config.arc_step
        eps = epsilon or self.config.arc_epsilon
        
        total_param_range = trajectory.x[-1] - trajectory.x[0]
        
        for _ in range(99):
            n_segments = max(2, int(total_param_range / step))
            t_samples = np.linspace(0.0, total_param_range, n_segments)
            pts = trajectory(t_samples)
            deltas = np.diff(pts, axis=0)
            seg_lengths = np.linalg.norm(deltas, axis=1)
            cum_arc = np.concatenate([[0.0], np.cumsum(seg_lengths)])
            total_param_range = float(cum_arc[-1])
            trajectory = CubicSpline(cum_arc, pts)
            
            if np.std(seg_lengths) <= eps:
                return trajectory
        
        return trajectory
    
    def extend_spline(
        self,
        trajectory: CubicSpline,
        extend_length: Optional[float] = None
    ) -> CubicSpline:
        """
        Extend trajectory along its terminal tangent direction.
        
        Args:
            trajectory: Input trajectory spline.
            extend_length: Extension length.
            
        Returns:
            Extended trajectory spline.
        """
        ext_len = self.config.extend_length if extend_length is None else extend_length
        if ext_len <= 0:
            return trajectory

        end = trajectory.x[-1]
        coefficients = np.zeros_like(trajectory.c[:, :1])
        coefficients[-2, 0] = trajectory(end, 1)
        coefficients[-1, 0] = trajectory(end)
        # SciPy splines may hold an array namespace that cannot be deep-copied.
        extended = CubicSpline.construct_fast(
            trajectory.c.copy(),
            trajectory.x.copy(),
            extrapolate=trajectory.extrapolate,
            axis=trajectory.axis,
        )
        extended.extend(coefficients, np.array([end + ext_len]))
        return extended
    
    # =========================================================================
    # Path Analysis Utilities
    # =========================================================================
    
    def compute_curvature(
        self,
        spline: CubicSpline,
        t_vals: NDArray[np.floating],
        eps: float = 1e-8
    ) -> NDArray[np.floating]:
        """
        Compute curvature along the spline.
        
        Args:
            spline: Trajectory spline.
            t_vals: Parameter values for evaluation.
            eps: Small value for numerical stability.
            
        Returns:
            Curvature values at each t_val.
        """
        v = spline(t_vals, 1)
        a = spline(t_vals, 2)
        cross_term = np.cross(v, a)
        num = np.linalg.norm(cross_term, axis=1)
        den = np.linalg.norm(v, axis=1) ** 3 + eps
        return num / den

    def compute_speed_profile(
        self,
        spline: CubicSpline,
        arc: NDArray[np.floating],
        limits: NDArray[np.floating],
        lateral_accel: float,
        forward_accel: float,
        braking_accel: float,
    ) -> NDArray[np.floating]:
        """Combine local speed limits with acceleration and braking lookahead."""
        curvature = self.compute_curvature(spline, arc)
        speed_squared = np.minimum(limits**2, lateral_accel / np.maximum(curvature, 1e-6))
        self._apply_acceleration_limits(speed_squared, np.diff(arc), forward_accel, braking_accel)
        return np.sqrt(speed_squared)

    @staticmethod
    def _apply_acceleration_limits(speed_squared, steps, forward_accel, braking_accel):
        """Propagate longitudinal acceleration and braking limits across samples."""
        for i, step in enumerate(steps, start=1):
            speed_squared[i] = min(
                speed_squared[i], speed_squared[i - 1] + 2 * forward_accel * step
            )
        for i in range(len(steps) - 1, -1, -1):
            speed_squared[i] = min(
                speed_squared[i], speed_squared[i + 1] + 2 * braking_accel * steps[i]
            )
    
    def find_closest_point(
        self,
        trajectory: CubicSpline,
        position: NDArray[np.floating],
        sample_interval: float = 0.05
    ) -> Tuple[float, NDArray[np.floating]]:
        """
        Find the closest point on trajectory to a given position.
        
        Args:
            trajectory: Trajectory spline.
            position: Query position (3,).
            sample_interval: Sampling interval for search.
            
        Returns:
            Tuple of (parameter_value, closest_point).
        """
        total_length = float(trajectory.x[-1])
        t_samples = np.arange(0.0, total_length, sample_interval)
        if t_samples.size == 0:
            return 0.0, trajectory(0.0)
        
        points = trajectory(t_samples)
        dists = np.linalg.norm(points - position, axis=1)
        idx_min = int(np.argmin(dists))
        
        return idx_min * sample_interval, points[idx_min]
    
    def get_gate_parameters(
        self,
        trajectory: CubicSpline,
        gate_positions: NDArray[np.floating],
        sample_interval: float = 0.05
    ) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
        """
        Get arc-length parameters corresponding to gate positions.
        
        Args:
            trajectory: Arc-length parameterized trajectory.
            gate_positions: Gate center positions.
            sample_interval: Sampling interval for search.
            
        Returns:
            Tuple of (theta_values, interpolated_positions).
        """
        theta_list = []
        pos_list = []
        
        arc = np.r_[np.arange(0.0, trajectory.x[-1], sample_interval), trajectory.x[-1]]
        points = trajectory(arc)
        # Match each pass near its own local distance minimum. A globally nearest
        # point is ambiguous when a gate appears more than once in the order.
        upper = len(arc)
        for gate_center in reversed(gate_positions):
            distances = np.linalg.norm(points[:upper] - gate_center, axis=1)
            index = int(np.argmin(distances))
            matches = np.flatnonzero(
                (distances[1:-1] <= distances[:-2])
                & (distances[1:-1] <= distances[2:])
                & (distances[1:-1] < 0.12)
            )
            if len(matches):
                index = int(matches[-1] + 1)
            theta_list.append(arc[index])
            pos_list.append(points[index])
            upper = max(index, 1)
        
        return np.array(theta_list[::-1]), np.array(pos_list[::-1])
    
    # =========================================================================
    # Complete Path Planning Pipeline
    # =========================================================================
    
    def plan_trajectory(
        self,
        obs: dict[str, NDArray[np.floating]],
        trajectory_duration: float = 30.0,
        sampling_freq: float = 100.0,
        for_mpcc: bool = True,
        mpcc_extension_length: float = 0.0,
        sector_time: SectorTime | None = None,
    ) -> TrajectoryResult:
        """
        Complete path planning pipeline.
        
        Args:
            obs: Observation dictionary containing:
                - 'pos': Current drone position
                - 'gates_pos': Gate positions
                - 'gates_quat': Gate quaternions
                - 'obstacles_pos': Obstacle positions
            trajectory_duration: Total trajectory duration.
            sampling_freq: Sampling frequency for collision checking.
            for_mpcc: Whether to prepare trajectory for MPCC controller.
            mpcc_extension_length: Extension length for MPCC prediction.
            
        Returns:
            TrajectoryResult with trajectory and metadata.
        """
        # Extract data from observation
        initial_pos = obs['pos']
        gate_positions = obs['gates_pos']
        gate_quats = obs['gates_quat']
        obstacle_positions = obs['obstacles_pos']
        obstacle_safety_distances = np.full(len(obstacle_positions), self.config.safety_distance)
        obstacle_observed = obs.get("obstacles_visited")
        gate_frame_positions = obs.get("gate_frame_positions")
        if obstacle_observed is not None:
            observed = np.asarray(obstacle_observed, dtype=bool)
            isolated = observed.copy()
            frame_centers = gate_positions if gate_frame_positions is None else gate_frame_positions
            gate_distance = np.linalg.norm(
                obstacle_positions[:, None, :2] - frame_centers[None, :, :2], axis=-1
            )
            isolated &= np.all(gate_distance >= 0.85, axis=1)
            separations = np.linalg.norm(
                obstacle_positions[:, None, :2] - obstacle_positions[None, :, :2], axis=-1
            )
            np.fill_diagonal(separations, np.inf)
            isolated &= np.all(separations >= 0.85, axis=1)
            obstacle_safety_distances[isolated] = self.config.measured_obstacle_clearance()
            obstacle_safety_distances[~observed] += self.config.unobserved_obstacle_margin
        obstacle_3d_mask = None
        gate_frame_quaternions = obs.get('gate_frame_quaternions')
        if gate_frame_positions is not None and len(gate_frame_positions):
            _, gate_frame_y_axes, gate_frame_z_axes = GateFrameExtractor.extract_frames(
                gate_frame_quaternions
            )
            gate_bar_positions = []
            for bar_offset in np.linspace(-0.36, 0.36, 5):
                gate_bar_positions.extend([
                    gate_frame_positions + 0.28 * gate_frame_y_axes + bar_offset * gate_frame_z_axes,
                    gate_frame_positions - 0.28 * gate_frame_y_axes + bar_offset * gate_frame_z_axes,
                    gate_frame_positions + 0.28 * gate_frame_z_axes + bar_offset * gate_frame_y_axes,
                    gate_frame_positions - 0.28 * gate_frame_z_axes + bar_offset * gate_frame_y_axes,
                ])
            gate_bar_positions = np.concatenate(gate_bar_positions, axis=0)
            # The simulated stand continues below the bottom bar. Sample its
            # axis so a shortcut under an unrelated gate avoids the stand.
            stand_offsets = np.arange(0.41, 1.37, 0.14)
            stand_positions = (
                gate_frame_positions[:, None, :] - stand_offsets[None, :, None]
                * gate_frame_z_axes[:, None, :]
            ).reshape(-1, 3)
            obstacle_safety_distances = np.concatenate([
                obstacle_safety_distances,
                np.full(len(gate_bar_positions), self.config.gate_bar_clearance),
                np.full(len(stand_positions), self.config.gate_stand_clearance),
            ])
            obstacle_3d_mask = np.concatenate([
                np.zeros(len(obstacle_positions), dtype=bool),
                np.ones(len(gate_bar_positions), dtype=bool),
                np.ones(len(stand_positions), dtype=bool),
            ])
            obstacle_positions = np.concatenate(
                [obstacle_positions, gate_bar_positions, stand_positions], axis=0
            )
        
        # Extract gate coordinate frames
        gate_normals, gate_y_axes, gate_z_axes = GateFrameExtractor.extract_frames(gate_quats)
        directions = obs.get("gate_sequence_direction")
        if directions is not None:
            gate_normals = gate_normals * np.asarray(directions)[:, None]
        
        confirmed = obs.get("gate_sequence_observed")
        # Step 1: Generate initial waypoints
        waypoints = self.generate_waypoints(
            initial_pos,
            gate_positions,
            gate_normals
        )

        if (
            for_mpcc and confirmed is not None and len(confirmed) and confirmed[0]
            and self.config.num_intermediate_points == 3 and "vel" in obs
        ):
            # Give a late lateral correction more distance before the gate plane.
            normal = gate_normals[0]
            offset = initial_pos - gate_positions[0]
            axial_distance = -float(np.dot(offset, normal))
            axial_speed = float(np.dot(obs["vel"], normal))
            if 0.15 < axial_distance < 0.95 and axial_speed > 0.6:
                crossing = offset + (axial_distance / axial_speed) * obs["vel"]
                if np.linalg.norm(crossing) > 0.12:
                    entry_distance = min(
                        np.linalg.norm(waypoints[1] - gate_positions[0]), 0.34 * axial_distance
                    )
                    waypoints[1] = gate_positions[0] - entry_distance * normal
        
        # Step 2: Add detour waypoints for backtracking gates
        waypoints = self.add_detour_waypoints(
            waypoints,
            gate_positions,
            gate_normals,
            gate_y_axes,
            gate_z_axes,
            obstacle_positions=obstacle_positions,
            obstacle_safety_distances=obstacle_safety_distances,
            obstacle_3d_mask=obstacle_3d_mask,
            position_bounds=obs.get("path_position_bounds"),
        )
        
        # Step 3: Avoid obstacles
        if for_mpcc and confirmed is not None:
            eligible = np.asarray(confirmed, dtype=bool).copy()
            if len(eligible) and eligible[0] and "vel" in obs:
                # Keep the existing approach when a newly observed target gate
                # already requires a substantial lateral position correction.
                offset = initial_pos - gate_positions[0]
                velocity = obs["vel"]
                normal = gate_normals[0]
                normal_speed = float(np.dot(velocity, normal))
                if np.linalg.norm(offset) < 0.9 and np.linalg.norm(velocity) > 0.8:
                    if normal_speed > 0.2:
                        t_cross = max(0.0, float(-np.dot(offset, normal) / normal_speed))
                        crossing = offset + velocity * t_cross
                        lateral = crossing - np.dot(crossing, normal) * normal
                        eligible[0] = np.linalg.norm(lateral) <= 0.12
                    else:
                        eligible[0] = False
            waypoints = self._shape_gate_chain(
                waypoints, gate_positions, gate_normals, eligible, obstacle_positions,
                obstacle_safety_distances, obstacle_3d_mask, obs.get("path_position_bounds"),
                sector_time=sector_time, physical_obstacles=obs["obstacles_pos"],
            )
        if for_mpcc and confirmed is not None and "vel" in obs and len(waypoints) > 1:
            velocity = obs["vel"]
            speed = np.linalg.norm(velocity)
            first_leg = waypoints[1] - waypoints[0]
            first_length = np.linalg.norm(first_leg)
            if speed > 0.8 and first_length > 0.55:
                heading = velocity / speed
                if np.dot(heading, first_leg) > 0.85 * first_length:
                    lead = min(0.16 * speed, 0.34 * first_length)
                    point = initial_pos + lead * heading
                    # Retain a short portion of the current flight direction on replans.
                    waypoints = np.vstack((waypoints[0], point, waypoints[1:]))
        _, waypoints = self.avoid_obstacles(
            waypoints,
            obstacle_positions,
            trajectory_duration=trajectory_duration,
            sampling_freq=sampling_freq,
            obstacle_safety_distances=obstacle_safety_distances,
            obstacle_3d_mask=obstacle_3d_mask,
            protected_positions=gate_positions,
            position_bounds=obs.get("path_position_bounds"),
            retain_prefix=min(0.6, 0.24 * np.linalg.norm(obs.get("vel", np.zeros(3)))),
        )
        
        # Step 4: Create main trajectory spline
        spline = self.create_spline(trajectory_duration, waypoints)
        
        # Step 5: Prepare for MPCC if requested
        arc_spline = None
        gate_thetas = None
        total_length = trajectory_duration
        
        if for_mpcc:
            arc_spline = self.reparametrize_by_arclength(spline)
            total_length = float(arc_spline.x[-1])
            
            # Get gate parameters on arc-length trajectory
            gate_thetas, _ = self.get_gate_parameters(arc_spline, gate_positions)
            if mpcc_extension_length > 0:
                extension = mpcc_extension_length
                if obs.get("final_gate_observed", False) and len(gate_positions) <= 2:
                    # Leave room to brake after the finish when that space is clear.
                    longer = extension + self.config.finish_braking_extension
                    trial = self.extend_spline(arc_spline, longer)
                    points = trial(np.linspace(total_length, total_length + longer, 31))
                    bounds = obs.get("path_position_bounds")
                    within_bounds = bounds is None or np.all(
                        (points >= bounds[:, 0]) & (points <= bounds[:, 1])
                    )
                    delta = points[:, None, :] - obstacle_positions[None, :, :]
                    distances = np.linalg.norm(delta[:, :, :2], axis=-1)
                    if obstacle_3d_mask is not None:
                        distances[:, obstacle_3d_mask] = np.linalg.norm(
                            delta[:, obstacle_3d_mask], axis=-1
                        )
                    if within_bounds and np.all(distances >= obstacle_safety_distances):
                        extension = longer
                arc_spline = self.extend_spline(arc_spline, extension)
        
        return TrajectoryResult(
            spline=spline,
            arc_spline=arc_spline,
            waypoints=waypoints,
            total_length=total_length,
            gate_thetas=gate_thetas,
            gate_positions=gate_positions,
            gate_normals=gate_normals,
            obstacle_positions=obstacle_positions,
            trajectory_duration=trajectory_duration
        )
    
    def replan_trajectory(
        self,
        obs: dict[str, NDArray[np.floating]],
        current_position: NDArray[np.floating],
        **kwargs
    ) -> TrajectoryResult:
        """
        Replan trajectory from current position.
        
        Args:
            obs: Updated observation dictionary.
            current_position: Current drone position.
            **kwargs: Additional arguments for plan_trajectory.
            
        Returns:
            Updated TrajectoryResult.
        """
        # Update initial position to current position
        obs = obs.copy()
        obs['pos'] = current_position
        

        return self.plan_trajectory(obs, **kwargs)
