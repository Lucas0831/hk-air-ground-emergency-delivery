"""Static A* polyline extraction (5m grid, 3m building buffer) and Velocity Obstacle (VO) dynamic avoidance."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from skimage.graph import MCP_Geometric

from .data_loader import PROCESSED_DIR, ProblemInstance
from .model_core import Chromosome, EvaluationResult, evaluate_solution


@dataclass
class DynamicObstacle:
    obs_id: int
    x0: float  # EPSG:2326 meters
    y0: float
    vx: float  # m/s
    vy: float  # m/s
    radius_m: float  # 15..30 m
    bbox: Tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax)

    def pos_vel_at(self, t_s: float) -> Tuple[float, float, float, float]:
        """Linear motion with soft reflection inside study corridor bbox."""
        xmin, ymin, xmax, ymax = self.bbox
        wx = max(xmax - xmin, 100.0)
        wy = max(ymax - ymin, 100.0)

        def reflect_1d(p0: float, v: float, lo: float, span: float, t: float) -> Tuple[float, float]:
            raw = (p0 - lo) + v * t
            period = 2.0 * span
            m = raw % period
            if m <= span:
                return lo + m, abs(v) if v >= 0 else -abs(v)
            else:
                return lo + (period - m), -abs(v) if v >= 0 else abs(v)

        # Exact triangle-wave reflection
        rx = (self.x0 - xmin) + self.vx * t_s
        px_mod = rx % (2.0 * wx)
        if px_mod <= wx:
            x = xmin + px_mod
            vx = self.vx if (int(math.floor(rx / wx)) % 2 == 0) else -self.vx
        else:
            x = xmin + (2.0 * wx - px_mod)
            vx = -self.vx if (int(math.floor(rx / wx)) % 2 == 0) else self.vx

        ry = (self.y0 - ymin) + self.vy * t_s
        py_mod = ry % (2.0 * wy)
        if py_mod <= wy:
            y = ymin + py_mod
            vy = self.vy if (int(math.floor(ry / wy)) % 2 == 0) else -self.vy
        else:
            y = ymin + (2.0 * wy - py_mod)
            vy = -self.vy if (int(math.floor(ry / wy)) % 2 == 0) else self.vy

        return x, y, vx, vy


@dataclass
class LegSimResult:
    static_path_xy: np.ndarray  # shape (K, 2) in EPSG:2326 meters
    dynamic_path_xy: np.ndarray  # shape (M, 2) in EPSG:2326 meters
    static_dist_km: float
    dynamic_dist_km: float
    static_time_h: float
    dynamic_time_h: float
    vo_triggers: int
    trigger_events: List[Dict] = field(default_factory=list)


class StaticObstacleGrid:
    """Wrapper around study_obstacle_5m.tif for fast static A* traceback and collision checking."""

    def __init__(self, tif_path: Path = PROCESSED_DIR / "study_obstacle_5m.tif"):
        with rasterio.open(tif_path) as src:
            self.obs = src.read(1)
            self.tr = src.transform
            self.res_m = float(abs(src.transform.a))
            self.height, self.width = self.obs.shape
        self._costs = np.where(self.obs == 0, 1.0, np.inf).astype(np.float64)
        self._path_cache: Dict[Tuple[Tuple[int, int], Tuple[int, int]], np.ndarray] = {}

    def xy_to_rc(self, x: float, y: float) -> Tuple[int, int]:
        c, r = ~self.tr * (x, y)
        return int(np.clip(int(r), 0, self.height - 1)), int(np.clip(int(c), 0, self.width - 1))

    def rc_to_xy(self, r: int, c: int) -> Tuple[float, float]:
        x, y = self.tr * (c + 0.5, r + 0.5)
        return float(x), float(y)

    def is_blocked_xy(self, x: float, y: float) -> bool:
        c, r = ~self.tr * (x, y)
        ri, ci = int(r), int(c)
        if ri < 0 or ri >= self.height or ci < 0 or ci >= self.width:
            return True
        return bool(self.obs[ri, ci] != 0)

    def segment_clear(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        dist = math.hypot(x2 - x1, y2 - y1)
        steps = max(2, int(math.ceil(dist / (self.res_m * 0.6))))
        for s in range(1, steps + 1):
            t = s / steps
            if self.is_blocked_xy(x1 + t * (x2 - x1), y1 + t * (y2 - y1)):
                return False
        return True

    def get_static_path_xy(self, start_xy: Tuple[float, float], end_xy: Tuple[float, float]) -> np.ndarray:
        """Compute (and cache) exact 5m-grid static A* obstacle-avoidance path in EPSG:2326 meters."""
        rc_s = self.xy_to_rc(start_xy[0], start_xy[1])
        rc_e = self.xy_to_rc(end_xy[0], end_xy[1])
        key = (rc_s, rc_e)
        if key in self._path_cache:
            return self._path_cache[key]

        # Crop local bounding box with generous padding for super fast MCP_Geometric
        pad = 220  # 1100 m padding around bounding box
        rmin = max(0, min(rc_s[0], rc_e[0]) - pad)
        rmax = min(self.height, max(rc_s[0], rc_e[0]) + pad + 1)
        cmin = max(0, min(rc_s[1], rc_e[1]) - pad)
        cmax = min(self.width, max(rc_s[1], rc_e[1]) + pad + 1)

        sub_costs = self._costs[rmin:rmax, cmin:cmax]
        loc_s = (rc_s[0] - rmin, rc_s[1] - cmin)
        loc_e = (rc_e[0] - rmin, rc_e[1] - cmin)
        mcp = MCP_Geometric(sub_costs, sampling=(self.res_m, self.res_m))
        cum, _ = mcp.find_costs([loc_s], ends=[loc_e])

        if not np.isfinite(cum[loc_e]):
            # Fallback to full grid if cropped box was too tight
            mcp_full = MCP_Geometric(self._costs, sampling=(self.res_m, self.res_m))
            mcp_full.find_costs([rc_s], ends=[rc_e])
            tb = mcp_full.traceback(rc_e)
            xy = np.array([self.rc_to_xy(r, c) for (r, c) in tb], dtype=np.float64)
        else:
            tb = mcp.traceback(loc_e)
            xy = np.array([self.rc_to_xy(r + rmin, c + cmin) for (r, c) in tb], dtype=np.float64)

        self._path_cache[key] = xy
        return xy


def generate_dynamic_obstacles(
    inst: ProblemInstance,
    seed: int,
    n_obs: int = 5,
    sortie_waypoints: Optional[List[np.ndarray]] = None,
) -> List[DynamicObstacle]:
    """Generate 5 circular dynamic obstacles per Scheme 4A (r in [15,30]m, v in [1.5,2.5]m/s)."""
    rng = np.random.default_rng(seed + 77777)
    pts = inst.pad_coords_2326
    xmin, ymin = float(pts[:, 0].min()) - 400.0, float(pts[:, 1].min()) - 400.0
    xmax, ymax = float(pts[:, 0].max()) + 400.0, float(pts[:, 1].max()) + 400.0
    bbox = (xmin, ymin, xmax, ymax)

    # Center around high-urgency demand core (weighted centroid of active nodes)
    cx = float(np.mean(pts[1:, 0]))
    cy = float(np.mean(pts[1:, 1]))
    rx = max(1200.0, (xmax - xmin) * 0.35)
    ry = max(1200.0, (ymax - ymin) * 0.35)

    obstacles: List[DynamicObstacle] = []
    # Distinct directions evenly spread around 360 deg + jitter (each obstacle moves in a distinct heading)
    base_angles = np.linspace(0.0, 2.0 * math.pi, n_obs, endpoint=False)
    rng.shuffle(base_angles)

    for i in range(n_obs):
        radius = float(rng.uniform(15.0, 30.0))
        speed = float(rng.uniform(1.5, 2.5))
        angle = float(base_angles[i] + rng.uniform(-0.35, 0.35))
        vx = speed * math.cos(angle)
        vy = speed * math.sin(angle)

        # Place initial position around demand corridor center
        ang_pos = 2.0 * math.pi * i / n_obs + float(rng.uniform(-0.4, 0.4))
        rad_scale = float(rng.uniform(0.15, 0.75))
        x0 = float(np.clip(cx + rad_scale * rx * math.cos(ang_pos), xmin + 100.0, xmax - 100.0))
        y0 = float(np.clip(cy + rad_scale * ry * math.sin(ang_pos), ymin + 100.0, ymax - 100.0))
        obstacles.append(DynamicObstacle(i, x0, y0, vx, vy, radius, bbox))
    return obstacles


def _closest_approach_dist(
    px: float, py: float, vx: float, vy: float,
    ox: float, oy: float, ovx: float, ovy: float,
    horizon_s: float,
) -> float:
    """Minimum distance between two moving points over t in [0, horizon_s]."""
    rx = px - ox
    ry = py - oy
    rvx = vx - ovx
    rvy = vy - ovy
    rv2 = rvx * rvx + rvy * rvy
    if rv2 < 1e-12:
        return math.hypot(rx, ry)
    t_star = -(rx * rvx + ry * rvy) / rv2
    t_clamped = max(0.0, min(horizon_s, t_star))
    return math.hypot(rx + rvx * t_clamped, ry + rvy * t_clamped)


def simulate_drone_leg_vo(
    grid: StaticObstacleGrid,
    static_path_xy: np.ndarray,
    t_start_h: float,
    obstacles: List[DynamicObstacle],
    v_nom_kmh: float = 45.0,
    dt_s: float = 0.5,
    lookahead_s: float = 16.0,
    safety_margin_m: float = 12.0,
) -> LegSimResult:
    """Simulate a single drone flight leg along static A* path with Velocity Obstacle (VO) replanning.

    When a dynamic obstacle's predicted trajectory breaches (radius + safety_margin_m) within
    lookahead_s, samples speed ratios in [0.3, 1.0] and heading offsets, picking the safest
    velocity optimizing (1) approaching lookahead target, (2) minimal heading change, (3) high speed.
    """
    v_nom = v_nom_kmh / 3.6  # 12.5 m/s
    diffs = np.diff(static_path_xy, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    static_dist_m = float(np.sum(seg_lens))
    static_dist_km = static_dist_m / 1000.0
    static_time_h = static_dist_km / v_nom_kmh

    if len(static_path_xy) <= 1 or static_dist_m < 1e-3:
        return LegSimResult(
            static_path_xy=static_path_xy,
            dynamic_path_xy=static_path_xy.copy(),
            static_dist_km=static_dist_km,
            dynamic_dist_km=static_dist_km,
            static_time_h=static_time_h,
            dynamic_time_h=static_time_h,
            vo_triggers=0,
        )

    # Fast pre-check: test if any obstacle ever gets within 250 m of static trajectory
    t0_s = t_start_h * 3600.0
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    sample_idx = np.linspace(0, len(static_path_xy) - 1, min(len(static_path_xy), 120)).astype(int)
    near_any = False
    for idx in sample_idx:
        ts = t0_s + float(cum_len[idx]) / v_nom
        px, py = float(static_path_xy[idx, 0]), float(static_path_xy[idx, 1])
        for ob in obstacles:
            ox, oy, _, _ = ob.pos_vel_at(ts)
            if math.hypot(px - ox, py - oy) < ob.radius_m + safety_margin_m + 180.0:
                near_any = True
                break
        if near_any:
            break

    if not near_any:
        return LegSimResult(
            static_path_xy=static_path_xy,
            dynamic_path_xy=static_path_xy.copy(),
            static_dist_km=static_dist_km,
            dynamic_dist_km=static_dist_km,
            static_time_h=static_time_h,
            dynamic_time_h=static_time_h,
            vo_triggers=0,
        )

    # Full continuous-space VO simulation along static A* guide waypoints
    pos_x, pos_y = float(static_path_xy[0, 0]), float(static_path_xy[0, 1])
    goal_x, goal_y = float(static_path_xy[-1, 0]), float(static_path_xy[-1, 1])
    t_s = t0_s
    wp_idx = 1
    prev_heading = math.atan2(static_path_xy[min(5, len(static_path_xy) - 1), 1] - pos_y,
                              static_path_xy[min(5, len(static_path_xy) - 1), 0] - pos_x)

    traj = [(pos_x, pos_y)]
    dyn_dist_m = 0.0
    vo_triggers = 0
    in_vo_event = False
    vo_cooldown = 0
    trigger_events: List[Dict] = []

    speed_ratios = (1.0, 0.85, 0.70, 0.55, 0.40, 0.30)
    angle_offsets_rad = [math.radians(a) for a in (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90, -90)]

    max_steps = int(max(400, (static_dist_m / (0.25 * v_nom * dt_s)) + 200))
    for _step in range(max_steps):
        d_goal = math.hypot(goal_x - pos_x, goal_y - pos_y)
        if d_goal <= v_nom * dt_s * 1.1:
            dyn_dist_m += d_goal
            t_s += d_goal / v_nom
            traj.append((goal_x, goal_y))
            break

        # Advance guide waypoint; when VO recently triggered, look further ahead for smooth continuous reconnection
        look_ahead_m = 35.0 if vo_cooldown > 0 else 15.0
        while wp_idx < len(static_path_xy) - 1:
            wx, wy = float(static_path_xy[wp_idx, 0]), float(static_path_xy[wp_idx, 1])
            if math.hypot(wx - pos_x, wy - pos_y) < look_ahead_m:
                wp_idx += 1
            else:
                break

        # Also allow smooth continuous-space shortcut to a further visible waypoint when replanning
        target_idx = wp_idx
        if vo_cooldown > 0:
            for probe in range(min(len(static_path_xy) - 1, wp_idx + 20), wp_idx, -4):
                px_p, py_p = float(static_path_xy[probe, 0]), float(static_path_xy[probe, 1])
                if grid.segment_clear(pos_x, pos_y, px_p, py_p):
                    target_idx = probe
                    break

        tx, ty = float(static_path_xy[target_idx, 0]), float(static_path_xy[target_idx, 1])
        des_heading = math.atan2(ty - pos_y, tx - pos_x)
        vx_des = v_nom * math.cos(des_heading)
        vy_des = v_nom * math.sin(des_heading)

        # Check VO collision with all 5 dynamic obstacles
        obs_states = [ob.pos_vel_at(t_s) for ob in obstacles]
        conflict = False
        for ob, (ox, oy, ovx, ovy) in zip(obstacles, obs_states):
            cpa = _closest_approach_dist(pos_x, pos_y, vx_des, vy_des, ox, oy, ovx, ovy, lookahead_s)
            if cpa < ob.radius_m + safety_margin_m:
                conflict = True
                break

        if not conflict and not grid.is_blocked_xy(pos_x + vx_des * dt_s, pos_y + vy_des * dt_s):
            vx_sel, vy_sel = vx_des, vy_des
            sel_heading = des_heading
            in_vo_event = False
            if vo_cooldown > 0:
                vo_cooldown -= 1
        else:
            if conflict and not in_vo_event:
                vo_triggers += 1
                in_vo_event = True
                trigger_events.append({
                    "t_s": round(t_s, 1),
                    "drone_xy": [round(pos_x, 1), round(pos_y, 1)],
                    "obstacles": [
                        {"id": ob.obs_id, "xy": [round(st[0], 1), round(st[1], 1)], "r": round(ob.radius_m, 1)}
                        for ob, st in zip(obstacles, obs_states)
                    ],
                })
            vo_cooldown = 18  # allow continuous smoothing after VO maneuver

            # Sample velocity space: speed ratios [0.3..1.0] x heading offsets
            best_score = -1e18
            best_v = (0.3 * vx_des, 0.3 * vy_des, des_heading)
            found_safe = False

            for sr in speed_ratios:
                spd = v_nom * sr
                for da in angle_offsets_rad:
                    hdg = des_heading + da
                    cvx = spd * math.cos(hdg)
                    cvy = spd * math.sin(hdg)
                    nx = pos_x + cvx * dt_s
                    ny = pos_y + cvy * dt_s
                    if grid.is_blocked_xy(nx, ny):
                        continue

                    min_clearance = 1e9
                    safe_dyn = True
                    for ob, (ox, oy, ovx, ovy) in zip(obstacles, obs_states):
                        cpa = _closest_approach_dist(pos_x, pos_y, cvx, cvy, ox, oy, ovx, ovy, lookahead_s)
                        clr = cpa - (ob.radius_m + safety_margin_m)
                        if clr < 0.0:
                            safe_dyn = False
                        if clr < min_clearance:
                            min_clearance = clr

                    # VO preference criteria: approach target + minimize heading change + maintain speed
                    prog = (math.hypot(tx - pos_x, ty - pos_y) - math.hypot(tx - nx, ty - ny)) / (v_nom * dt_s)
                    hdg_diff = abs(math.atan2(math.sin(hdg - prev_heading), math.cos(hdg - prev_heading))) / math.pi
                    score = 1.6 * prog - 0.8 * hdg_diff + 0.7 * sr

                    if safe_dyn:
                        if not found_safe or score > best_score:
                            found_safe = True
                            best_score = score
                            best_v = (cvx, cvy, hdg)
                    elif not found_safe:
                        pen_score = min_clearance * 10.0 + score
                        if pen_score > best_score:
                            best_score = pen_score
                            best_v = (cvx, cvy, hdg)

            vx_sel, vy_sel, sel_heading = best_v

        step_dx = vx_sel * dt_s
        step_dy = vy_sel * dt_s
        pos_x += step_dx
        pos_y += step_dy
        dyn_dist_m += math.hypot(step_dx, step_dy)
        t_s += dt_s
        prev_heading = sel_heading
        traj.append((pos_x, pos_y))

    dyn_dist_km = dyn_dist_m / 1000.0
    dyn_time_h = (t_s - t0_s) / 3600.0

    # If no VO ever triggered during simulation, preserve exact static values (avoid discretization jitter)
    if vo_triggers == 0:
        return LegSimResult(
            static_path_xy=static_path_xy,
            dynamic_path_xy=static_path_xy.copy(),
            static_dist_km=static_dist_km,
            dynamic_dist_km=static_dist_km,
            static_time_h=static_time_h,
            dynamic_time_h=static_time_h,
            vo_triggers=0,
        )

    return LegSimResult(
        static_path_xy=static_path_xy,
        dynamic_path_xy=np.array(traj, dtype=np.float64),
        static_dist_km=static_dist_km,
        dynamic_dist_km=dyn_dist_km,
        static_time_h=static_time_h,
        dynamic_time_h=dyn_time_h,
        vo_triggers=vo_triggers,
        trigger_events=trigger_events,
    )


def evaluate_with_vo_dynamic_avoidance(
    chrom: Chromosome,
    inst: ProblemInstance,
    grid: StaticObstacleGrid,
    seed: int,
    n_obs: int = 5,
) -> Tuple[EvaluationResult, EvaluationResult, int, List[Dict]]:
    """Simulate a collaborative solution under Static A* and Composite (A* + VO) avoidance.

    Returns:
        (static_eval, composite_eval, total_vo_triggers, sortie_sim_details)
    """
    static_eval = evaluate_solution(chrom, inst, allow_drone=True)
    if not static_eval.feasible or not static_eval.drone_sorties:
        return static_eval, static_eval, 0, []

    obstacles = generate_dynamic_obstacles(inst, seed=seed, n_obs=n_obs)

    # Re-walk segments to get exact launch times for each sortie
    route = chrom.route
    boundaries = chrom.boundaries
    drone_flags = chrom.drone_flags
    b_pos = [p for p, b in enumerate(boundaries) if b == 1]

    curr_time = 0.0
    dynamic_override: Dict[Tuple[int, int, int], Tuple[float, float, float, float]] = {}
    total_triggers = 0
    sortie_details: List[Dict] = []

    for s_idx in range(len(b_pos) - 1):
        pa, pb = b_pos[s_idx], b_pos[s_idx + 1]
        u, v = route[pa], route[pb]
        drone_nodes = [route[p] for p in range(pa + 1, pb) if drone_flags[p] == 1]
        truck_mids = [route[p] for p in range(pa + 1, pb) if drone_flags[p] == 0]

        # Truck segment duration
        truck_seq = [u] + truck_mids + [v]
        t_truck_seg = sum(
            float(inst.truck_time_h[truck_seq[i], truck_seq[i + 1]])
            for i in range(len(truck_seq) - 1)
            if truck_seq[i] != truck_seq[i + 1]
        )

        if len(drone_nodes) == 1:
            k = drone_nodes[0]
            xy_u = (float(inst.pad_coords_2326[u, 0]), float(inst.pad_coords_2326[u, 1]))
            xy_k = (float(inst.pad_coords_2326[k, 0]), float(inst.pad_coords_2326[k, 1]))
            xy_v = (float(inst.pad_coords_2326[v, 0]), float(inst.pad_coords_2326[v, 1]))

            path_go = grid.get_static_path_xy(xy_u, xy_k)
            sim_go = simulate_drone_leg_vo(grid, path_go, curr_time, obstacles, v_nom_kmh=inst.v_d_kmh)

            path_bk = grid.get_static_path_xy(xy_k, xy_v)
            sim_bk = simulate_drone_leg_vo(grid, path_bk, curr_time + sim_go.dynamic_time_h, obstacles, v_nom_kmh=inst.v_d_kmh)

            # Use exact precomputed OD distance if no VO triggered on that leg, else scale by simulated ratio
            od_go = float(inst.drone_dist_km[u, k])
            od_bk = float(inst.drone_dist_km[k, v])
            if sim_go.vo_triggers > 0:
                d_go_dyn = sim_go.dynamic_dist_km
                t_go_dyn = sim_go.dynamic_time_h
            else:
                d_go_dyn = od_go
                t_go_dyn = od_go / inst.v_d_kmh

            if sim_bk.vo_triggers > 0:
                d_bk_dyn = sim_bk.dynamic_dist_km
                t_bk_dyn = sim_bk.dynamic_time_h
            else:
                d_bk_dyn = od_bk
                t_bk_dyn = od_bk / inst.v_d_kmh

            dynamic_override[(u, k, v)] = (d_go_dyn, d_bk_dyn, t_go_dyn, t_bk_dyn)
            leg_trig = sim_go.vo_triggers + sim_bk.vo_triggers
            total_triggers += leg_trig
            sortie_details.append({
                "sortie": (u, k, v),
                "go_triggers": sim_go.vo_triggers,
                "back_triggers": sim_bk.vo_triggers,
                "go_static_xy": sim_go.static_path_xy,
                "go_dynamic_xy": sim_go.dynamic_path_xy,
                "back_static_xy": sim_bk.static_path_xy,
                "back_dynamic_xy": sim_bk.dynamic_path_xy,
                "go_events": sim_go.trigger_events,
                "back_events": sim_bk.trigger_events,
            })
            curr_time += max(t_truck_seg, t_go_dyn + t_bk_dyn)
        else:
            curr_time += t_truck_seg

    comp_eval = evaluate_solution(chrom, inst, allow_drone=True, dynamic_override=dynamic_override)
    return static_eval, comp_eval, total_triggers, sortie_details
