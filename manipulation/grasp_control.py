"""State-machine controller for SO-101 grasp calibration (`manipulation_calibration/grasp_calibration.py`)."""
import math
import random
import threading
import time
from typing import Callable

import cv2
import numpy as np

from common import bus
from manipulation.ik import DEFAULT_JOINT_BOUNDS_DEGREES, solve_ik
from manipulation.kinematics import ARM_JOINTS, forward_kinematics
from manipulation.manipulation_node import get_wrist_snapshot, segment_frame, send_arm_goal

SHOULDER_PAN_X_M = 0.0388   # shoulder_pan axis in the arm base frame (URDF)
GRIPPER_OPEN = 85.0
GRIPPER_CLOSED = 0.0
ALL_JOINTS = (*ARM_JOINTS, "gripper")


def _approach_vector(tx: float, ty: float, tilt_deg: float) -> tuple[float, float, float]:
    """Return unit approach vector tilted radially by `tilt_deg` from straight down."""
    if abs(tilt_deg) < 1e-3 or math.hypot(tx, ty) < 1e-4:
        return (0.0, 0.0, -1.0)
    pan = math.atan2(ty, tx)
    t = math.radians(tilt_deg)
    return (math.sin(t) * math.cos(pan), math.sin(t) * math.sin(pan), -math.cos(t))


class NoTargetsError(RuntimeError):
    """Raised when segmentation finds no valid elongated target."""

    def __init__(self, stage: str, message: str, bolt_xy: tuple[float, float] | None = None) -> None:
        super().__init__(message)
        self.stage = stage
        self.bolt_xy = bolt_xy
INSTANCE_PALETTE = (
    (0, 220, 0),
    (255, 160, 0),
    (0, 140, 255),
    (220, 0, 220),
    (0, 255, 255),
    (255, 80, 80),
    (180, 255, 80),
    (160, 120, 255),
)


def _wrap_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


def _pixel_to_plane(
    u: float,
    v: float,
    z_plane_m: float,
    t_bc: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> np.ndarray:
    """Intersect an image pixel ray with horizontal plane `Z_base = z_plane_m`."""
    pts = np.array([[[u, v]]], dtype=np.float64)
    norm_xy = cv2.undistortPoints(pts, camera_matrix, dist_coeffs).reshape(2)
    ray_cam = np.array([norm_xy[0], norm_xy[1], 1.0], dtype=np.float64)
    ray_base = t_bc[:3, :3] @ ray_cam
    origin_base = t_bc[:3, 3]
    if abs(ray_base[2]) < 1e-4:
        raise RuntimeError("Camera ray is nearly parallel to the table plane.")
    s = (z_plane_m - origin_base[2]) / ray_base[2]
    if s <= 0.0:
        raise RuntimeError(f"Target plane z={z_plane_m:.3f} m lies behind the camera.")
    return origin_base + s * ray_base


def _projected_aspect(
    det: dict,
    z_plane_m: float,
    t_bc: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> float:
    """Project major and minor axes onto `z_plane_m` and return true physical length/width ratio."""
    cx, cy = float(det["centroid"][0]), float(det["centroid"][1])
    mx, my = float(det["major_axis"][0]), float(det["major_axis"][1])
    nx, ny = float(det["minor_axis"][0]), float(det["minor_axis"][1])
    half_len = 0.5 * float(det.get("length_px", 0.0))
    half_wid = 0.5 * float(det.get("width_px", 0.0))
    if half_len <= 0.0 or half_wid <= 0.0:
        return float(det.get("aspect_ratio", 1.0))

    p_maj0 = _pixel_to_plane(cx - half_len * mx, cy - half_len * my, z_plane_m, t_bc, camera_matrix, dist_coeffs)
    p_maj1 = _pixel_to_plane(cx + half_len * mx, cy + half_len * my, z_plane_m, t_bc, camera_matrix, dist_coeffs)
    p_min0 = _pixel_to_plane(cx - half_wid * nx, cy - half_wid * ny, z_plane_m, t_bc, camera_matrix, dist_coeffs)
    p_min1 = _pixel_to_plane(cx + half_wid * nx, cy + half_wid * ny, z_plane_m, t_bc, camera_matrix, dist_coeffs)

    len_m = float(np.linalg.norm(p_maj1[:2] - p_maj0[:2]))
    wid_m = float(np.linalg.norm(p_min1[:2] - p_min0[:2]))
    if min(len_m, wid_m) <= 1e-6:
        return float(det.get("aspect_ratio", 1.0))
    return max(len_m, wid_m) / min(len_m, wid_m)


def _annotate_segmentation(
    frame_bgr: np.ndarray,
    detections: list[dict],
    chosen: dict,
    grasp_xyz: tuple[float, float, float],
    bolt_yaw_deg: float,
    grasp_yaw_deg: float,
    stage: str = "",
) -> np.ndarray:
    """Draw mask overlays, detections, PCA bolt long axis, and perpendicular gripper jaw axis."""
    vis = frame_bgr.copy()
    overlay = frame_bgr.copy()
    for d in detections:
        is_chosen = d is chosen
        col = (0, 220, 0) if is_chosen else (0, 140, 220)
        polys = [np.array(p, dtype=np.int32) for p in d.get("contours", []) if len(p) >= 3]
        if polys:
            cv2.fillPoly(overlay, polys, col)
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

    for d in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in d["box"])
        is_chosen = d is chosen
        col = (0, 220, 0) if is_chosen else (120, 120, 120)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2 if is_chosen else 1)
        cv2.putText(
            vis,
            f"{d['label']} {d['score']:.2f}",
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            col,
            1,
            cv2.LINE_AA,
        )

    cx, cy = float(chosen["centroid"][0]), float(chosen["centroid"][1])
    mx, my = float(chosen["major_axis"][0]), float(chosen["major_axis"][1])
    nx, ny = float(chosen["minor_axis"][0]), float(chosen["minor_axis"][1])
    c_pt = (int(round(cx)), int(round(cy)))
    cv2.circle(vis, c_pt, 5, (0, 255, 255), -1)

    # Bolt long axis (cyan)
    L = 55.0
    cv2.line(
        vis,
        (int(round(cx - L * mx)), int(round(cy - L * my))),
        (int(round(cx + L * mx)), int(round(cy + L * my))),
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )
    # Perpendicular jaw-opening axis (green)
    J = 35.0
    cv2.line(
        vis,
        (int(round(cx - J * nx)), int(round(cy - J * ny))),
        (int(round(cx + J * nx)), int(round(cy + J * ny))),
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    hdr = (
        f"[{stage}] ({grasp_xyz[0]*100:.1f},{grasp_xyz[1]*100:.1f},{grasp_xyz[2]*100:.1f})cm "
        f"bolt={bolt_yaw_deg:.0f}d jaw={grasp_yaw_deg:.0f}d"
    )
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(vis, hdr, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def _annotate_all_detections(frame_bgr: np.ndarray, detections: list[dict], alpha: float = 0.5) -> np.ndarray:
    """Overlay each segmented detection in a distinct color, matching segmenter style."""
    overlay = frame_bgr.copy()
    for idx, d in enumerate(detections):
        col = INSTANCE_PALETTE[idx % len(INSTANCE_PALETTE)]
        polys = [np.array(p, dtype=np.int32) for p in d.get("contours", []) if len(p) >= 3]
        if polys:
            cv2.fillPoly(overlay, polys, col)
    out = cv2.addWeighted(overlay, alpha, frame_bgr, 1.0 - alpha, 0)
    for idx, d in enumerate(detections):
        col = INSTANCE_PALETTE[idx % len(INSTANCE_PALETTE)]
        x1, y1 = int(round(d["box"][0])), int(round(d["box"][1]))
        cx, cy = int(round(d["centroid"][0])), int(round(d["centroid"][1]))
        cv2.circle(out, (cx, cy), 4, (255, 255, 255), -1)
        cv2.putText(
            out,
            f"#{idx + 1} {d['label']} {d['score']:.2f}",
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            col,
            2,
            cv2.LINE_AA,
        )
    return out


class GraspControl:
    """Executes Home -> View -> Segment/PCA -> Hover -> Drop -> Grasp -> Lift -> Home."""

    def __init__(
        self,
        session,
        calib: dict,
        emit: Callable[[str], None] = print,
        on_vis: Callable[[np.ndarray], None] | None = None,
        on_all_vis: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.session = session
        self.calib = calib
        self.emit = emit
        self.on_vis = on_vis
        self.on_all_vis = on_all_vis
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._step_event = threading.Event()
        self._step_mode = False
        self._speed_deg_s = 15.0
        self._deprioritized_xy: list[tuple[float, float]] = []
        self._arm_state: dict[str, float] | None = None
        self._state_event = threading.Event()
        self.on_result: Callable[[dict], None] | None = None     # called once per grasp attempt

        self._pub_arm = session.declare_publisher(bus.key("cmd/arm"))
        self._sub_arm = session.declare_subscriber(bus.key("robot/arm/state"), self._on_arm_state)

        intr = calib["wrist_camera_intrinsics"]
        self._camera_matrix = np.array(intr["camera_matrix"], dtype=np.float64)
        self._dist_coeffs = np.array(intr["dist_coeffs"], dtype=np.float64)

    def _on_arm_state(self, sample) -> None:
        msg = bus.loads(sample.payload)
        joints = msg.get("joints")
        if joints:
            with self._lock:
                self._arm_state = {k: float(v) for k, v in joints.items()}
            self._state_event.set()

    def set_speed(self, deg_s: float) -> None:
        with self._lock:
            self._speed_deg_s = max(1.0, float(deg_s))

    def set_step_mode(self, enabled: bool) -> None:
        with self._lock:
            self._step_mode = bool(enabled)
        if not enabled:
            self._step_event.set()

    def next_step(self) -> None:
        self._step_event.set()

    def reset(self) -> None:
        self._stop_event.clear()
        self._step_event.clear()
        self._deprioritized_xy.clear()

    def stop(self) -> None:
        self._stop_event.set()
        self._step_event.set()
        self._deprioritized_xy.clear()
        with self._lock:
            current = dict(self._arm_state) if self._arm_state else None
        if current:
            send_arm_goal(self._pub_arm, current)

    def close(self) -> None:
        self.stop()
        self._sub_arm.undeclare()
        self._pub_arm.undeclare()

    def release_gripper(self, open_pos: float = GRIPPER_OPEN) -> None:
        send_arm_goal(self._pub_arm, {"gripper": float(open_pos)})
        self.emit(f"Gripper opened ({float(open_pos):g})")

    def go_home(self, open_pos: float = GRIPPER_OPEN) -> None:
        home_open = {**{k: float(self.calib["home_joints"][k]) for k in ARM_JOINTS}, "gripper": float(open_pos)}
        self._move_to(home_open, "Home pose (gripper open)")

    def _check_stop(self) -> None:
        if self._stop_event.is_set():
            raise RuntimeError("Stopped by user")

    def _wait_step(self, next_label: str) -> None:
        with self._lock:
            stepping = self._step_mode
        if not stepping:
            return
        self._step_event.clear()
        self.emit(f"[STEP] Ready for: {next_label} (click Next step / Space)")
        while not self._step_event.wait(0.05):
            self._check_stop()
        self._check_stop()

    def _sleep(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self._check_stop()
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    def _get_joints(self, timeout: float = 3.0) -> dict[str, float]:
        if not self._state_event.wait(timeout):
            raise TimeoutError("No appas/robot/arm/state received from robot_node")
        with self._lock:
            return dict(self._arm_state or {})

    def _move_to(self, target: dict[str, float], label: str, max_speed: float | None = None,
                 precise: bool = False) -> None:
        """Smooth (cosine ease-in/out) joint move whose peak speed is the set speed; `precise` moves
        (hover, refine, drop) also get the steady-state correction afterwards."""
        self._check_stop()
        start = self._get_joints()
        goal = {k: float(target[k]) for k in ALL_JOINTS if k in target}
        deltas = {k: goal[k] - start.get(k, goal[k]) for k in goal}
        max_arm_delta = max((abs(deltas[k]) for k in ARM_JOINTS if k in deltas), default=0.0)
        max_grip_delta = abs(deltas.get("gripper", 0.0))

        with self._lock:
            speed = self._speed_deg_s
        if max_speed is not None:
            speed = min(speed, max_speed)
        # cosine profile: peak speed is pi/2 x the average, so stretch the duration to keep the peak at `speed`
        arm_dur = math.pi / 2 * max_arm_delta / speed if max_arm_delta > 0.0 else 0.0
        grip_dur = max_grip_delta / (speed if max_speed is not None else max(speed, 45.0)) if max_grip_delta > 0.0 else 0.0
        duration = max(arm_dur, grip_dur, 0.0)

        self.emit(f"-> {label} ({max_arm_delta:.1f} deg @ {speed:g} deg/s)")
        dt = 0.04
        if duration > dt:
            t0 = time.monotonic()
            while True:
                self._check_stop()
                elapsed = time.monotonic() - t0
                if elapsed >= duration:
                    break
                frac = 0.5 * (1.0 - math.cos(math.pi * elapsed / duration))     # 0 -> 1, zero speed at both ends
                cmd = {k: round(start.get(k, goal[k]) + frac * deltas[k], 2) for k in goal}
                send_arm_goal(self._pub_arm, cmd)
                time.sleep(dt)

        self._check_stop()
        send_arm_goal(self._pub_arm, goal)

        # Wait for physical settling
        settle_deadline = time.monotonic() + 1.5
        while time.monotonic() < settle_deadline:
            self._check_stop()
            cur = self._get_joints()
            if max(abs(cur.get(k, goal[k]) - goal[k]) for k in goal) <= 2.5:
                break
            time.sleep(0.05)
        if precise:
            self._correct_steady_state(goal)

    def _correct_steady_state(self, goal: dict[str, float]) -> None:
        """Under load the arm joints settle 1-3 deg short of their goals (about 1 cm at the fingertips).
        Nudge each arm joint's command by its remaining error, capped at `arm_settle_correction_deg`."""
        cap = self.calib.get("arm_settle_correction_deg")
        if not cap:
            return
        cap = float(cap)
        arm_goal = {k: goal[k] for k in ARM_JOINTS if k in goal}
        offset = {k: 0.0 for k in arm_goal}
        for _ in range(3):
            self._check_stop()
            cur = self._get_joints()
            err = {k: arm_goal[k] - cur.get(k, arm_goal[k]) for k in arm_goal}
            if max((abs(e) for e in err.values()), default=0.0) <= 0.3:
                return
            offset = {k: max(-cap, min(cap, offset[k] + err[k])) for k in arm_goal}
            send_arm_goal(self._pub_arm, {k: round(arm_goal[k] + offset[k], 2) for k in arm_goal})
            self._sleep(0.5)

    def _plan_from_snapshot(
        self,
        z_plane: float,
        hover_above_grasp_m: float,
        left_bias_m: float,
        stage: str,
        min_aspect: float = 1.3,
        anchor_xy: tuple[float, float] | None = None,
        max_anchor_dist_m: float = 0.045,
        deprioritized_xy: list[tuple[float, float]] | None = None,
        deprioritize_radius_m: float = 0.045,
        tilt_deg: float = 10.0,
        target_mode: str = "bolts",
        nut_params: dict | None = None,
    ):
        prompts = (
            ("hex nut",)
            if target_mode == "nuts"
            else (("screw", "bolt", "hex nut") if target_mode == "both" else ("screw", "bolt"))
        )
        self.emit(f"[{stage}] Capturing wrist snapshot & segmenting ({', '.join(prompts)})...")
        frame, snap_meta = get_wrist_snapshot(self.session)
        self._check_stop()
        seg = segment_frame(self.session, frame, prompts=prompts, confidence=0.35)
        self._check_stop()

        raw_detections = seg.get("detections", [])
        snap_joints = snap_meta.get("joints") or self._get_joints()
        fk = forward_kinematics(snap_joints)
        t_bc = fk["wrist_camera"]

        detections = []
        skipped = []
        w, h = frame.shape[1], frame.shape[0]
        margin = 6.0
        # On the LeKiwi the view pose also sees the robot's own body (bolts, wheels, cables) near the arm base,
        # and floor beyond the arm's reach (radius from the shoulder_pan axis)
        min_x = self.calib.get("grasp_min_x_m")
        max_reach = self.calib.get("grasp_max_reach_m")
        for d in raw_detections:
            x1, y1, x2, y2 = (float(v) for v in d["box"])
            if x1 < margin or y1 < margin or x2 > w - margin or y2 > h - margin:
                skipped.append("edge")
                continue
            if min_x is not None or max_reach is not None:
                fx, fy = _pixel_to_plane(float(d["centroid"][0]), float(d["centroid"][1]), z_plane, t_bc, self._camera_matrix, self._dist_coeffs)[:2]
                if min_x is not None and fx < float(min_x):
                    skipped.append(f"robot body (x={fx * 100:.0f}cm)")
                    continue
                reach = math.hypot(fx - SHOULDER_PAN_X_M, fy)
                if max_reach is not None and reach > float(max_reach):
                    skipped.append(f"out of reach ({reach * 100:.0f}cm)")
                    continue
            is_nut = "nut" in str(d.get("label", "")).lower()
            if is_nut:
                detections.append(d)
                continue
            proj_aspect = _projected_aspect(d, z_plane, t_bc, self._camera_matrix, self._dist_coeffs)
            if proj_aspect >= min_aspect:
                detections.append(d)
            else:
                skipped.append(f"proj_aspect={proj_aspect:.2f}")

        if skipped:
            self.emit(f"[{stage}] Filtered {len(skipped)} detection(s): {'; '.join(skipped)}")
        if not detections:
            if self.on_all_vis is not None:
                self.on_all_vis(_annotate_all_detections(frame, raw_detections))
            if self.on_vis is not None:
                vis = _annotate_all_detections(frame, raw_detections) if raw_detections else frame.copy()
                msg = f"[{stage}] All {len(raw_detections)} filtered (proj_aspect < {min_aspect})" if raw_detections else f"[{stage}] 0 detections"
                cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (0, 0, 0), -1)
                cv2.putText(vis, msg, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1, cv2.LINE_AA)
                self.on_vis(vis)
            raise NoTargetsError(stage, f"[{stage}] No elongated bolt/screw detected", bolt_xy=anchor_xy)

        if anchor_xy is not None:
            near = []
            for d in detections:
                px = _pixel_to_plane(float(d["centroid"][0]), float(d["centroid"][1]), z_plane, t_bc, self._camera_matrix, self._dist_coeffs)
                dist_m = math.hypot(float(px[0]) - anchor_xy[0], float(px[1]) - anchor_xy[1])
                if dist_m <= max_anchor_dist_m:
                    near.append((dist_m, d))
            if not near:
                if self.on_all_vis is not None:
                    self.on_all_vis(_annotate_all_detections(frame, raw_detections))
                if self.on_vis is not None:
                    vis = _annotate_all_detections(frame, raw_detections)
                    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (0, 0, 0), -1)
                    cv2.putText(vis, f"[{stage}] Target lost (>{max_anchor_dist_m*100:.1f}cm)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 140, 255), 1, cv2.LINE_AA)
                    self.on_vis(vis)
                raise NoTargetsError(stage, f"[{stage}] Target bolt lost (none within {max_anchor_dist_m*100:.1f}cm)", bolt_xy=anchor_xy)
            _, det = min(near, key=lambda item: item[0])
        else:
            if deprioritized_xy:
                fresh = []
                for d in detections:
                    px = _pixel_to_plane(float(d["centroid"][0]), float(d["centroid"][1]), z_plane, t_bc, self._camera_matrix, self._dist_coeffs)
                    if all(math.hypot(float(px[0]) - dx, float(px[1]) - dy) > deprioritize_radius_m for dx, dy in deprioritized_xy):
                        fresh.append(d)
                if fresh:
                    detections = fresh
                else:
                    self.emit(f"[{stage}] Only deprioritized area(s) remain; resetting deprioritized list and continuing.")
                    deprioritized_xy.clear()

            weights = [max(float(d.get("score", 0.1)), 0.05) for d in detections]
            det = random.choices(detections, weights=weights, k=1)[0]
        cx, cy = float(det["centroid"][0]), float(det["centroid"][1])
        mx, my = float(det["major_axis"][0]), float(det["major_axis"][1])
        self.emit(
            f"[{stage}] {det['label']} (score={det['score']:.2f}, aspect={det.get('aspect_ratio', 0):.2f}, "
            f"centroid=({cx:.1f}, {cy:.1f}), angle={det['angle_deg']:.1f} deg)"
        )

        target_label = str(det.get("label", "screw"))
        if "nut" in target_label.lower() and nut_params:
            z_plane = float(nut_params["grasp_z_m"])
            hover_above_grasp_m = float(nut_params["hover_above_grasp_m"])
            left_bias_m = float(nut_params["left_bias_m"])
            tilt_deg = float(nut_params["tilt_deg"])

        p0 = _pixel_to_plane(cx, cy, z_plane, t_bc, self._camera_matrix, self._dist_coeffs)
        p1 = _pixel_to_plane(cx + 20.0 * mx, cy + 20.0 * my, z_plane, t_bc, self._camera_matrix, self._dist_coeffs)
        axis_xy = p1[:2] - p0[:2]
        bolt_yaw_deg = math.degrees(math.atan2(axis_xy[1], axis_xy[0]))

        approach_dir = _approach_vector(float(p0[0]), float(p0[1]), tilt_deg)
        ik_hover = ik_grasp = None
        tx = ty = 0.0
        if "nut" in target_label.lower():
            w_home = float(self.calib["home_joints"]["wrist_roll"])
            nut_seed = {**snap_joints, "wrist_roll": w_home}
            nut_bounds = {**DEFAULT_JOINT_BOUNDS_DEGREES, "wrist_roll": (w_home - 0.5, w_home + 0.5)}
            pan_deg = math.degrees(math.atan2(float(p0[1]), float(p0[0]))) if math.hypot(float(p0[0]), float(p0[1])) > 1e-4 else 0.0
            grasp_yaw_deg = _wrap_deg(pan_deg - 90.0)
            yaw_rad = math.radians(grasp_yaw_deg)
            tx = float(p0[0]) - left_bias_m * math.cos(yaw_rad)
            ty = float(p0[1]) - left_bias_m * math.sin(yaw_rad)
            h_try = solve_ik(
                (tx, ty, z_plane + hover_above_grasp_m),
                approach_direction=approach_dir,
                grasp_yaw_degrees=None,
                initial_joints=nut_seed,
                joint_bounds_degrees=nut_bounds,
            )
            if h_try.success:
                g_try = solve_ik(
                    (tx, ty, z_plane),
                    approach_direction=approach_dir,
                    grasp_yaw_degrees=None,
                    initial_joints=h_try.joints,
                    joint_bounds_degrees=nut_bounds,
                )
                if g_try.success:
                    ik_hover, ik_grasp = h_try, g_try
            if ik_hover is None or ik_grasp is None:
                raise RuntimeError(f"[{stage}] Nut Hover/Grasp IK failed")
        else:
            # Gripper local +X points toward the moving right finger; -X points toward the fixed left finger.
            tip_x_xy = fk["gripper_tip"][:2, 0]
            cur_yaw_deg = math.degrees(math.atan2(tip_x_xy[1], tip_x_xy[0]))
            cand_a = _wrap_deg(bolt_yaw_deg + 90.0)
            cand_b = _wrap_deg(bolt_yaw_deg - 90.0)
            if abs(tilt_deg) >= 1.0 and math.hypot(float(p0[0]), float(p0[1])) > 1e-4:
                outward_yaw = math.degrees(math.atan2(float(p0[1]), float(p0[0])))
                ordered_yaws = sorted((cand_a, cand_b), key=lambda y: abs(_wrap_deg(y - outward_yaw)))
            else:
                ordered_yaws = sorted((cand_a, cand_b), key=lambda y: abs(_wrap_deg(y - cur_yaw_deg)))

            grasp_yaw_deg = ordered_yaws[0]
            for cand_yaw in ordered_yaws:
                yaw_rad = math.radians(cand_yaw)
                cx_t = float(p0[0]) - left_bias_m * math.cos(yaw_rad)
                cy_t = float(p0[1]) - left_bias_m * math.sin(yaw_rad)
                h_try = solve_ik((cx_t, cy_t, z_plane + hover_above_grasp_m), approach_direction=approach_dir, grasp_yaw_degrees=cand_yaw, initial_joints=snap_joints)
                if not h_try.success:
                    continue
                g_try = solve_ik((cx_t, cy_t, z_plane), approach_direction=approach_dir, grasp_yaw_degrees=cand_yaw, initial_joints=h_try.joints)
                if g_try.success:
                    grasp_yaw_deg, tx, ty, ik_hover, ik_grasp = cand_yaw, cx_t, cy_t, h_try, g_try
                    break

            if ik_hover is None or ik_grasp is None:
                raise RuntimeError(f"[{stage}] Hover/Grasp IK failed for both perpendicular yaws")

        grasp_xyz = (tx, ty, z_plane)
        if self.on_vis is not None:
            self.on_vis(_annotate_segmentation(frame, raw_detections, det, grasp_xyz, bolt_yaw_deg, grasp_yaw_deg, stage=stage))
        if self.on_all_vis is not None:
            self.on_all_vis(_annotate_all_detections(frame, raw_detections))
        self.emit(
            f"[{stage}] Target xyz=({tx*100:.1f}, {ty*100:.1f}, {z_plane*100:.1f}) cm "
            f"(left_bias={left_bias_m*1000:.1f}mm, tilt={tilt_deg:g}d), bolt={bolt_yaw_deg:.1f}d -> jaw={grasp_yaw_deg:.1f}d"
        )
        return ik_hover, ik_grasp, (float(p0[0]), float(p0[1])), str(det.get("label", "screw"))

    def _report(self, **result) -> None:
        if self.on_result is None:
            return
        with self._lock:
            gripper = (self._arm_state or {}).get("gripper")
        try:
            self.on_result({**result, "gripper": gripper})
        except Exception as exc:
            self.emit(f"[report] failed: {exc}")

    def _verify_after_lift(self, min_stall_pos: float | None = None) -> bool:
        """Check after lifting whether the gripper stalled above 0 (holding the bolt)."""
        if min_stall_pos is None:     # the closed-empty reading depends on the gripper's calibration
            min_stall_pos = float(self.calib.get("grasp_verify_min_gripper", 0.8))
        cur = self._get_joints()
        grip = float(cur.get("gripper", 0.0))
        held = grip >= min_stall_pos
        if held:
            self.emit(f"[verify] Gripper stalled at {grip:.1f} (>= {min_stall_pos:.1f}) - bolt grasped!")
        else:
            self.emit(f"[verify] Gripper closed to {grip:.1f} (< {min_stall_pos:.1f}) - grasp missed (empty)")
        return held

    def run(
        self,
        grasp_z_m: float,
        hover_above_grasp_m: float,
        left_bias_m: float = 0.012,
        gripper_open: float = GRIPPER_OPEN,
        return_home_on_fail: bool = True,
        go_home_first: bool = True,
        deprioritized_xy: list[tuple[float, float]] | None = None,
        tilt_deg: float = 10.0,
        target_mode: str = "bolts",
        nut_params: dict | None = None,
    ) -> bool:
        self._check_stop()
        home_open = {**{k: float(self.calib["home_joints"][k]) for k in ARM_JOINTS}, "gripper": gripper_open}
        cur = self._get_joints()
        if go_home_first and max(abs(cur.get(k, home_open[k]) - home_open[k]) for k in ARM_JOINTS) > 3.0:
            self._wait_step("Move to home pose")
            self._move_to(home_open, "Home pose (gripper open)")

        self._wait_step("Move to view pose")
        view_joints = {**{k: float(self.calib["view_joints"][k]) for k in ARM_JOINTS}, "gripper": gripper_open}
        self._move_to(view_joints, "View pose (gripper open)")

        self.emit("Settling 1.0 s before snapshot...")
        self._sleep(1.0)

        z_plane = grasp_z_m
        ik_hover, _, bolt_xy, target_label = self._plan_from_snapshot(
            z_plane,
            hover_above_grasp_m,
            left_bias_m,
            stage="view",
            min_aspect=1.3,
            deprioritized_xy=deprioritized_xy,
            tilt_deg=tilt_deg,
            target_mode=target_mode,
            nut_params=nut_params,
        )
        is_nut_target = "nut" in target_label.lower()
        active_open = float(nut_params["gripper_open"]) if (is_nut_target and nut_params) else gripper_open
        active_mode = "nuts" if is_nut_target else "bolts"
        if is_nut_target and nut_params:
            z_plane = float(nut_params["grasp_z_m"])
            hover_above_grasp_m = float(nut_params["hover_above_grasp_m"])
            left_bias_m = float(nut_params["left_bias_m"])
            tilt_deg = float(nut_params["tilt_deg"])

        self._wait_step("Move to hover above bolt")
        self._move_to({**ik_hover.joints, "gripper": active_open}, "Hover above target", max_speed=30.0, precise=True)
        self._sleep(0.5)

        for refine_idx in range(1, 6):
            anchor_tol = 0.06 if refine_idx == 1 else 0.035
            ik_hover2, ik_grasp, bolt_xy2, target_label = self._plan_from_snapshot(
                z_plane,
                hover_above_grasp_m,
                left_bias_m,
                stage=f"hover-{refine_idx}",
                min_aspect=1.3,
                anchor_xy=bolt_xy,
                max_anchor_dist_m=anchor_tol,
                tilt_deg=tilt_deg,
                target_mode=active_mode,
            )
            xy_shift_mm = math.hypot(bolt_xy2[0] - bolt_xy[0], bolt_xy2[1] - bolt_xy[1]) * 1000.0
            joint_delta = max(abs(ik_hover2.joints[k] - ik_hover.joints[k]) for k in ARM_JOINTS)
            bolt_xy = bolt_xy2
            ik_hover = ik_hover2
            if xy_shift_mm <= 3.0 and joint_delta <= 1.0:
                self.emit(f"[hover-{refine_idx}] Aligned (shift={xy_shift_mm:.1f}mm, max_d={joint_delta:.2f}d)")
                break
            if refine_idx == 5:
                self.emit(f"[hover-5] Max refines reached (shift={xy_shift_mm:.1f}mm, max_d={joint_delta:.2f}d)")
                break
            self._wait_step(f"Refine hover pose ({refine_idx}/5)")
            self._move_to({**ik_hover.joints, "gripper": active_open}, f"Refine hover {refine_idx}", max_speed=15.0, precise=True)
            self._sleep(0.4)

        self._wait_step("Drop to grasp height")
        self._move_to({**ik_grasp.joints, "gripper": active_open}, "Drop to grasp height", max_speed=15.0, precise=True)
        self._wait_step("Close gripper")
        self._move_to({**ik_grasp.joints, "gripper": GRIPPER_CLOSED}, "Close gripper", max_speed=5.0)
        self._sleep(0.3)
        self._wait_step("Lift up")
        self._move_to({**ik_hover.joints, "gripper": GRIPPER_CLOSED}, "Lift up", max_speed=15.0)
        self._sleep(0.3)

        grasped = self._verify_after_lift()
        self._report(grasped=grasped, label=target_label, part_xy_arm=[round(float(v), 4) for v in bolt_xy])

        if not grasped:
            if return_home_on_fail:
                self._wait_step("Return home")
                self._move_to(home_open, "Return home")
            else:
                self._move_to({**ik_hover.joints, "gripper": active_open}, "Open gripper (retrying from view)", max_speed=30.0)
            self.emit("[drop] Grasp failed — skipping bucket transfer.")
            return False

        self._wait_step("Return home")
        home_joints = {**{k: float(self.calib["home_joints"][k]) for k in ARM_JOINTS}, "gripper": GRIPPER_CLOSED}
        self._move_to(home_joints, "Return home")

        bucket_key = "nut_bucket_joints" if "nut" in target_label.lower() else "bolt_bucket_joints"
        bucket_name = "nut bucket" if bucket_key == "nut_bucket_joints" else "bolt bucket"
        if bucket_key in self.calib:
            bucket_closed = {**{k: float(self.calib[bucket_key][k]) for k in ARM_JOINTS}, "gripper": GRIPPER_CLOSED}
            self._wait_step(f"Transfer to {bucket_name}")
            self._move_to(bucket_closed, f"Transfer to {bucket_name}")

            self._wait_step(f"Release gripper at {bucket_name}")
            bucket_open = {**{k: float(self.calib[bucket_key][k]) for k in ARM_JOINTS}, "gripper": active_open}
            self._move_to(bucket_open, f"Release gripper at {bucket_name}", max_speed=15.0)

            self._wait_step("Return home (after drop)")
            self._move_to(home_open, "Return home (after drop)")
        else:
            self.emit(f"[drop] {bucket_key} not calibrated; skipping bucket transfer.")
        self.emit("Grasp cycle complete.")
        return True

    def run_loop(
        self,
        grasp_z_m: float,
        hover_above_grasp_m: float,
        left_bias_m: float = 0.012,
        gripper_open: float = GRIPPER_OPEN,
        tilt_deg: float = 10.0,
        target_mode: str = "bolts",
        nut_params: dict | None = None,
    ) -> int:
        cycle = 0
        grasped_count = 0
        consecutive_misses = 0
        go_home_first = True
        self._deprioritized_xy.clear()
        home_open = {**{k: float(self.calib["home_joints"][k]) for k in ARM_JOINTS}, "gripper": gripper_open}
        try:
            while True:
                self._check_stop()
                cycle += 1
                self.emit(f"=== Full loop cycle #{cycle} ===")
                try:
                    grasped = self.run(
                        grasp_z_m,
                        hover_above_grasp_m,
                        left_bias_m=left_bias_m,
                        gripper_open=gripper_open,
                        return_home_on_fail=False,
                        go_home_first=go_home_first,
                        deprioritized_xy=self._deprioritized_xy,
                        tilt_deg=tilt_deg,
                        target_mode=target_mode,
                        nut_params=nut_params,
                    )
                except NoTargetsError as exc:
                    if exc.stage == "view":
                        self._move_to(home_open, "Return home (no more targets)")
                        self.emit(f"Full loop complete after {grasped_count} grasp(s): no more good targets at view.")
                        return grasped_count
                    if exc.bolt_xy is not None:
                        self._deprioritized_xy.append(exc.bolt_xy)
                        self.emit(
                            f"Cycle #{cycle} false alarm at ({exc.bolt_xy[0]*100:.1f}, {exc.bolt_xy[1]*100:.1f}) cm; "
                            f"deprioritized ({len(self._deprioritized_xy)} total) and going straight to view."
                        )
                    else:
                        self.emit(f"Cycle #{cycle} lost target ({exc}); going straight to view.")
                    self._report(grasped=False, reason=str(exc))
                    go_home_first = False
                    consecutive_misses += 1
                except Exception as exc:
                    if self._stop_event.is_set():
                        raise
                    # e.g. IK failure for one target: count it as a miss instead of ending the loop
                    self.emit(f"Cycle #{cycle} failed ({exc}); trying again from home.")
                    self._report(grasped=False, reason=str(exc))
                    go_home_first = True
                    consecutive_misses += 1
                else:
                    if grasped:
                        grasped_count += 1
                    go_home_first = grasped
                    consecutive_misses = 0 if grasped else consecutive_misses + 1
                if consecutive_misses >= 3:
                    self._move_to(home_open, "Return home (missed 3x)")
                    self.emit("Full loop stopped after 3 consecutive missed grasps.")
                    return grasped_count
        finally:
            self._deprioritized_xy.clear()
