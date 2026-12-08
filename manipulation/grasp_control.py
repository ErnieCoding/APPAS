"""State-machine controller for SO-101 grasp calibration (`manipulation_calibration/grasp_calibration.py`)."""
import math
import threading
import time
from typing import Callable

import cv2
import numpy as np

from common import bus
from manipulation.ik import solve_ik
from manipulation.kinematics import ARM_JOINTS, forward_kinematics
from manipulation.manipulation_node import get_wrist_snapshot, segment_frame, send_arm_goal

GRIPPER_OPEN = 85.0
GRIPPER_CLOSED = 0.0
ALL_JOINTS = (*ARM_JOINTS, "gripper")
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
        self._arm_state: dict[str, float] | None = None
        self._state_event = threading.Event()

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

    def stop(self) -> None:
        self._stop_event.set()
        self._step_event.set()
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

    def _move_to(self, target: dict[str, float], label: str, max_speed: float | None = None) -> None:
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
        arm_dur = max_arm_delta / speed if max_arm_delta > 0.0 else 0.0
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
                frac = elapsed / duration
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
                return
            time.sleep(0.05)

    def _plan_from_snapshot(
        self,
        z_plane: float,
        hover_above_grasp_m: float,
        left_bias_m: float,
        stage: str,
        min_aspect: float = 1.3,
        anchor_xy: tuple[float, float] | None = None,
        max_anchor_dist_m: float = 0.045,
    ):
        self.emit(f"[{stage}] Capturing wrist snapshot & segmenting...")
        frame, snap_meta = get_wrist_snapshot(self.session)
        self._check_stop()
        seg = segment_frame(self.session, frame, prompts=("screw", "bolt"), confidence=0.35)
        self._check_stop()

        raw_detections = seg.get("detections", [])
        detections = [d for d in raw_detections if float(d.get("aspect_ratio", 1.0)) >= min_aspect]
        if len(detections) < len(raw_detections):
            self.emit(f"[{stage}] Filtered out {len(raw_detections) - len(detections)} round detection(s) (aspect < {min_aspect})")
        if not detections:
            if self.on_all_vis is not None:
                self.on_all_vis(_annotate_all_detections(frame, raw_detections))
            if self.on_vis is not None:
                vis = _annotate_all_detections(frame, raw_detections) if raw_detections else frame.copy()
                msg = f"[{stage}] All {len(raw_detections)} filtered (aspect < {min_aspect})" if raw_detections else f"[{stage}] 0 detections"
                cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (0, 0, 0), -1)
                cv2.putText(vis, msg, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 140, 255), 1, cv2.LINE_AA)
                self.on_vis(vis)
            raise RuntimeError(f"[{stage}] No elongated bolt/screw detected")

        snap_joints = snap_meta.get("joints") or self._get_joints()
        fk = forward_kinematics(snap_joints)
        t_bc = fk["wrist_camera"]

        if anchor_xy is not None:
            near = []
            for d in detections:
                px = _pixel_to_plane(float(d["centroid"][0]), float(d["centroid"][1]), z_plane, t_bc, self._camera_matrix, self._dist_coeffs)
                if math.hypot(float(px[0]) - anchor_xy[0], float(px[1]) - anchor_xy[1]) <= max_anchor_dist_m:
                    near.append(d)
            if near:
                detections = near

        det = max(detections, key=lambda d: float(d.get("score", 0.0)))
        cx, cy = float(det["centroid"][0]), float(det["centroid"][1])
        mx, my = float(det["major_axis"][0]), float(det["major_axis"][1])
        self.emit(
            f"[{stage}] {det['label']} (score={det['score']:.2f}, aspect={det.get('aspect_ratio', 0):.2f}, "
            f"centroid=({cx:.1f}, {cy:.1f}), angle={det['angle_deg']:.1f} deg)"
        )

        p0 = _pixel_to_plane(cx, cy, z_plane, t_bc, self._camera_matrix, self._dist_coeffs)
        p1 = _pixel_to_plane(cx + 20.0 * mx, cy + 20.0 * my, z_plane, t_bc, self._camera_matrix, self._dist_coeffs)
        axis_xy = p1[:2] - p0[:2]
        bolt_yaw_deg = math.degrees(math.atan2(axis_xy[1], axis_xy[0]))

        # Gripper local +X points toward the moving right finger; -X points toward the fixed left finger.
        tip_x_xy = fk["gripper_tip"][:2, 0]
        cur_yaw_deg = math.degrees(math.atan2(tip_x_xy[1], tip_x_xy[0]))
        cand_a = _wrap_deg(bolt_yaw_deg + 90.0)
        cand_b = _wrap_deg(bolt_yaw_deg - 90.0)
        grasp_yaw_deg = cand_a if abs(_wrap_deg(cand_a - cur_yaw_deg)) <= abs(_wrap_deg(cand_b - cur_yaw_deg)) else cand_b

        # Shift gripper_tip toward -X_tip (fixed-left-finger side) so the open jaw gap lands on the bolt.
        yaw_rad = math.radians(grasp_yaw_deg)
        tx = float(p0[0]) - left_bias_m * math.cos(yaw_rad)
        ty = float(p0[1]) - left_bias_m * math.sin(yaw_rad)
        grasp_xyz = (tx, ty, z_plane)
        hover_xyz = (tx, ty, z_plane + hover_above_grasp_m)
        if self.on_vis is not None:
            self.on_vis(_annotate_segmentation(frame, raw_detections, det, grasp_xyz, bolt_yaw_deg, grasp_yaw_deg, stage=stage))
        if self.on_all_vis is not None:
            self.on_all_vis(_annotate_all_detections(frame, raw_detections))
        self.emit(
            f"[{stage}] Target xyz=({tx*100:.1f}, {ty*100:.1f}, {z_plane*100:.1f}) cm "
            f"(left_bias={left_bias_m*1000:.1f}mm), bolt={bolt_yaw_deg:.1f}d -> jaw={grasp_yaw_deg:.1f}d"
        )

        ik_hover = solve_ik(hover_xyz, approach_direction=(0.0, 0.0, -1.0), grasp_yaw_degrees=grasp_yaw_deg, initial_joints=snap_joints)
        if not ik_hover.success:
            raise RuntimeError(f"[{stage}] Hover IK failed (pos_err={ik_hover.position_error_meters*1000:.1f}mm, ang_err={ik_hover.approach_error_degrees:.1f}deg)")

        ik_grasp = solve_ik(grasp_xyz, approach_direction=(0.0, 0.0, -1.0), grasp_yaw_degrees=grasp_yaw_deg, initial_joints=ik_hover.joints)
        if not ik_grasp.success:
            raise RuntimeError(f"[{stage}] Grasp IK failed (pos_err={ik_grasp.position_error_meters*1000:.1f}mm, ang_err={ik_grasp.approach_error_degrees:.1f}deg)")
        return ik_hover, ik_grasp, (float(p0[0]), float(p0[1]))

    def _verify_after_lift(self, min_stall_pos: float = 2.5) -> bool:
        """Check after lifting whether the gripper stalled above 0 (holding the bolt)."""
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
    ) -> None:
        self._check_stop()
        home_open = {**{k: float(self.calib["home_joints"][k]) for k in ARM_JOINTS}, "gripper": gripper_open}
        cur = self._get_joints()
        if max(abs(cur.get(k, home_open[k]) - home_open[k]) for k in ARM_JOINTS) > 3.0:
            self._wait_step("Move to home pose")
            self._move_to(home_open, "Home pose (gripper open)")

        self._wait_step("Move to view pose")
        view_joints = {**{k: float(self.calib["view_joints"][k]) for k in ARM_JOINTS}, "gripper": gripper_open}
        self._move_to(view_joints, "View pose (gripper open)")

        self.emit("Settling 1.0 s before snapshot...")
        self._sleep(1.0)

        z_plane = grasp_z_m
        ik_hover, _, bolt_xy = self._plan_from_snapshot(z_plane, hover_above_grasp_m, left_bias_m, stage="view")

        self._wait_step("Move to hover above bolt")
        self._move_to({**ik_hover.joints, "gripper": gripper_open}, "Hover above bolt", max_speed=30.0)
        self._sleep(0.5)

        for refine_idx in range(1, 6):
            ik_hover2, ik_grasp, bolt_xy2 = self._plan_from_snapshot(
                z_plane, hover_above_grasp_m, left_bias_m, stage=f"hover-{refine_idx}", anchor_xy=bolt_xy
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
            self._move_to({**ik_hover.joints, "gripper": gripper_open}, f"Refine hover {refine_idx}", max_speed=15.0)
            self._sleep(0.4)

        self._wait_step("Drop to grasp height")
        self._move_to({**ik_grasp.joints, "gripper": gripper_open}, "Drop to grasp height", max_speed=15.0)
        self._wait_step("Close gripper")
        self._move_to({**ik_grasp.joints, "gripper": GRIPPER_CLOSED}, "Close gripper", max_speed=5.0)
        self._sleep(0.3)
        self._wait_step("Lift up")
        self._move_to({**ik_hover.joints, "gripper": GRIPPER_CLOSED}, "Lift up", max_speed=15.0)
        self._sleep(0.3)

        self._verify_after_lift()

        self._wait_step("Return home")
        home_joints = {**{k: float(self.calib["home_joints"][k]) for k in ARM_JOINTS}, "gripper": GRIPPER_CLOSED}
        self._move_to(home_joints, "Return home")
        self.emit("Grasp cycle complete.")
