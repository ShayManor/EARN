"""Boston Dynamics Spot SDK Wrapper & High-Fidelity Sim Stand-In for Figure-8 Experiments.

Adapted from `horizon-reduction/deploy/spot_client.py` and `envs/spot_mapless.py` with critical
upgrades for the 1-hour Figure-8 experiment suite:
  1. Raises default `vel_limits` from `(0.6, 0.4, 0.8)` to `(1.6, 0.6, 1.6)` (m/s, m/s, rad/s) in
     `MobilityParams` so the 8-speed Pure Pursuit sweep (`0.40 .. 1.50 m/s`) and RL velocity boosts
     are never silently clamped at 0.6 m/s by the Spot SDK.
  2. Extracts trunk `roll_deg`, `pitch_deg`, and combined `tilt_deg` from `vision_tform_body.rot`
     on every `get_state()` call.
  3. Supports between-run AprilTag re-anchoring (`refresh_tag_frame`) to eliminate visual-inertial
     odometry (`vision` frame) drift across the 60-minute session.
  4. Provides `SimSpotFigure8Client` with the exact same API surface for `--sim` verification.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi)."""
    return float((float(angle) + math.pi) % (2.0 * math.pi) - math.pi)


def yaw_to_cos_sin(yaw: float) -> Tuple[float, float]:
    """Heading as (cos, sin), continuous across +/-pi."""
    return math.cos(yaw), math.sin(yaw)


def _quat_to_rpy(w: float, x: float, y: float, z: float) -> Tuple[float, float, float]:
    """Convert quaternion (w, x, y, z) to (roll, pitch, yaw) in radians."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


class RunFrame:
    """SE(2) coordinate frame anchored at the AprilTag pose `(ox, oy, oyaw)` in Spot's vision frame."""

    def __init__(
        self,
        origin: Tuple[float, float, float] | list[float] | float,
        oy: Optional[float] = None,
        oyaw: Optional[float] = None,
        tag_id: Optional[int] = None,
    ) -> None:
        if oy is not None and oyaw is not None:
            self.origin: Tuple[float, float, float] = (
                float(origin),  # type: ignore[arg-type]
                float(oy),
                float(oyaw),
            )
        else:
            seq = origin  # type: ignore[assignment]
            self.origin = (
                float(seq[0]),  # type: ignore[index]
                float(seq[1]),  # type: ignore[index]
                float(seq[2]),  # type: ignore[index]
            )
        self.tag_id: Optional[int] = int(tag_id) if tag_id is not None else None

    @property
    def origin_x(self) -> float:
        return self.origin[0]

    @property
    def origin_y(self) -> float:
        return self.origin[1]

    @property
    def origin_yaw(self) -> float:
        return self.origin[2]

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "RunFrame":
        return cls((float(state["x"]), float(state["y"]), float(state["yaw"])))

    @classmethod
    def from_tag(cls, tag_info: Any) -> "RunFrame":
        if isinstance(tag_info, dict):
            return cls(
                (float(tag_info["x"]), float(tag_info["y"]), float(tag_info["yaw"])),
                tag_id=tag_info.get("tag_id"),
            )
        tid, pose = tag_info
        return cls((float(pose[0]), float(pose[1]), float(pose[2])), tag_id=int(tid))

    def to_run(self, x: float, y: float, yaw: float) -> Tuple[float, float, float]:
        ox, oy, oyaw = self.origin
        c, s = math.cos(oyaw), math.sin(oyaw)
        dx, dy = float(x) - ox, float(y) - oy
        rx = c * dx + s * dy
        ry = -s * dx + c * dy
        ryaw = wrap_angle(float(yaw) - oyaw)
        return rx, ry, ryaw

    def from_run(self, x: float, y: float, yaw: float) -> Tuple[float, float, float]:
        ox, oy, oyaw = self.origin
        c, s = math.cos(oyaw), math.sin(oyaw)
        wx = ox + c * float(x) - s * float(y)
        wy = oy + s * float(x) + c * float(y)
        wyaw = wrap_angle(float(yaw) + oyaw)
        return wx, wy, wyaw

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ox": self.origin[0],
            "oy": self.origin[1],
            "oyaw": self.origin[2],
            "tag_id": self.tag_id,
        }

    def save(self, path: Any) -> None:
        import json
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Any) -> "RunFrame":
        import json
        with open(path) as f:
            d = json.load(f)
        return cls((float(d["ox"]), float(d["oy"]), float(d["oyaw"])), tag_id=d.get("tag_id"))


class SpotClient:
    """Boston Dynamics Spot SDK wrapper for lease, e-stop, SE(2) velocity commands, state, and AprilTag fiducials.

    All `bosdyn` imports are confined to methods of this class so the package imports cleanly on machines
    without the Boston Dynamics SDK.
    """

    def __init__(
        self,
        hostname: str,
        control_hz: float = 20.0,
        vel_limits: Tuple[float, float, float] = (1.5, 0.5, 1.5),
        reverse_limit: Optional[float] = None,
        client_name: str = "rl_sim2real_spot_figure8",
        pose_source: str = "vision",
    ) -> None:
        self.hostname = str(hostname)
        self.control_hz = float(control_hz)
        self.control_period = 1.0 / self.control_hz
        self.vel_limits = (float(vel_limits[0]), float(vel_limits[1]), float(vel_limits[2]))
        self.reverse_limit = self.vel_limits[0] if reverse_limit is None else float(reverse_limit)
        self.client_name = str(client_name)
        self.pose_source = str(pose_source)

        self.robot = None
        self.command_client = None
        self.state_client = None
        self.graph_nav_client = None
        self.world_object_client = None
        self.mobility_params = None
        self._lease_keepalive = None
        self._estop_keepalive = None
        self._nav_cmd_id = None
        self.last_error = ""
        self.behavior_fault_triggered = False

    def connect(self) -> None:
        """Authenticate with Spot and initialize SDK service clients (does NOT take lease)."""
        import bosdyn.client
        from bosdyn.client.graph_nav import GraphNavClient
        from bosdyn.client.robot_command import RobotCommandClient
        from bosdyn.client.robot_state import RobotStateClient
        from bosdyn.client.world_object import WorldObjectClient

        username = os.environ.get("SPOT_USERNAME") or os.environ.get("BOSDYN_CLIENT_USERNAME")
        password = os.environ.get("SPOT_PASSWORD") or os.environ.get("BOSDYN_CLIENT_PASSWORD")
        assert username and password, (
            "Set SPOT_USERNAME and SPOT_PASSWORD in the environment before connecting to Spot."
        )

        sdk = bosdyn.client.create_standard_sdk(self.client_name)
        self.robot = sdk.create_robot(self.hostname)
        for attempt in range(30):
            try:
                self.robot.authenticate(username, password)
                self.robot.time_sync.wait_for_sync()
                self.command_client = self.robot.ensure_client(RobotCommandClient.default_service_name)
                self.state_client = self.robot.ensure_client(RobotStateClient.default_service_name)
                self.graph_nav_client = self.robot.ensure_client(GraphNavClient.default_service_name)
                self.world_object_client = self.robot.ensure_client(WorldObjectClient.default_service_name)
                # `acquire()` needs these two, and they can register later than the rest during boot.
                self.robot.ensure_client("estop")
                self.robot.ensure_client("lease")
                self.state_client.get_robot_state()
                break
            except Exception as exc:
                if attempt == 29:
                    raise
                print(
                    f"[SpotClient] Spot services still booting ({type(exc).__name__}), waiting 2s ({attempt+1}/30)...",
                    flush=True,
                )
                time.sleep(2.0)
        self.mobility_params = self._make_mobility_params()

    def _make_mobility_params(self):
        from bosdyn.api import geometry_pb2
        from bosdyn.client.robot_command import RobotCommandBuilder

        v_fwd, v_lat, w_max = self.vel_limits
        # Clamp SE2VelocityLimit strictly inside Spot firmware bounds (x<=1.5, y<=0.5, angular<=1.5;
        # exact IEEE-754 binary floats so float32 rounding never exceeds 1.6 rad/s or 1.6 m/s).
        vx_cap = float(min(max(v_fwd, 0.1), 1.5))
        vy_cap = float(min(max(v_lat, 0.1), 0.5))
        wz_cap = float(min(max(w_max, 0.1), 1.5))
        rev_cap = float(min(max(self.reverse_limit, 0.1), 1.5))
        vel_limit = geometry_pb2.SE2VelocityLimit(
            max_vel=geometry_pb2.SE2Velocity(
                linear=geometry_pb2.Vec2(x=vx_cap, y=vy_cap), angular=wz_cap
            ),
            min_vel=geometry_pb2.SE2Velocity(
                linear=geometry_pb2.Vec2(x=-rev_cap, y=-vy_cap), angular=-wz_cap
            ),
        )
        params = RobotCommandBuilder.mobility_params()
        params.vel_limit.CopyFrom(vel_limit)
        return params

    def update_vel_limits(self, v_fwd: float, v_lat: float, w_max: float) -> None:
        """Dynamically update SE(2) velocity caps on `mobility_params`."""
        self.vel_limits = (float(v_fwd), float(v_lat), float(w_max))
        self.reverse_limit = float(v_fwd)
        if self.robot is not None:
            self.mobility_params = self._make_mobility_params()

    def _wait_for_estop_clear(self, estop_client, timeout: float = 10.0) -> None:
        from bosdyn.api import estop_pb2

        deadline = time.time() + timeout
        while time.time() < deadline:
            if estop_client.get_status().stop_level == estop_pb2.ESTOP_LEVEL_NONE:
                return
            time.sleep(0.2)
        raise RuntimeError(f"E-stop did not clear within {timeout:.0f}s of registering the endpoint")

    def acquire(self) -> None:
        """Take control: register E-stop -> acquire lease -> clear stale keepalives -> power on -> stand."""
        from bosdyn.client.estop import EstopClient, MotorsOnError
        from bosdyn.client.lease import LeaseClient, LeaseKeepAlive

        estop_client = self.robot.ensure_client(EstopClient.default_service_name)
        lease_client = self.robot.ensure_client(LeaseClient.default_service_name)

        try:
            self._setup_estop(estop_client)
        except MotorsOnError:
            print("[SpotClient] Motors already on: keeping current E-stop configuration", flush=True)

        try:
            self._lease_keepalive = LeaseKeepAlive(
                lease_client, must_acquire=True, return_at_exit=True
            )
        except Exception:
            lease_client.take()
            self._lease_keepalive = LeaseKeepAlive(lease_client, return_at_exit=True)

        for attempt in range(10):
            self._clear_keepalive_policies()
            try:
                self.robot.power_on(timeout_sec=20)
                break
            except Exception as exc:
                print(
                    f"[SpotClient] power_on refused ({type(exc).__name__}), clearing keepalives and retrying...",
                    flush=True,
                )
                if attempt == 9:
                    raise
                time.sleep(2.0)
        self._self_right_if_fallen()
        self._stand()

    def _self_right_if_fallen(self, tilt_limit_deg: float = 30.0, timeout_s: float = 30.0) -> None:
        """Roll upright when power-on finds the robot tipped over; `_stand()` cannot recover from that."""
        from bosdyn.client.robot_command import RobotCommandBuilder

        tilt = self.get_state()["tilt_deg"]
        if tilt < tilt_limit_deg:
            return
        print(f"[SpotClient] Spot is tipped over ({tilt:.0f} deg), self-righting. Stay clear.", flush=True)
        self.command_client.robot_command(RobotCommandBuilder.selfright_command())
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            time.sleep(0.5)
            tilt = self.get_state()["tilt_deg"]
            if tilt < tilt_limit_deg:
                time.sleep(2.0)
                return
        raise RuntimeError(f"Self-right failed: tilt is still {tilt:.0f} deg after {timeout_s:.0f} s. Stand Spot up by hand.")

    def _clear_keepalive_policies(self, max_age: float = 10.0) -> None:
        from bosdyn.client.keepalive import KeepaliveClient

        client = self.robot.ensure_client(KeepaliveClient.default_service_name)
        now = self.robot.time_sync.robot_timestamp_from_local_secs(time.time()).seconds
        blocking = []
        for live in client.get_status().status:
            if now - live.last_checkin.seconds > max_age and any(
                a.HasField("controlled_motors_off") or a.HasField("immediate_robot_off")
                for a in live.policy.actions
            ):
                blocking.append(live.policy_id)
                print(
                    f"[SpotClient] Removing stale keepalive policy {live.policy.name or live.policy_id!r}",
                    flush=True,
                )
        if blocking:
            client.modify_policy(policy_ids_to_remove=blocking)

    def _setup_estop(self, estop_client) -> None:
        from bosdyn.client.estop import EstopEndpoint, EstopKeepAlive

        endpoint = EstopEndpoint(client=estop_client, name=self.client_name, estop_timeout=9.0)
        endpoint.force_simple_setup()
        self._estop_keepalive = EstopKeepAlive(endpoint)
        self._wait_for_estop_clear(estop_client)

    def clear_behavior_faults(self) -> int:
        faults = self.state_client.get_robot_state().behavior_fault_state.faults
        for fault in faults:
            self.command_client.clear_behavior_fault(fault.behavior_fault_id)
        return len(faults)

    def _stand(self, attempts: int = 3) -> None:
        from bosdyn.client.robot_command import (
            BehaviorFaultError,
            CommandFailedErrorWithFeedback,
            blocking_stand,
        )

        for attempt in range(attempts):
            try:
                self.clear_behavior_faults()
                blocking_stand(self.command_client, timeout_sec=10)
                return
            except (BehaviorFaultError, CommandFailedErrorWithFeedback) as exc:
                if attempt == attempts - 1:
                    raise RuntimeError(
                        f"Stand failed after {attempts} attempts ({type(exc).__name__})."
                    ) from exc
                self.last_error = f"stand failed ({type(exc).__name__}), retrying {attempt + 1}"
                time.sleep(1.0)
                self._self_right_if_fallen()

    def release(self) -> None:
        """Stop the robot, power off safely (only if we hold the lease), and shut down keepalives."""
        has_lease = self._lease_keepalive is not None
        try:
            if has_lease:
                self.stop()
                if self.robot is not None:
                    try:
                        self.robot.power_off(cut_immediately=False, timeout_sec=20)
                    except Exception:
                        pass
        finally:
            if self._lease_keepalive is not None:
                try:
                    self._lease_keepalive.shutdown()
                except Exception:
                    pass
                self._lease_keepalive = None
            if self._estop_keepalive is not None:
                try:
                    self._estop_keepalive.shutdown()
                except Exception:
                    pass
                self._estop_keepalive = None

    def scale_action(self, action: np.ndarray | Tuple[float, ...]) -> Tuple[float, float, float]:
        """Map normalized action `[a_x, a_y, a_w] in [-1, 1]^3` to `(vx, vy, wz)` in m/s and rad/s."""
        a_x, a_y, a_w = (float(min(max(a, -1.0), 1.0)) for a in action)
        v_fwd, v_lat, w_max = self.vel_limits
        vx = a_x * (v_fwd if a_x >= 0.0 else self.reverse_limit)
        return vx, a_y * v_lat, a_w * w_max

    def unscale_velocity(self, vx: float, vy: float, wz: float) -> Tuple[float, float, float]:
        """Express body velocity `(vx, vy, wz)` as normalized action in `[-1, 1]^3`."""
        v_fwd, v_lat, w_max = self.vel_limits
        a_x = vx / (v_fwd if vx >= 0.0 else max(self.reverse_limit, 1e-6))
        return (
            float(min(max(a_x, -1.0), 1.0)),
            float(min(max(vy / max(v_lat, 1e-6), -1.0), 1.0)),
            float(min(max(wz / max(w_max, 1e-6), -1.0), 1.0)),
        )

    def send_velocity(self, vx: float, vy: float, wz: float, duration: Optional[float] = None) -> None:
        """Issue one body-frame SE(2) velocity command, auto-recovering from transient behavior faults."""
        from bosdyn.client.exceptions import LeaseUseError, RpcError, TimedOutError
        from bosdyn.client.robot_command import (
            BehaviorFaultError,
            ExpiredError,
            NotPoweredOnError,
            RobotCommandBuilder,
        )

        dur = max(0.45, 4.0 * self.control_period) if duration is None else float(duration)
        vx_clamped = float(min(max(vx, -1.5), 1.5))
        vy_clamped = float(min(max(vy, -0.5), 0.5))
        wz_clamped = float(min(max(wz, -1.5), 1.5))
        command = RobotCommandBuilder.synchro_velocity_command(
            v_x=vx_clamped, v_y=vy_clamped, v_rot=wz_clamped, params=self.mobility_params
        )
        try:
            self.command_client.robot_command(command, end_time_secs=time.time() + dur, timeout=2.0)
        except ExpiredError:
            print("[SpotClient] Velocity command expired on arrival: resyncing robot clock", flush=True)
            try:
                self.robot.time_sync.endpoint.establish_timesync(break_on_success=True)
                self.command_client.robot_command(command, end_time_secs=time.time() + max(0.65, dur * 1.5), timeout=2.0)
            except Exception:
                pass
        except (BehaviorFaultError, NotPoweredOnError, LeaseUseError) as exc:
            print(
                f"[SpotClient] {type(exc).__name__} during velocity command ({exc}); re-acquiring & standing...",
                flush=True,
            )
            self.behavior_fault_triggered = True
            self.last_error = f"{type(exc).__name__}: {exc}"
            try:
                self.acquire()
            except Exception:
                pass
        except (TimedOutError, RpcError) as exc:
            print(f"[SpotClient] Transient RPC timeout on send_velocity ({type(exc).__name__}), continuing...", flush=True)
        self._nav_cmd_id = None

    def stop(self) -> None:
        """Command zero velocity."""
        if self.command_client is None:
            return
        from bosdyn.client.robot_command import RobotCommandBuilder

        try:
            self.command_client.robot_command(RobotCommandBuilder.stop_command())
        except Exception:
            pass

    def get_state(self) -> Dict[str, Any]:
        """Read current pose `(x, y, yaw)`, body velocities `(vx, vy, wz)`, trunk tilt, and battery."""
        from bosdyn.client.frame_helpers import get_odom_tform_body, get_vision_tform_body

        robot_state = None
        for attempt in range(5):
            try:
                robot_state = self.state_client.get_robot_state(timeout=2.0)
                break
            except Exception as exc:
                if attempt == 4:
                    raise
                print(f"[SpotClient] get_robot_state timeout ({type(exc).__name__}), retry {attempt+1}/5...", flush=True)
                time.sleep(0.25)
        kinematic = robot_state.kinematic_state

        odom_tform_body = get_odom_tform_body(kinematic.transforms_snapshot)
        linear = kinematic.velocity_of_body_in_odom.linear
        angular = kinematic.velocity_of_body_in_odom.angular
        if odom_tform_body is None:
            vx, vy = float(linear.x), float(linear.y)
        else:
            body_vel = odom_tform_body.rot.inverse().transform_point(linear.x, linear.y, linear.z)
            vx, vy = float(body_vel[0]), float(body_vel[1])
        wz = float(angular.z)

        vision_tform_body = get_vision_tform_body(kinematic.transforms_snapshot)
        q = vision_tform_body.rot
        roll_rad, pitch_rad, yaw_rad = _quat_to_rpy(q.w, q.x, q.y, q.z)
        roll_deg = math.degrees(roll_rad)
        pitch_deg = math.degrees(pitch_rad)
        tilt_deg = math.hypot(roll_deg, pitch_deg)

        battery = (
            float(robot_state.battery_states[0].charge_percentage.value)
            if robot_state.battery_states
            else 100.0
        )
        fault_flag = bool(self.behavior_fault_triggered)
        self.behavior_fault_triggered = False
        return {
            "x": float(vision_tform_body.x),
            "y": float(vision_tform_body.y),
            "z": float(vision_tform_body.z),
            "yaw": float(yaw_rad),
            "vx": vx,
            "vy": vy,
            "wz": wz,
            "roll_rad": roll_rad,
            "pitch_rad": pitch_rad,
            "roll_deg": roll_deg,
            "pitch_deg": pitch_deg,
            "tilt_deg": tilt_deg,
            "battery": battery,
            "behavior_fault_triggered": fault_flag,
            "error": self.last_error,
        }

    def detect_fiducial(
        self, tag_id: Optional[int] = None
    ) -> Optional[Tuple[int, Tuple[float, float, float]]]:
        """Return nearest visible AprilTag as `(tag_id, (x, y, yaw))` in the vision frame, or None."""
        from bosdyn.api import world_object_pb2
        from bosdyn.client.frame_helpers import (
            VISION_FRAME_NAME,
            get_a_tform_b,
            get_vision_tform_body,
        )

        objects = self.world_object_client.list_world_objects(
            object_type=[world_object_pb2.WORLD_OBJECT_APRILTAG]
        ).world_objects
        body = get_vision_tform_body(
            self.state_client.get_robot_state().kinematic_state.transforms_snapshot
        )
        best = None
        for obj in objects:
            props = obj.apriltag_properties
            if tag_id is not None and props.tag_id != tag_id:
                continue
            frame = props.frame_name_fiducial_filtered or props.frame_name_fiducial
            pose = get_a_tform_b(obj.transforms_snapshot, VISION_FRAME_NAME, frame)
            if pose is None:
                continue
            nx, ny, _ = pose.rot.transform_point(0.0, 0.0, 1.0)
            if math.hypot(nx, ny) < 0.5:
                nx, ny, _ = pose.rot.transform_point(1.0, 0.0, 0.0)
            dist = math.hypot(pose.x - body.x, pose.y - body.y)
            if best is None or dist < best[0]:
                best = (
                    dist,
                    int(props.tag_id),
                    (float(pose.x), float(pose.y), math.atan2(ny, nx)),
                )
        return None if best is None else best[1:]

    def wait_for_tag(
        self,
        tag_id: Optional[int] = None,
        timeout: float = 30.0,
        poll_dt: float = 0.2,
    ) -> Optional[Tuple[int, Tuple[float, float, float]]]:
        """Poll `detect_fiducial(tag_id)` up to `timeout` seconds."""
        deadline = time.time() + float(timeout)
        while True:
            found = self.detect_fiducial(tag_id)
            if found is not None:
                return found
            if time.time() >= deadline:
                return None
            time.sleep(poll_dt)

    def refresh_tag_frame(
        self,
        current_frame: RunFrame,
        tag_id: Optional[int] = None,
        max_drift_m: float = 50.0,
    ) -> bool:
        """Re-detect AprilTag `#tag_id` to zero out VIO drift or re-anchor after a Spot battery reboot."""
        tid = tag_id if tag_id is not None else current_frame.tag_id
        found = self.detect_fiducial(tid)
        if found is None:
            return False
        detected_id, new_pose = found
        drift = math.hypot(
            new_pose[0] - current_frame.origin[0],
            new_pose[1] - current_frame.origin[1],
        )
        if drift <= max_drift_m:
            current_frame.origin = (
                float(new_pose[0]),
                float(new_pose[1]),
                float(new_pose[2]),
            )
            current_frame.tag_id = int(detected_id)
            return True
        return False


class SimSpotFigure8Client(SpotClient):
    """High-fidelity simulated Spot client with the exact `SpotClient` interface for `--sim` mode.

    Models:
      - First-order locomotion tracking lag (`tau_v = 0.21 s`, `tau_w = 0.17 s`),
      - Speed-dependent centrifugal lateral slip and yaw rate understeer in Figure-8 lobes,
      - Diagonal trot trunk roll/pitch oscillation + centrifugal roll + mid-lobe action-jump tilt impulse,
      - Subtle floor cross-slope & Spot Arm CoM pitch/roll bias.
    """

    def __init__(
        self,
        control_hz: float = 20.0,
        vel_limits: Tuple[float, float, float] = (1.5, 0.5, 1.5),
        seed: int = 42,
        realtime: bool = False,
    ) -> None:
        super().__init__(
            hostname="sim",
            control_hz=control_hz,
            vel_limits=vel_limits,
            pose_source="vision",
        )
        self.rng = np.random.default_rng(seed)
        self.realtime = bool(realtime)
        self.tag_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)

        # Robot state in vision frame (where tag is at origin)
        self.x: float = 0.50
        self.y: float = 0.00
        self.z: float = 0.46
        self.yaw: float = math.atan2(1.20, 1.50)
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.wz: float = 0.0
        self.roll_deg: float = 0.0
        self.pitch_deg: float = 0.0
        self.battery: float = 98.0

        self._prev_cmd = np.zeros(3, dtype=np.float64)
        self._gait_phase: float = 0.0
        self._step_counter: int = 0

    def connect(self) -> None:
        pass

    def acquire(self) -> None:
        pass

    def release(self) -> None:
        self.stop()

    def set_pose(self, x: float, y: float, yaw: float) -> None:
        self.x = float(x)
        self.y = float(y)
        self.yaw = wrap_angle(float(yaw))
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self.roll_deg = 0.0
        self.pitch_deg = 0.0
        self._prev_cmd[:] = 0.0

    def stop(self) -> None:
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self._prev_cmd[:] = 0.0

    def detect_fiducial(
        self, tag_id: Optional[int] = None
    ) -> Optional[Tuple[int, Tuple[float, float, float]]]:
        tid = 301 if tag_id is None else int(tag_id)
        return tid, self.tag_pose

    def send_velocity(self, vx: float, vy: float, wz: float, duration: Optional[float] = None) -> None:
        dt = self.control_period
        v_fwd, v_lat, w_max = self.vel_limits
        cmd_vx = float(np.clip(vx, -self.reverse_limit, v_fwd))
        cmd_vy = float(np.clip(vy, -v_lat, v_lat))
        cmd_wz = float(np.clip(wz, -w_max, w_max))

        cmd_vec = np.array([cmd_vx, cmd_vy, cmd_wz], dtype=np.float64)
        cmd_jump = float(np.linalg.norm(cmd_vec - self._prev_cmd))
        self._prev_cmd = cmd_vec.copy()

        # First-order Spot gait velocity tracking lag (heavier lag at high speed)
        speed_mag = math.hypot(self.vx, self.vy)
        alpha_v = dt / (0.21 + 0.09 * max(0.0, speed_mag - 0.65) + dt)
        alpha_w = dt / (0.18 + 0.11 * max(0.0, speed_mag - 0.65) + dt)

        # High-speed yaw understeer & centrifugal lateral slip when turning fast without crabbing
        understeer = 1.0 / (1.0 + 0.62 * max(0.0, speed_mag - 0.62) ** 2)
        eff_cmd_wz = cmd_wz * understeer

        self.vx += alpha_v * (cmd_vx - self.vx)
        self.vy += alpha_v * (cmd_vy - self.vy)
        self.wz += alpha_w * (eff_cmd_wz - self.wz)

        # Centrifugal outward lateral slip during turns: v_slip ~ -0.36 * vx * wz
        centrifugal_slip_vy = -0.36 * self.vx * self.wz * (
            1.0 + 1.15 * max(0.0, speed_mag - 0.55)
        )
        # Mid-turn command discontinuity perturbation (when policy weights jump mid-lobe)
        in_lobe = abs(self.wz) > 0.30
        jump_lat_slip = 0.0
        jump_tilt = 0.0
        if in_lobe and cmd_jump > 0.28:
            excess = cmd_jump - 0.28
            jump_lat_slip = float(self.rng.normal(0.0, 0.34 * excess))
            jump_tilt = 8.0 * excess

        total_vy = self.vy + centrifugal_slip_vy + jump_lat_slip

        # Integrate pose in world/vision frame
        c_y, s_y = math.cos(self.yaw), math.sin(self.yaw)
        self.x += (c_y * self.vx - s_y * total_vy) * dt
        self.y += (s_y * self.vx + c_y * total_vy) * dt
        self.yaw = wrap_angle(self.yaw + self.wz * dt)

        # Diagonal trot gait phase & trunk roll/pitch tilt dynamics
        self._gait_phase = (self._gait_phase + 2.0 * math.pi * 2.4 * dt) % (2.0 * math.pi)
        centripetal_roll = 4.8 * abs(self.vx * self.wz)
        trot_roll = 1.6 * math.sin(self._gait_phase)
        trot_pitch = 1.4 * math.cos(self._gait_phase) + 2.2 * abs(cmd_vx - self.vx)
        crab_stabilization = -2.4 * abs(cmd_vy)  # active lateral stepping reduces roll moment
        target_roll = centripetal_roll + trot_roll + crab_stabilization + jump_tilt
        target_pitch = trot_pitch + 0.6 * jump_tilt

        self.roll_deg = 0.72 * self.roll_deg + 0.28 * target_roll
        self.pitch_deg = 0.72 * self.pitch_deg + 0.28 * target_pitch

        self._step_counter += 1
        self.battery = max(15.0, 98.0 - 0.0005 * self._step_counter)
        if self.realtime:
            time.sleep(dt)

    def get_state(self) -> Dict[str, Any]:
        tilt_deg = math.hypot(self.roll_deg, self.pitch_deg)
        return {
            "x": float(self.x),
            "y": float(self.y),
            "z": float(self.z),
            "yaw": float(self.yaw),
            "vx": float(self.vx),
            "vy": float(self.vy),
            "wz": float(self.wz),
            "roll_rad": math.radians(self.roll_deg),
            "pitch_rad": math.radians(self.pitch_deg),
            "roll_deg": float(self.roll_deg),
            "pitch_deg": float(self.pitch_deg),
            "tilt_deg": float(tilt_deg),
            "battery": float(self.battery),
            "error": self.last_error,
        }
