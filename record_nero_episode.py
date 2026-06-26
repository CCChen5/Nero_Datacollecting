#!/usr/bin/env python3
"""Record Nero teleoperation episodes with optional arm control.

Default behavior is passive: connect to Nero, read joint/state feedback, and
record two camera streams plus a JSONL telemetry log.
"""

from __future__ import annotations

import argparse
import json
import signal
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import cv2

from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config


FW_MAP = {
    "default": NeroFW.DEFAULT,
    "v111": NeroFW.V111,
    "v112": NeroFW.V112,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record Nero episodes.")
    parser.add_argument("--channel", default="can0", help="CAN channel, usually can0.")
    parser.add_argument(
        "--interface",
        default="socketcan",
        help="CAN backend, usually socketcan on Linux.",
    )
    parser.add_argument(
        "--firmware",
        default="auto",
        choices=["auto", "default", "v111", "v112"],
        help="Nero firmware parser version.",
    )
    parser.add_argument(
        "--arm-mode",
        default="none",
        choices=["none", "enable", "leader", "follower"],
        help="Optional arm command to send before recording.",
    )
    parser.add_argument(
        "--cleanup-arm",
        action="store_true",
        help="Try to restore follower mode and disable the arm at the end.",
    )
    parser.add_argument("--camera0", default="/dev/video0", help="First camera device.")
    parser.add_argument("--camera1", default="/dev/video2", help="Second camera device.")
    parser.add_argument(
        "--camera-prefix",
        default="cam",
        help="Folder names used for camera outputs.",
    )
    parser.add_argument(
        "--task",
        required=True,
        help="Task name, used for the output directory and metadata.",
    )
    parser.add_argument(
        "--instruction",
        default="",
        help="Natural language instruction to store with the episode.",
    )
    parser.add_argument(
        "--out",
        default="nero_vla_data",
        help="Output root directory.",
    )
    parser.add_argument(
        "--sample-hz",
        type=float,
        default=20.0,
        help="Telemetry sampling rate.",
    )
    parser.add_argument(
        "--start-on-enter",
        action="store_true",
        help="Wait for Enter before recording the episode.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional fixed duration in seconds. 0 means run until Ctrl+C.",
    )
    parser.add_argument(
        "--joint-source",
        default="auto",
        choices=["auto", "joint", "leader"],
        help="Which joint stream to record.",
    )
    parser.add_argument(
        "--success",
        action="store_true",
        help="Mark this episode as successful in the metadata.",
    )
    return parser.parse_args()


def now_ns() -> int:
    return time.time_ns()


def to_float_list(values: Any) -> list[float]:
    if values is None:
        return []
    return [float(v) for v in list(values)]


def get_firmware_mode(software_version: str) -> str:
    sw = (software_version or "").strip()
    if sw >= "1.12":
        return "v112"
    if sw >= "1.11":
        return "v111"
    return "default"


def resolve_firmware(args: argparse.Namespace) -> str:
    if args.firmware != "auto":
        return args.firmware

    probe_cfg = create_agx_arm_config(
        robot=ArmModel.NERO,
        firmeware_version=NeroFW.DEFAULT,
        interface=args.interface,
        channel=args.channel,
    )
    probe_robot = AgxArmFactory.create_arm(probe_cfg)
    probe_robot.connect()
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            firmware = probe_robot.get_firmware()
            if firmware is not None:
                sw = str(firmware.get("software_version", "")).strip()
                if sw:
                    detected = get_firmware_mode(sw)
                    print(f"Detected Nero software version {sw}, using parser {detected}.")
                    return detected
            time.sleep(0.2)
    finally:
        probe_robot.disconnect()

    raise RuntimeError(
        "Could not auto-detect Nero firmware. Re-run with --firmware default/v111/v112."
    )


class CameraStream:
    def __init__(self, source: str, name: str):
        self.source = source
        self.name = name
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame = None
        self._timestamp_ns = 0
        self._frame_index = -1

        self.cap = cv2.VideoCapture(self.source, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {name} from {source}")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            ts_ns = now_ns()
            if ok and frame is not None:
                with self._lock:
                    self._frame = frame
                    self._timestamp_ns = ts_ns
                    self._frame_index += 1
            else:
                time.sleep(0.005)

    def snapshot(self):
        with self._lock:
            if self._frame is None:
                return None, 0, -1
            return self._frame.copy(), self._timestamp_ns, self._frame_index

    def wait_until_ready(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            frame, ts_ns, frame_index = self.snapshot()
            if frame is not None and ts_ns > 0 and frame_index >= 0:
                return True
            time.sleep(0.02)
        return False

    def close(self) -> None:
        self._stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()


class VideoSink:
    def __init__(self, path: Path, fps: float):
        self.path = path
        self.fps = max(1.0, float(fps))
        self.writer: Optional[cv2.VideoWriter] = None

    def write(self, frame) -> None:
        if self.writer is None:
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(
                str(self.path), fourcc, self.fps, (width, height)
            )
            if not self.writer.isOpened():
                raise RuntimeError(f"Failed to open video writer: {self.path}")
        if frame.dtype != "uint8":
            frame = frame.clip(0, 255).astype("uint8")
        self.writer.write(frame)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()


@dataclass
class SampleRecord:
    sample_index: int
    wall_time_ns: int
    robot_time_ns: int
    ctrl_mode: Optional[int]
    arm_status: Optional[int]
    mode_feedback: Optional[int]
    teach_status: Optional[int]
    motion_status: Optional[int]
    joint_angles: list[float]
    leader_joint_angles: list[float]
    flange_pose: list[float]
    camera_ts_ns: dict[str, int]
    camera_frame_index: dict[str, int]
    action_next_joint_angles: list[float]
    action_joint_delta: list[float]


def build_robot(args: argparse.Namespace, firmware_key: str):
    cfg = create_agx_arm_config(
        robot=ArmModel.NERO,
        firmeware_version=FW_MAP[firmware_key],
        interface=args.interface,
        channel=args.channel,
    )
    robot = AgxArmFactory.create_arm(cfg)
    robot.connect()
    return robot


def choose_joint_source(
    robot,
    joint_source: str,
    joint_msg: Any = None,
    leader_joint_msg: Any = None,
):
    if joint_source == "joint":
        return to_float_list(joint_msg.msg) if joint_msg is not None else []
    if joint_source == "leader":
        return to_float_list(leader_joint_msg.msg) if leader_joint_msg is not None else []
    if leader_joint_msg is not None:
        return to_float_list(leader_joint_msg.msg)
    return to_float_list(joint_msg.msg) if joint_msg is not None else []


def maybe_get_status_field(status_obj: Any, field: str) -> Optional[int]:
    if status_obj is None:
        return None
    value = getattr(status_obj.msg, field, None)
    if value is None:
        return None
    try:
        return int(value)
    except Exception:
        return None


def make_episode_dir(root: Path, task: str) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe_task = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in task)
    episode_dir = root / safe_task / f"episode_{stamp}"
    episode_dir.mkdir(parents=True, exist_ok=False)
    return episode_dir


def diff_vectors(curr: list[float], prev: list[float]) -> list[float]:
    if not curr or not prev or len(curr) != len(prev):
        return []
    return [float(c - p) for c, p in zip(curr, prev)]


def derive_next_actions(records: list[dict[str, Any]]) -> None:
    for index, record in enumerate(records):
        next_joint = (
            records[index + 1]["joint_angles"]
            if index + 1 < len(records)
            else record["joint_angles"]
        )
        record["action_next_joint_angles"] = list(next_joint)
        record["action_joint_delta"] = diff_vectors(next_joint, record["joint_angles"])


def main() -> int:
    args = parse_args()
    firmware_key = resolve_firmware(args)

    episode_dir = make_episode_dir(Path(args.out), args.task)
    print(f"Recording to: {episode_dir}")

    robot = build_robot(args, firmware_key)
    cam0 = CameraStream(args.camera0, f"{args.camera_prefix}0")
    cam1 = CameraStream(args.camera1, f"{args.camera_prefix}1")
    if not cam0.wait_until_ready():
        raise RuntimeError(f"Camera {args.camera0} did not produce frames in time.")
    if not cam1.wait_until_ready():
        raise RuntimeError(f"Camera {args.camera1} did not produce frames in time.")

    writer0 = VideoSink(episode_dir / f"{args.camera_prefix}0.mp4", args.sample_hz)
    writer1 = VideoSink(episode_dir / f"{args.camera_prefix}1.mp4", args.sample_hz)
    telemetry_path = episode_dir / "telemetry.jsonl"
    meta_path = episode_dir / "episode_meta.json"
    events_path = episode_dir / "events.jsonl"
    summary_path = episode_dir / "episode_summary.json"

    stop_flag = threading.Event()

    def handle_sigint(signum, frame):  # noqa: ARG001
        stop_flag.set()

    old_handler = signal.signal(signal.SIGINT, handle_sigint)
    events_file = events_path.open("w", encoding="utf-8")
    telemetry_records: list[dict[str, Any]] = []

    def log_event(name: str, payload: dict[str, Any] | None = None) -> None:
        record = {"event": name, "wall_time_ns": now_ns(), "payload": payload or {}}
        events_file.write(json.dumps(record, ensure_ascii=True) + "\n")
        events_file.flush()

    try:
        if args.arm_mode != "none":
            print(f"Sending arm mode command: {args.arm_mode}")
            if args.arm_mode in {"enable", "leader", "follower"}:
                while not robot.enable():
                    time.sleep(0.05)
                log_event("arm_enabled")
            if args.arm_mode == "leader":
                robot.set_leader_mode()
                log_event("arm_leader_mode")
            elif args.arm_mode == "follower":
                robot.set_follower_mode()
                log_event("arm_follower_mode")

        if args.start_on_enter:
            input("Press Enter to start recording...")

        log_event(
            "record_start",
            {
                "task": args.task,
                "instruction": args.instruction,
                "firmware": firmware_key,
                "arm_mode": args.arm_mode,
            },
        )

        sample_index = 0
        interval = 1.0 / max(args.sample_hz, 0.1)
        deadline = None if args.duration <= 0 else time.monotonic() + args.duration

        while not stop_flag.is_set():
            if deadline is not None and time.monotonic() >= deadline:
                break

            robot_time_ns = now_ns()
            status = robot.get_arm_status()
            joint_msg = robot.get_joint_angles()
            leader_joint_msg = robot.get_leader_joint_angles()
            joint_angles = choose_joint_source(
                robot,
                args.joint_source,
                joint_msg=joint_msg,
                leader_joint_msg=leader_joint_msg,
            )
            leader_joint_angles = (
                to_float_list(leader_joint_msg.msg) if leader_joint_msg is not None else []
            )
            flange_pose = robot.get_flange_pose()

            frame0, cam0_ts, cam0_idx = cam0.snapshot()
            frame1, cam1_ts, cam1_idx = cam1.snapshot()

            if frame0 is not None:
                writer0.write(frame0)
            if frame1 is not None:
                writer1.write(frame1)

            record = SampleRecord(
                sample_index=sample_index,
                wall_time_ns=now_ns(),
                robot_time_ns=robot_time_ns,
                ctrl_mode=maybe_get_status_field(status, "ctrl_mode"),
                arm_status=maybe_get_status_field(status, "arm_status"),
                mode_feedback=maybe_get_status_field(status, "mode_feedback"),
                teach_status=maybe_get_status_field(status, "teach_status"),
                motion_status=maybe_get_status_field(status, "motion_status"),
                joint_angles=joint_angles,
                leader_joint_angles=leader_joint_angles,
                flange_pose=to_float_list(flange_pose.msg) if flange_pose is not None else [],
                camera_ts_ns={"cam0": cam0_ts, "cam1": cam1_ts},
                camera_frame_index={"cam0": cam0_idx, "cam1": cam1_idx},
                action_next_joint_angles=[],
                action_joint_delta=[],
            )
            telemetry_records.append(asdict(record))
            sample_index += 1
            time.sleep(interval)

        log_event("record_stop", {"samples": sample_index})
        derive_next_actions(telemetry_records)
        with telemetry_path.open("w", encoding="utf-8") as telemetry_file:
            for record in telemetry_records:
                telemetry_file.write(json.dumps(record, ensure_ascii=True) + "\n")

        meta = {
            "task": args.task,
            "instruction": args.instruction,
            "firmware": firmware_key,
            "arm_mode": args.arm_mode,
            "camera0": args.camera0,
            "camera1": args.camera1,
            "channel": args.channel,
            "interface": args.interface,
            "sample_hz": args.sample_hz,
            "sample_count": sample_index,
            "success": args.success,
            "created_at_ns": now_ns(),
            "output_dir": str(episode_dir),
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=True), encoding="utf-8")

        summary = {
            "task": args.task,
            "instruction": args.instruction,
            "sample_count": sample_index,
            "success": args.success,
            "camera_ready": True,
            "first_joint_angles": telemetry_records[0]["joint_angles"] if telemetry_records else [],
            "last_joint_angles": telemetry_records[-1]["joint_angles"] if telemetry_records else [],
            "teach_status_seen": sorted(
                {
                    record["teach_status"]
                    for record in telemetry_records
                    if record["teach_status"] is not None
                }
            ),
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
        print(f"Saved {sample_index} samples.")

        if args.cleanup_arm and args.arm_mode != "none":
            if args.arm_mode == "leader":
                try:
                    robot.set_follower_mode()
                except Exception:
                    pass
            try:
                while not robot.disable():
                    time.sleep(0.05)
            except Exception:
                pass

    finally:
        events_file.close()
        cam0.close()
        cam1.close()
        writer0.close()
        writer1.close()
        robot.disconnect()
        signal.signal(signal.SIGINT, old_handler)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
