#!/usr/bin/env python3
"""Convert raw Nero replay episodes into a local LeRobot dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset


JOINT_AXES = [f"joint_{i}" for i in range(7)]
EE_AXES = ["x", "y", "z", "roll", "pitch", "yaw"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Nero raw episodes to a local LeRobot dataset.")
    parser.add_argument(
        "--raw-root",
        required=True,
        help="Directory containing episode_* folders, for example a task folder under nero_vla_data.",
    )
    parser.add_argument(
        "--episode-dir",
        action="append",
        default=[],
        help="Optional explicit episode directory. Can be passed multiple times.",
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Local dataset repo id, for example local/nero_pick_place.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory for the local LeRobot dataset.",
    )
    parser.add_argument(
        "--trim-idle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Trim the idle prefix/suffix using joint delta magnitude.",
    )
    parser.add_argument(
        "--trim-threshold",
        type=float,
        default=1e-4,
        help="L1 threshold on action_joint_delta to detect motion.",
    )
    parser.add_argument(
        "--trim-padding-frames",
        type=int,
        default=5,
        help="Extra frames to keep before and after detected motion.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=0,
        help="Optional cap on the number of episodes to convert. 0 means all.",
    )
    parser.add_argument(
        "--vcodec",
        default="h264",
        choices=["h264", "hevc", "libsvtav1"],
        help="Video codec used by the output LeRobot dataset.",
    )
    parser.add_argument(
        "--image-writer-threads",
        type=int,
        default=4,
        help="Async image writer threads for temporary frame dumps.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def find_episode_dirs(args: argparse.Namespace) -> list[Path]:
    explicit = [Path(p).expanduser().resolve() for p in args.episode_dir]
    if explicit:
        episode_dirs = explicit
    else:
        raw_root = Path(args.raw_root).expanduser().resolve()
        episode_dirs = sorted(p for p in raw_root.glob("episode_*") if p.is_dir())

    if args.max_episodes > 0:
        episode_dirs = episode_dirs[: args.max_episodes]

    if not episode_dirs:
        raise FileNotFoundError("No episode directories found to convert.")

    return episode_dirs


def get_frame_shape(video_path: Path) -> tuple[int, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read first frame from: {video_path}")
        height, width = frame.shape[:2]
        return height, width, 3
    finally:
        cap.release()


def build_features(cam0_shape: tuple[int, int, int], cam1_shape: tuple[int, int, int]) -> dict[str, dict]:
    return {
        "observation.state": {
            "dtype": "float32",
            "shape": (7,),
            "names": {"axes": JOINT_AXES},
        },
        "observation.state.joint_position": {
            "dtype": "float32",
            "shape": (7,),
            "names": {"axes": JOINT_AXES},
        },
        "observation.state.ee_pose": {
            "dtype": "float32",
            "shape": (6,),
            "names": {"axes": EE_AXES},
        },
        "observation.images.cam0": {
            "dtype": "video",
            "shape": cam0_shape,
            "names": ["height", "width", "channels"],
        },
        "observation.images.cam1": {
            "dtype": "video",
            "shape": cam1_shape,
            "names": ["height", "width", "channels"],
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names": {"axes": JOINT_AXES},
        },
        "action.joint_position": {
            "dtype": "float32",
            "shape": (7,),
            "names": {"axes": JOINT_AXES},
        },
        "action.joint_delta": {
            "dtype": "float32",
            "shape": (7,),
            "names": {"axes": JOINT_AXES},
        },
        "language_instruction": {
            "dtype": "string",
            "shape": (1,),
            "names": None,
        },
        "success": {
            "dtype": "bool",
            "shape": (1,),
            "names": None,
        },
        "is_first": {
            "dtype": "bool",
            "shape": (1,),
            "names": None,
        },
        "is_last": {
            "dtype": "bool",
            "shape": (1,),
            "names": None,
        },
        "is_terminal": {
            "dtype": "bool",
            "shape": (1,),
            "names": None,
        },
        "robot.ctrl_mode": {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        },
        "robot.arm_status": {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        },
        "robot.mode_feedback": {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        },
        "robot.teach_status": {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        },
        "robot.motion_status": {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        },
        "timestamp.raw_wall_ns": {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        },
        "timestamp.raw_robot_ns": {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        },
        "camera.cam0_frame_index": {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        },
        "camera.cam1_frame_index": {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        },
    }


def status_scalar(value: object) -> np.ndarray:
    if value is None:
        return np.array([-1], dtype=np.int64)
    return np.array([int(value)], dtype=np.int64)


def bool_scalar(value: bool) -> np.ndarray:
    return np.array([bool(value)], dtype=np.bool_)


def int_scalar(value: int) -> np.ndarray:
    return np.array([int(value)], dtype=np.int64)


def float_vector(values: list[float], expected_len: int, name: str, episode_dir: Path, idx: int) -> np.ndarray:
    if len(values) != expected_len:
        raise ValueError(
            f"{episode_dir.name} sample {idx} has {name} length {len(values)} but expected {expected_len}."
        )
    return np.asarray(values, dtype=np.float32)


def detect_trim_span(
    telemetry: list[dict],
    trim_idle: bool,
    trim_threshold: float,
    trim_padding_frames: int,
) -> tuple[int, int]:
    if not trim_idle:
        return 0, len(telemetry) - 1

    motion_indices = []
    for idx, record in enumerate(telemetry):
        delta = record.get("action_joint_delta") or []
        magnitude = float(sum(abs(v) for v in delta))
        if magnitude > trim_threshold:
            motion_indices.append(idx)

    if not motion_indices:
        return 0, len(telemetry) - 1

    start = max(0, motion_indices[0] - trim_padding_frames)
    end = min(len(telemetry) - 1, motion_indices[-1] + trim_padding_frames)
    return start, end


def collect_selected_indices(
    telemetry: list[dict],
    start_idx: int,
    end_idx: int,
) -> list[int]:
    selected = []
    for idx in range(start_idx, end_idx + 1):
        record = telemetry[idx]
        if len(record.get("joint_angles") or []) != 7:
            continue
        if len(record.get("flange_pose") or []) != 6:
            continue
        selected.append(idx)

    if len(selected) < 2:
        raise ValueError("Need at least 2 valid frames after trimming/filtering.")

    return selected


def read_selected_frames(video_path: Path, selected_indices: list[int]) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frames: list[np.ndarray] = []
    selected_cursor = 0
    frame_index = 0
    last_needed = selected_indices[-1]

    try:
        while frame_index <= last_needed:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if frame_index == selected_indices[selected_cursor]:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(rgb)
                selected_cursor += 1
                if selected_cursor >= len(selected_indices):
                    break

            frame_index += 1
    finally:
        cap.release()

    if len(frames) != len(selected_indices):
        raise RuntimeError(
            f"Video {video_path} yielded {len(frames)} selected frames, expected {len(selected_indices)}."
        )

    return frames


def infer_dataset_fps(episode_dirs: list[Path]) -> int:
    sample_hz_values = []
    for episode_dir in episode_dirs:
        meta = load_json(episode_dir / "episode_meta.json")
        sample_hz_values.append(float(meta["sample_hz"]))

    fps = int(round(sample_hz_values[0]))
    for sample_hz in sample_hz_values:
        if abs(sample_hz - fps) > 1e-3:
            raise ValueError(
                f"Episode sampling rates do not match a single integer fps: {sample_hz_values}"
            )
    return fps


def create_or_open_dataset(
    repo_id: str,
    out_dir: Path,
    fps: int,
    cam0_shape: tuple[int, int, int],
    cam1_shape: tuple[int, int, int],
    vcodec: str,
    image_writer_threads: int,
) -> LeRobotDataset:
    if (out_dir / "meta" / "info.json").exists():
        print(f"Appending to existing LeRobot dataset: {out_dir}")
        return LeRobotDataset(repo_id=repo_id, root=out_dir, vcodec=vcodec)

    print(f"Creating new LeRobot dataset: {out_dir}")
    return LeRobotDataset.create(
        repo_id=repo_id,
        root=out_dir,
        fps=fps,
        features=build_features(cam0_shape, cam1_shape),
        robot_type="AgileX Nero",
        use_videos=True,
        image_writer_threads=image_writer_threads,
        vcodec=vcodec,
    )


def convert_episode(dataset: LeRobotDataset, episode_dir: Path, fps: int, args: argparse.Namespace) -> None:
    telemetry = load_jsonl(episode_dir / "telemetry.jsonl")
    meta = load_json(episode_dir / "episode_meta.json")
    task = meta.get("instruction") or meta.get("task") or episode_dir.parent.name

    start_idx, end_idx = detect_trim_span(
        telemetry,
        trim_idle=args.trim_idle,
        trim_threshold=args.trim_threshold,
        trim_padding_frames=args.trim_padding_frames,
    )
    selected_indices = collect_selected_indices(telemetry, start_idx, end_idx)

    cam0_frames = read_selected_frames(episode_dir / "cam0.mp4", selected_indices)
    cam1_frames = read_selected_frames(episode_dir / "cam1.mp4", selected_indices)

    print(
        f"Converting {episode_dir.name}: raw={len(telemetry)} "
        f"kept={len(selected_indices)} trim=[{start_idx}, {end_idx}]"
    )

    success_value = bool(meta.get("success", False))

    trimmed_joint_positions = [
        float_vector(
            telemetry[raw_idx]["joint_angles"],
            expected_len=7,
            name="joint_angles",
            episode_dir=episode_dir,
            idx=raw_idx,
        )
        for raw_idx in selected_indices
    ]
    trimmed_ee_pose = [
        float_vector(
            telemetry[raw_idx]["flange_pose"],
            expected_len=6,
            name="flange_pose",
            episode_dir=episode_dir,
            idx=raw_idx,
        )
        for raw_idx in selected_indices
    ]

    action_positions = []
    action_deltas = []
    for idx in range(len(selected_indices)):
        curr = trimmed_joint_positions[idx]
        if idx + 1 < len(selected_indices):
            nxt = trimmed_joint_positions[idx + 1]
        else:
            nxt = curr
        action_positions.append(nxt.astype(np.float32, copy=True))
        action_deltas.append((nxt - curr).astype(np.float32, copy=True))

    for local_idx, raw_idx in enumerate(selected_indices):
        record = telemetry[raw_idx]
        frame = {
            "task": task,
            "observation.state": trimmed_joint_positions[local_idx],
            "observation.state.joint_position": trimmed_joint_positions[local_idx],
            "observation.state.ee_pose": trimmed_ee_pose[local_idx],
            "observation.images.cam0": cam0_frames[local_idx],
            "observation.images.cam1": cam1_frames[local_idx],
            "action": action_positions[local_idx],
            "action.joint_position": action_positions[local_idx],
            "action.joint_delta": action_deltas[local_idx],
            "language_instruction": task,
            "success": bool_scalar(success_value),
            "is_first": bool_scalar(local_idx == 0),
            "is_last": bool_scalar(local_idx == len(selected_indices) - 1),
            "is_terminal": bool_scalar(local_idx == len(selected_indices) - 1 and success_value),
            "robot.ctrl_mode": status_scalar(record.get("ctrl_mode")),
            "robot.arm_status": status_scalar(record.get("arm_status")),
            "robot.mode_feedback": status_scalar(record.get("mode_feedback")),
            "robot.teach_status": status_scalar(record.get("teach_status")),
            "robot.motion_status": status_scalar(record.get("motion_status")),
            "timestamp.raw_wall_ns": int_scalar(int(record.get("wall_time_ns", 0))),
            "timestamp.raw_robot_ns": int_scalar(int(record.get("robot_time_ns", 0))),
            "camera.cam0_frame_index": int_scalar(int(record.get("camera_frame_index", {}).get("cam0", -1))),
            "camera.cam1_frame_index": int_scalar(int(record.get("camera_frame_index", {}).get("cam1", -1))),
        }
        dataset.add_frame(frame)

    dataset.save_episode()


def main() -> int:
    args = parse_args()
    episode_dirs = find_episode_dirs(args)
    fps = infer_dataset_fps(episode_dirs)

    first_episode = episode_dirs[0]
    cam0_shape = get_frame_shape(first_episode / "cam0.mp4")
    cam1_shape = get_frame_shape(first_episode / "cam1.mp4")

    out_dir = Path(args.out).expanduser().resolve()
    dataset = create_or_open_dataset(
        repo_id=args.repo_id,
        out_dir=out_dir,
        fps=fps,
        cam0_shape=cam0_shape,
        cam1_shape=cam1_shape,
        vcodec=args.vcodec,
        image_writer_threads=args.image_writer_threads,
    )

    try:
        for episode_dir in episode_dirs:
            convert_episode(dataset, episode_dir, fps=fps, args=args)
    finally:
        dataset.finalize()

    print(
        f"Done. Local LeRobot dataset saved to {out_dir} "
        f"with repo_id={args.repo_id} at {fps} FPS."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
