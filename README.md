# Nero_Datacollecting

Minimal local recorder for AgileX Nero teleoperation data.

## What it does

- Connects to Nero over `pyAgxArm`
- Records joint/state feedback
- Records two camera streams
- Saves one episode as raw files for later conversion
- Derives `action_next_joint_angles` and `action_joint_delta` from the recorded trajectory
- Converts raw replay episodes into a local `LeRobotDataset`

## Default safe mode

The script does **not** send arm control commands unless you ask it to.

## Run

```bash
PYTHONPATH=/home/airmud610-robotarm/projects/pyAgxArm \
/home/airmud610-robotarm/miniforge3/envs/lerobot/bin/python \
/home/airmud610-robotarm/projects/nero_vla_station/record_nero_episode.py \
  --task pick_and_place \
  --instruction "Pick the object and place it into the box" \
  --channel can0 \
  --camera0 /dev/video0 \
  --camera1 /dev/video2 \
  --start-on-enter
```

## Optional arm control

To let the script enable the arm and enter leader drag mode:

```bash
PYTHONPATH=/home/airmud610-robotarm/projects/pyAgxArm \
/home/airmud610-robotarm/miniforge3/envs/lerobot/bin/python \
/home/airmud610-robotarm/projects/nero_vla_station/record_nero_episode.py \
  --task pick_and_place \
  --instruction "Pick the object and place it into the box" \
  --channel can0 \
  --camera0 /dev/video0 \
  --camera1 /dev/video2 \
  --arm-mode leader \
  --cleanup-arm \
  --start-on-enter
```

## Recommended capture order

1. Run the script first.
2. Wait until it prints the episode directory and reaches the `Press Enter to start recording...` prompt.
3. In passive mode, use the Nero web UI to prepare the replay trajectory.
4. Press Enter in the terminal.
5. Immediately click replay in the web UI.
6. Wait for replay to finish.
7. Leave about 1 extra second, then press `Ctrl+C` in the terminal.

## Output

```text
nero_vla_data/
  pick_and_place/
    episode_YYYYMMDD_HHMMSS/
      cam0.mp4
      cam1.mp4
      telemetry.jsonl
      events.jsonl
      episode_meta.json
      episode_summary.json
```

## Convert to LeRobot

Convert one task folder of raw episodes into a local LeRobot dataset:

```bash
PYTHONPATH=/home/airmud610-robotarm/projects/lerobot \
/home/airmud610-robotarm/miniforge3/envs/lerobot/bin/python \
/home/airmud610-robotarm/projects/nero_vla_station/convert_nero_to_lerobot.py \
  --raw-root /home/airmud610-robotarm/nero_vla_data/pick_and_place_replay \
  --repo-id local/nero_pick_place \
  --out /home/airmud610-robotarm/projects/lerobot_datasets/nero_pick_place
```

What the converter does:

- Reads `telemetry.jsonl` plus the two raw mp4 files
- Uses `action_joint_delta` to trim the idle prefix and suffix
- Stores `observation.images.cam0`, `observation.images.cam1`, `observation.state`, and `action`
- Treats `action` as the next joint position target after trimming
- Preserves raw status and nanosecond timestamps as extra debug features

## Recommended workflow

1. Record replay episodes with `record_nero_episode.py`.
2. Keep using the Nero web UI for `Enable`, trajectory record, and replay.
3. Record the replay phase, not the hand-drag phase.
4. Convert a batch of raw episodes into one local LeRobot dataset.
5. Inspect the converted dataset before starting training.

## Notes

- For replay collection, press Enter first, then immediately click replay in the web UI.
- The converter writes a local dataset and does not push anything to Hugging Face.
- If later episodes belong to the same task and use the same schema, you can run the converter again to append them.
