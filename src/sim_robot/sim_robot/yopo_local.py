"""Run the pretrained YOPO policy and fit short trajectories for the Office drone."""

from math import radians, tan
from pathlib import Path
import sys

import cv2
import numpy as np


IMAGE_WIDTH, IMAGE_HEIGHT = 160, 96
TRAIN_SPEED = 6.0
PLANNING_SPEED = 1.85
HORIZON = 1.65
SAMPLE_TIMES = np.linspace(0.0, HORIZON, 11)
FIT_END_STATE = np.linalg.inv(np.array([
    [HORIZON**3, HORIZON**4, HORIZON**5],
    [3 * HORIZON**2, 4 * HORIZON**3, 5 * HORIZON**4],
    [6 * HORIZON, 12 * HORIZON**2, 20 * HORIZON**3],
]))


class YopoLocalPlanner:
    def __init__(self, model):
        try:
            import onnxruntime as ort
        except ModuleNotFoundError:
            sys.path.append(str(Path(model).parent.parent / 'deps' / 'yolo_runtime'))
            import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.session = ort.InferenceSession(model, sess_options=options,
                                            providers=['CPUExecutionProvider'])
        self.calibration = None

    def depth_input(self, depth, intrinsics):
        # The gate detector supplies the image sampled every second pixel.
        # Reproject it onto YOPO's 90° x 60° training camera. Unseen borders
        # and near-clipped rays are treated conservatively as close returns.
        if intrinsics != self.calibration:
            fx, fy, cx, cy = intrinsics
            u = (2 * (np.arange(IMAGE_WIDTH) + 0.5) / IMAGE_WIDTH - 1) * tan(radians(45))
            v = (2 * (np.arange(IMAGE_HEIGHT) + 0.5) / IMAGE_HEIGHT - 1) * tan(radians(30))
            columns, rows = np.meshgrid((cx + fx * u) / 2, (cy + fy * v) / 2)
            self.pixel_map = (columns.astype(np.float32), rows.astype(np.float32))
            self.calibration = intrinsics
        sampled = cv2.remap(depth.astype(np.float32, copy=False), *self.pixel_map,
                            cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.15)
        sampled = np.nan_to_num(sampled, nan=0.15, neginf=0.15, posinf=20.0)
        normalized = np.rint(np.clip(sampled, 0.15, 20.0) * (255 / 20)) / 255
        return normalized[np.newaxis, np.newaxis, :, :]

    def candidates(self, depth, intrinsics, rotation, goal, velocity, acceleration, altitude, yaw):
        local_goal = rotation.T @ goal
        distance = np.linalg.norm(local_goal)
        if local_goal[0] < 0.28 or distance < 0.30:
            return

        motion = np.concatenate((np.clip(rotation.T @ velocity / PLANNING_SPEED, -1, 1),
                                 np.clip(rotation.T @ acceleration / 1.5, -1, 1),
                                 local_goal / max(distance, 10.0)))
        end_states, costs = self.session.run(None, {
            'depth': self.depth_input(depth, intrinsics),
            'motion': motion.astype(np.float32)[np.newaxis, :],
        })
        # Each row contains YOPO's camera-axis end position, velocity and acceleration.
        states = end_states[0].reshape(-1, 3, 3) @ rotation.T
        position, end_velocity, end_acceleration = states.transpose(1, 0, 2)
        lengths = np.linalg.norm(position, axis=1)
        scale = np.minimum(1.0, min(distance, 1.88) / np.maximum(lengths, 0.01))
        position = position * scale[:, None]
        position[:, 2] = np.clip(position[:, 2], max(0.48 - altitude, goal[2] - 0.16),
                                 min(1.12 - altitude, goal[2] + 0.16))
        end_velocity = end_velocity * (PLANNING_SPEED / TRAIN_SPEED)
        end_acceleration = end_acceleration * (PLANNING_SPEED / TRAIN_SPEED)**2

        # Use the network cost together with progress along the A* lookahead.
        progress = position @ (goal / distance)
        miss = np.linalg.norm(position - goal, axis=1)
        scores = costs[0] + 1.4 * miss
        for index in np.argsort(scores):
            if not np.isfinite(scores[index]) or progress[index] < 0.20:
                continue
            terms = np.stack((position[index] - velocity * HORIZON - acceleration * HORIZON**2 / 2,
                              end_velocity[index] - velocity - acceleration * HORIZON,
                              end_acceleration[index] - acceleration))
            high_order = FIT_END_STATE @ terms
            elapsed = SAMPLE_TIMES[:, None]
            xyz = (velocity * elapsed + acceleration * elapsed**2 / 2
                   + np.concatenate((elapsed**3, elapsed**4, elapsed**5), axis=1) @ high_order)
            speed = (velocity + acceleration * elapsed
                     + np.concatenate((3 * elapsed**2, 4 * elapsed**3, 5 * elapsed**4), axis=1) @ high_order)
            if (np.max(np.linalg.norm(speed[:, :2], axis=1)) > PLANNING_SPEED + 0.15
                    or np.min(xyz[:, 2] + altitude) < 0.43 or np.max(xyz[:, 2] + altitude) > 1.17):
                continue
            # Convert a short trajectory prefix to the simulated velocity controller's yaw frame.
            desired = speed[3].copy()
            desired[:2] *= min(1.0, PLANNING_SPEED / max(0.01, np.linalg.norm(desired[:2])))
            x, y, z = desired
            forward, left = x * np.cos(yaw) + y * np.sin(yaw), -x * np.sin(yaw) + y * np.cos(yaw)
            if forward >= 0.08 and abs(left) <= 0.50:
                yield (float(forward), float(left), float(np.clip(z, -0.35, 0.45))), xyz
