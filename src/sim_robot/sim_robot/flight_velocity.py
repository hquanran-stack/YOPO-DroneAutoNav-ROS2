"""Apply Nav2 horizontal motion and follow the observed target altitude."""

from collections import deque
from copy import deepcopy
from math import atan2, cos, hypot, isfinite, sin, tau

import cv2
from geometry_msgs.msg import Point, PointStamped, PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Bool, ColorRGBA, String
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker

from .cloud_adapter import OUT_DTYPE
from .gate_clearance import ABOVE_BODY, BELOW_BODY, BRAKE_ACCELERATION, HALF_WIDTH, GateClearance
from .sensor_mounts import mounts
from .target_clearance import MEASUREMENT_MARGIN, MIN_CENTER_DISTANCE, allowed_closing_speed
from .target_prediction import TargetPrediction


NAVIGATION_YAW_LIMIT = 1.80


def limit(value, low, high):
    return max(low, min(high, value))


class FlightVelocity(Node):
    def __init__(self):
        super().__init__('office_flight_velocity')
        self.height = self.declare_parameter('hover_height', 0.70).value
        self.hover_height = self.height
        self.follow_z = self.declare_parameter('follow_z', False).value
        self.position = None
        self.navigation = None
        self.targets = deque(maxlen=6)
        self.below_targets = deque(maxlen=4)
        self.target_motion = TargetPrediction()
        self.landing_site = None
        self.prediction = None
        self.horizontal_speed = 0.0
        self.previous_command = None
        self.tf = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf, self)
        cv2.setNumThreads(1)
        sensor_offsets = mounts('drone')
        self.clearance = GateClearance(sensor_offsets['camera_link'])
        self.lidar_offset = sensor_offsets['lidar_link']
        self.side_scan = None
        self.images = deque(maxlen=5)
        self.last_gate_scan = None
        self.gate_candidate = None
        self.gate_observation = None
        self.passage = None
        self.gate_center_recovery = False
        self.gate_lane = 0.0
        self.gate_exit_at = None
        self.status = None
        self.mission_state = ''
        self.return_goal = None
        self.search_goal = None
        self.navigation_path = None
        self.search_progress = None
        self.search_backoff_until = None
        yopo_model = self.declare_parameter('yopo_model', '').value
        self.yopo = None
        if yopo_model:
            from sim_robot.yopo_local import YopoLocalPlanner
            self.yopo = YopoLocalPlanner(yopo_model)
            self.yopo_path = self.create_publisher(Path, '/office_demo/yopo_path', 1)
            self.get_logger().info(f'YOPO local planner loaded from {yopo_model}')
        self.yopo_odometry = None
        self.yopo_checked = None
        self.yopo_command = None
        self.yopo_path_visible = False
        self.takeoff_marked = False
        gate_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_publisher = self.create_publisher(String, '/office_demo/gate_status', gate_qos)
        self.gate_active_publisher = self.create_publisher(Bool, '/office_demo/gate_active', gate_qos)
        self.takeoff_marker = self.create_publisher(Marker, '/office_demo/takeoff_marker', gate_qos)
        self.publisher = self.create_publisher(Twist, '/office_tracker_drone/cmd_vel', 1)
        self.create_subscription(PointStamped, '/office_demo/target_relative', self.observe_target, 5)
        if self.follow_z:
            self.create_subscription(PointStamped, '/office_demo/target_below', self.observe_below_target, 5)
        self.create_subscription(PointStamped, '/office_demo/target_prediction', self.observe_prediction, 5)
        self.create_subscription(String, '/office_demo/mission_state', self.update_mission_state, gate_qos)
        self.create_subscription(PoseStamped, '/office_demo/return_goal', self.update_return_goal, gate_qos)
        self.create_subscription(PoseStamped, '/office_demo/search_goal', self.update_search_goal, 5)
        self.create_subscription(Odometry, '/wheel_odom', self.update_position, qos_profile_sensor_data)
        lidar_qos = QoSProfile(depth=1) if self.yopo else qos_profile_sensor_data
        self.create_subscription(PointCloud2, '/points_fastlio', self.observe_side_scan, lidar_qos)
        self.create_subscription(Twist, '/cmd_vel', self.update_navigation, 1)
        self.create_subscription(Path, '/plan', self.update_path, 5)
        camera_qos = QoSProfile(depth=5) if self.yopo else qos_profile_sensor_data
        self.create_subscription(CameraInfo, '/camera/camera_info', self.clearance.calibrate, camera_qos)
        self.create_subscription(Image, '/camera/depth_image', self.clearance.update_depth, camera_qos)
        self.create_subscription(Image, '/camera/image', self.observe_image, camera_qos)
        self.create_timer(0.05, self.command_flight)

    def update_position(self, message):
        position = message.pose.pose.position
        altitude = position.z
        if isfinite(altitude):
            self.position = (Time.from_msg(message.header.stamp), message.pose.pose)
            if (not self.takeoff_marked and message.header.frame_id == 'odom'
                    and isfinite(position.x) and isfinite(position.y)):
                self.mark_takeoff(position)
            velocity = message.twist.twist.linear
            self.horizontal_speed = hypot(velocity.x, velocity.y)
            if self.yopo is not None:
                stamp, pose = self.position
                point = np.array((pose.position.x, pose.position.y, pose.position.z))
                speed = np.zeros(3)
                acceleration = np.zeros(3)
                if self.yopo_odometry is not None:
                    previous_stamp, previous_point, previous_speed, previous_accel = self.yopo_odometry
                    dt = (stamp - previous_stamp).nanoseconds * 1e-9
                    if 0.005 <= dt <= 0.20:
                        speed = 0.65 * previous_speed + 0.35 * (point - previous_point) / dt
                        change = np.clip((speed - previous_speed) / dt, -1.5, 1.5)
                        acceleration = 0.75 * previous_accel + 0.25 * change
                self.yopo_odometry = (stamp, point, speed, acceleration)

    def mark_takeoff(self, position):
        marker = Marker(ns='office_takeoff', type=Marker.LINE_LIST)
        marker.header.frame_id = 'odom'
        marker.pose.position = Point(x=position.x, y=position.y, z=0.045)
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.055
        marker.color.a = 1.0
        blue = ColorRGBA(r=0.25, g=0.60, b=1.0, a=1.0)
        white = ColorRGBA(r=0.94, g=0.97, b=1.0, a=1.0)
        for edge in range(36):
            for vertex in (edge, edge + 1):
                angle = tau * vertex / 36
                marker.points.append(Point(x=0.62 * cos(angle), y=0.62 * sin(angle)))
                marker.colors.append(blue)
        for x, y in ((-0.16, -0.22), (-0.16, 0.22), (0.16, -0.22),
                     (0.16, 0.22), (-0.16, 0.0), (0.16, 0.0)):
            marker.points.append(Point(x=x, y=y))
            marker.colors.append(white)
        self.takeoff_marker.publish(marker)
        self.takeoff_marked = True

    def update_navigation(self, message):
        if isfinite(message.linear.x) and isfinite(message.angular.z):
            self.navigation = (self.get_clock().now(), message)

    def update_path(self, message):
        if message.header.frame_id == 'odom':
            self.navigation_path = (self.get_clock().now(), message)

    def observe_target(self, message):
        if message.header.frame_id == 'base_link' and all(isfinite(v) for v in (
                message.point.x, message.point.y, message.point.z)):
            self.targets.append(message)

    def observe_below_target(self, message):
        if message.header.frame_id == 'base_link' and all(isfinite(v) for v in (
                message.point.x, message.point.y, message.point.z)):
            self.below_targets.append(message)

    def observe_prediction(self, message):
        if message.header.frame_id == 'odom':
            self.prediction = message

    def update_mission_state(self, message):
        self.mission_state = message.data

    def update_return_goal(self, message):
        if message.header.frame_id == 'odom':
            self.return_goal = message

    def update_search_goal(self, message):
        if message.header.frame_id == 'odom':
            self.search_goal = message

    def observe_image(self, message):
        if message.encoding in ('rgb8', 'bgr8'):
            self.images.append(message)

    def observed_position(self, now, observations):
        for target in reversed(observations):
            stamp = Time.from_msg(target.header.stamp)
            if not 0 <= (now - stamp).nanoseconds <= 500_000_000:
                continue
            try:
                pose = self.tf.lookup_transform('odom', 'base_link', stamp)
            except TransformException:
                continue
            return stamp, do_transform_point(target, pose).point
        return None, None

    def keep_target_clearance(self, now, pose, observation_stamp, observation, cmd):
        position = np.array((pose.position.x, pose.position.y, pose.position.z))
        measured = []
        if observation is not None:
            self.target_motion.observe(observation_stamp.nanoseconds * 1e-9, observation)
            measured.append(np.array((observation.x, observation.y, observation.z)))
        _, below = self.observed_position(now, self.below_targets)
        if below is not None:
            measured.append(np.array((below.x, below.y, below.z)))
        estimate = self.target_motion.estimate(now.nanoseconds * 1e-9, lead=0.18)
        if estimate is not None:
            measured.append(estimate)
        site = self.landing_site
        if site is not None and pose.position.z - site.z >= 0.70:
            # Use the vertical clearance over a grounded target. The spherical
            # guard still applies to all other observations.
            measured = [sample for sample in measured if not (
                sample[2] <= 0.28 and hypot(sample[0] - site.x, sample[1] - site.y) <= 0.55)]
            if (hypot(site.x - position[0], site.y - position[1]) <= 1.12
                    and pose.position.z - site.z < 0.76):
                cmd.linear.z = max(0.0, cmd.linear.z)
        if not measured:
            return

        relative = min((sample - position for sample in measured), key=np.linalg.norm)
        distance = np.linalg.norm(relative)
        if distance > 2.7:
            return
        if distance < 0.01:
            cmd.linear.x = cmd.linear.y = cmd.linear.z = 0.0
            return
        rotation = self.clearance.rotation(pose.orientation)
        yaw = atan2(rotation[1, 0], rotation[0, 0])
        x, y, z = relative / distance
        direction = np.array((x * cos(yaw) + y * sin(yaw), -x * sin(yaw) + y * cos(yaw), z))
        closing = float(np.array((cmd.linear.x, cmd.linear.y, cmd.linear.z)) @ direction)
        moving_away = 0.0
        if (below is None and observation_stamp is not None and distance > MIN_CENTER_DISTANCE + MEASUREMENT_MARGIN
                and 0 <= (now - observation_stamp).nanoseconds <= 240_000_000):
            moving_away = limit(float(self.target_motion.velocity @ (relative / distance)), -0.75, 0.85)
        allowed = max(0.0, allowed_closing_speed(distance, BRAKE_ACCELERATION) + moving_away)
        if closing > allowed:
            scale = allowed / closing
            cmd.linear.x *= scale
            cmd.linear.y *= scale
            cmd.linear.z *= scale
        if distance < MIN_CENTER_DISTANCE + MEASUREMENT_MARGIN and self.passage is None:
            horizontal = hypot(direction[0], direction[1])
            if horizontal > 0.55:
                back, side = -0.38 * direction[:2] / horizontal
                if self.directional_lidar_status(now, back, side) is None:
                    cmd.linear.x, cmd.linear.y = float(back), float(side)

    def remember_landing_site(self, now, front):
        landing = self.mission_state in ('TARGET_LANDING', 'WAITING_FOR_LANDING_VIEW',
                                         'LANDING_CONFIRMED', 'LANDING_UNCONFIRMED')
        if landing:
            _, below = self.observed_position(now, self.below_targets)
            for observation in (below, front):
                if observation is not None and 0.08 <= observation.z <= 0.24:
                    self.landing_site = observation
                    break
        return landing

    def report(self, message):
        if message != self.status:
            self.status = message
            self.status_publisher.publish(String(data=message))
            if message != 'CLEAR':
                self.get_logger().info(message)

    @staticmethod
    def sensor_current(now, stamp):
        # Sensor headers come directly from Gazebo. The relayed ROS clock can lag one tick.
        return -20_000_000 <= (now - stamp).nanoseconds <= 300_000_000

    def depth_status(self, now, command):
        stamp = self.clearance.stamp
        if stamp is None or not self.sensor_current(now, Time.from_msg(stamp)):
            return 'waiting for fresh depth'
        return self.clearance.check(command.linear.x, command.linear.z, command.linear.y,
                                    measured_speed=self.horizontal_speed)

    def try_slower_forward(self, now, command, obstruction):
        if command.linear.x <= 0.30 or obstruction not in (
                'obstacle in flight corridor', 'clearance unknown'):
            return False
        forward, lateral = command.linear.x, command.linear.y
        for scale in (0.70, 0.48, 0.32):
            command.linear.x = forward * scale
            command.linear.y = lateral * scale
            if self.depth_status(now, command) is None:
                return True
        command.linear.x, command.linear.y = forward, lateral
        return False

    def yopo_tracking(self, now, pose, target, navigation):
        if (self.yopo is None or self.mission_state not in ('', 'TRACKING') or target is None
                or navigation.linear.x <= 0.12 or self.navigation_path is None):
            self.yopo_command = None
            return None
        received, path = self.navigation_path
        depth_stamp = self.clearance.stamp
        if (not 0 <= (now - received).nanoseconds <= 800_000_000 or not path.poses
                or depth_stamp is None or not self.sensor_current(now, Time.from_msg(depth_stamp))):
            self.yopo_command = None
            return None

        if self.yopo_checked is None or not 0 <= (now - self.yopo_checked).nanoseconds < 160_000_000:
            self.yopo_checked = now
            self.yopo_command = None
            stamp, position, velocity, acceleration = self.yopo_odometry
            if abs((stamp - Time.from_msg(depth_stamp)).nanoseconds) > 130_000_000:
                return None
            route = np.array([(p.pose.position.x, p.pose.position.y) for p in path.poses])
            nearest = np.argmin(np.linalg.norm(route - position[:2], axis=1))
            ahead = route[nearest:]
            arc = np.cumsum(np.linalg.norm(np.diff(ahead, axis=0), axis=1))
            waypoint = ahead[min(len(ahead) - 1, np.searchsorted(arc, 1.70) + 1)]
            goal = np.array((*(waypoint - position[:2]), self.height - position[2]))
            rotation = self.clearance.rotation(pose.orientation)
            yaw = atan2(rotation[1, 0], rotation[0, 0])
            heading = atan2(target.y - position[1], target.x - position[0]) - yaw
            yaw_rate = limit(2.2 * atan2(sin(heading), cos(heading)), -1.55, 1.55)
            for (forward, left, climb), trajectory in self.yopo.candidates(
                    self.clearance.depth, self.clearance.intrinsics, rotation, goal, velocity,
                    acceleration, position[2], yaw):
                if forward < 0.78 * navigation.linear.x:
                    continue
                scale = min(1.0, (navigation.linear.x + 0.15) / hypot(forward, left))
                command = Twist()
                command.linear.x, command.linear.y = forward * scale, left * scale
                command.linear.z, command.angular.z = climb, yaw_rate
                if self.depth_status(now, command) is not None:
                    continue
                self.yopo_command = command
                self.publish_yopo_path(now, position + trajectory)
                break
        if self.yopo_command is not None and self.depth_status(now, self.yopo_command) is None:
            return deepcopy(self.yopo_command)
        return None

    def publish_yopo_path(self, now, trajectory):
        message = Path()
        message.header.stamp, message.header.frame_id = now.to_msg(), 'odom'
        for x, y, z in trajectory:
            sample = PoseStamped(header=message.header)
            sample.pose.position.x, sample.pose.position.y, sample.pose.position.z = float(x), float(y), float(z)
            sample.pose.orientation.w = 1.0
            message.poses.append(sample)
        self.yopo_path.publish(message)
        self.yopo_path_visible = True

    def yopo_gate_passage(self, now, pose):
        if self.yopo is None or self.yopo_odometry is None or self.mission_state == 'RETURNING':
            return None
        started, gate, height, low, high = self.passage
        stamp, position, velocity, acceleration = self.yopo_odometry
        ahead = gate.normal @ (position[:2] - gate.center)
        depth_stamp = self.clearance.stamp
        if (not -1.55 <= ahead <= 0.58 or (now - started).nanoseconds > 23_000_000_000
                or depth_stamp is None or not self.sensor_current(now, Time.from_msg(depth_stamp))
                or abs((stamp - Time.from_msg(depth_stamp)).nanoseconds) > 130_000_000):
            self.yopo_command = None
            return None
        rotation = self.clearance.rotation(pose.orientation)
        yaw = atan2(rotation[1, 0], rotation[0, 0])
        normal_yaw = atan2(gate.normal[1], gate.normal[0])
        heading = atan2(sin(normal_yaw - yaw), cos(normal_yaw - yaw))
        if abs(heading) > 0.45:
            self.yopo_command = None
            return None
        if self.yopo_checked is None or not 0 <= (now - self.yopo_checked).nanoseconds < 160_000_000:
            self.yopo_checked = now
            self.yopo_command = None
            exit_xy = gate.center + 0.68 * gate.normal + self.gate_lane * gate.tangent
            goal = np.array((*(exit_xy - position[:2]), height - position[2]))
            for (forward, left, climb), trajectory in self.yopo.candidates(
                    self.clearance.depth, self.clearance.intrinsics, rotation, goal, velocity,
                    acceleration, position[2], yaw):
                if forward * cos(heading) + left * sin(heading) < 0.12:
                    continue
                world_trajectory = position + trajectory
                if not gate.allows_passage(world_trajectory, low + 0.035, high - 0.035):
                    continue
                # Preserve the candidate's direction while limiting speed through the opening.
                scale = min(1.0, 0.94 / hypot(forward, left))
                command = Twist()
                command.linear.x, command.linear.y = forward * scale, left * scale
                command.linear.z = climb * scale
                command.angular.z = limit(2.4 * heading, -1.40, 1.40)
                if self.depth_status(now, command) is not None:
                    continue
                self.yopo_command = command
                self.publish_yopo_path(now, world_trajectory)
                break
        if self.yopo_command is not None and self.depth_status(now, self.yopo_command) is None:
            return deepcopy(self.yopo_command)
        return None

    def observe_side_scan(self, message):
        if message.header.frame_id == 'lidar_link' and message.width and message.point_step == OUT_DTYPE.itemsize:
            self.side_scan = (Time.from_msg(message.header.stamp), message)

    def lateral_status(self, now, lateral):
        return self.directional_lidar_status(now, 0.0, lateral)

    def directional_lidar_status(self, now, forward, lateral):
        if self.side_scan is None:
            return 'waiting for fresh side lidar'
        age = (now - self.side_scan[0]).nanoseconds * 1e-9
        if not -0.02 <= age <= 0.42:
            return 'waiting for fresh side lidar'
        points = np.frombuffer(self.side_scan[1].data, dtype=OUT_DTYPE)
        dx, dy, dz = self.lidar_offset
        magnitude = hypot(forward, lateral)
        if magnitude <= 0.01:
            return None
        x, y = (points['x'] + dx), (points['y'] + dy)
        toward = (forward * x + lateral * y) / magnitude
        cross = (lateral * x - forward * y) / magnitude
        height = points['z'] + dz
        speed = max(magnitude, self.horizontal_speed)
        # Points are still in the scan's body frame; reserve the possible travel since then.
        travel = max(0.40, speed) * max(0.0, age)
        reach = HALF_WIDTH + 0.12 + 0.28 * speed + speed**2 / (2 * BRAKE_ACCELERATION) + travel
        occupied = ((np.abs(cross) < HALF_WIDTH + 0.05)
                    & (toward > HALF_WIDTH - 0.05) & (toward <= reach)
                    & (height >= -BELOW_BODY - 0.03) & (height <= ABOVE_BODY + 0.04))
        if np.count_nonzero(occupied) >= 3:
            return 'obstacle in lateral flight corridor'
        return None

    def update_gate(self, now):
        stamp = self.clearance.stamp
        if stamp is None:
            return
        frame_time = Time.from_msg(stamp)
        if not self.sensor_current(now, frame_time):
            return
        if self.last_gate_scan is not None and (frame_time - self.last_gate_scan).nanoseconds < 150_000_000:
            return
        for image in reversed(self.images):
            if image.header.stamp != stamp:
                continue
            try:
                pose = self.tf.lookup_transform('odom', 'base_link', frame_time)
            except TransformException:
                return
            opening = self.clearance.opening(image, pose.transform)
            self.last_gate_scan = frame_time
            if opening is not None:
                previous = self.gate_candidate
                if previous is not None:
                    last_time, last = previous
                    if ((frame_time - last_time).nanoseconds <= 550_000_000
                            and np.linalg.norm(opening.center - last.center) < 0.19
                            and abs(opening.bottom - last.bottom) < 0.10
                            and abs(opening.top - last.top) < 0.10):
                        self.gate_observation = (frame_time, opening)
                self.gate_candidate = (frame_time, opening)
            return

    def start_passage(self, now, pose, command, target, obstacle):
        if self.gate_observation is None:
            return
        stamp, gate = self.gate_observation
        if not 0 <= (now - stamp).nanoseconds <= 900_000_000:
            return
        position = np.array([pose.position.x, pose.position.y])
        distance = gate.normal @ (gate.center - position)
        if not 0.24 < distance < 2.25:
            return
        tangent = gate.tangent
        if self.follow_z:
            def aligns(point, max_ahead):
                offset = np.array([point.x, point.y]) - gate.center
                return (0.18 < gate.normal @ offset <= max_ahead and
                        abs(tangent @ offset) < gate.half_width + 0.32)

            goal_aligned = target is not None and aligns(target, 4.0)
            if not goal_aligned and self.navigation_path is not None and command.linear.x > 0.02:
                received, path = self.navigation_path
                if 0 <= (now - received).nanoseconds <= 800_000_000:
                    goal_aligned = any(aligns(pose.pose.position, 0.74) for pose in path.poses)
            if not goal_aligned:
                return
        elif command.linear.x <= 0.02:
            return

        low = max(0.48, gate.bottom + BELOW_BODY)
        high = min(1.12, gate.top - ABOVE_BODY)
        if high - low < 0.035 or gate.half_width < HALF_WIDTH + 0.035:
            return 'gate opening cannot be confirmed to fit' if obstacle else None
        off_center = abs(tangent @ (position - gate.center)) > 0.23
        approaching_opening = distance < 1.65 and command.linear.x > 0.10
        if low <= pose.position.z <= high and not obstacle and not off_center and not approaching_opening:
            return
        height = limit(self.height, low + 0.015, high - 0.015)
        if self.yopo is not None and self.mission_state != 'RETURNING':
            lane_limit = max(0.0, gate.half_width - HALF_WIDTH - 0.17)
            self.gate_lane = limit(tangent @ (position - gate.center), -lane_limit, lane_limit)
        self.yopo_checked = self.yopo_command = None
        self.gate_exit_at = None
        self.passage = (now, gate, height, low, high)
        self.gate_active_publisher.publish(Bool(data=True))
        self.report(f'ALIGN: gate {gate.bottom:.2f}-{gate.top:.2f} m, flying at {height:.2f} m')
        return None

    def end_passage(self, status):
        self.passage = None
        self.gate_center_recovery = False
        self.gate_lane = 0.0
        self.yopo_checked = self.yopo_command = None
        self.gate_observation = None
        self.gate_active_publisher.publish(Bool(data=False))
        self.report(status)

    def pass_gate(self, now, pose):
        started, gate, height, low, high = self.passage
        position = np.array([pose.position.x, pose.position.y])
        ahead = gate.normal @ (position - gate.center)
        if (now - started).nanoseconds > 23_000_000_000:
            self.end_passage('HOLD: gate passage timed out')
            return Twist()

        q = pose.orientation
        yaw = atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        tangent = gate.tangent
        side_error = tangent @ (position - gate.center)
        lane_error = side_error - self.gate_lane
        room = gate.half_width - HALF_WIDTH
        centered = abs(lane_error) <= max(0.035, min(0.26, room - 0.13))
        if centered:
            self.gate_center_recovery = False

        # Steer sideways while advancing. Keep enough distance to brake before
        # the frame if the lateral correction cannot finish in time.
        sideways = float(limit(-1.55 * lane_error, -0.40, 0.40))
        remaining = max(0.0, abs(side_error) - max(0.02, room - 0.09))
        forward = 0.80
        if remaining > 0.0:
            stopping_distance = self.horizontal_speed**2 / (2 * BRAKE_ACCELERATION)
            runway = max(0.0, -ahead - 0.32 - stopping_distance)
            forward = min(forward, runway * abs(sideways) / remaining)
            if forward < 0.14 or abs(side_error) > room + 0.12:
                self.gate_center_recovery = True

        normal_yaw = atan2(gate.normal[1], gate.normal[0])
        heading = atan2(sin(normal_yaw - yaw), cos(normal_yaw - yaw))
        cmd = Twist()
        cmd.angular.z = limit(3.1 * heading, -1.55, 1.55)
        cmd.linear.z = limit(1.8 * (height - pose.position.z), -0.25, 0.25)
        heading_margin = 0.15 if self.gate_center_recovery else 0.35
        if abs(heading) > heading_margin or not low <= pose.position.z <= high:
            self.report('ALIGN: facing the gate')
            return cmd
        if self.gate_center_recovery:
            if self.horizontal_speed > 0.48:
                self.report('ALIGN: braking before the sideways correction')
                return cmd
            cmd.linear.y = float(limit(sideways * cos(heading), -0.40, 0.40))
            obstruction = self.lateral_status(now, cmd.linear.y)
        else:
            motion = gate.normal * forward + tangent * sideways
            cmd.linear.x = float(max(0.0, motion[0] * cos(yaw) + motion[1] * sin(yaw)))
            cmd.linear.y = float(-motion[0] * sin(yaw) + motion[1] * cos(yaw))
            obstruction = self.depth_status(now, cmd)
            if obstruction and self.try_slower_forward(now, cmd, obstruction):
                obstruction = None
        if obstruction:
            cmd.linear.x = 0.0
            cmd.linear.y = 0.0
            if not centered and obstruction in ('obstacle in flight corridor', 'clearance unknown'):
                self.gate_center_recovery = True
                self.gate_lane = 0.0
            self.report(f'HOLD: {obstruction}')
        elif self.gate_center_recovery:
            self.report('ALIGN: sliding sideways while facing the gate')
        else:
            self.report('PASSING: coordinated forward and lateral flight')
        return cmd

    def finish_passage(self, now, pose):
        if self.passage is None:
            return
        _, gate, _, _, _ = self.passage
        position = np.array([pose.position.x, pose.position.y])
        if gate.normal @ (position - gate.center) > 0.58:
            self.end_passage('PASSED: gate clearance verified')
            if self.follow_z and self.mission_state in ('', 'TRACKING', 'REACQUIRING'):
                self.gate_exit_at = now

    def continue_after_gate(self, now, pose, target, cmd):
        if self.gate_exit_at is None:
            return cmd
        if (not 0 <= (now - self.gate_exit_at).nanoseconds <= 400_000_000
                or self.mission_state not in ('', 'TRACKING', 'REACQUIRING')
                or cmd.linear.x > 0.16):
            self.gate_exit_at = None
            return cmd
        if target is not None and hypot(target.x - pose.position.x, target.y - pose.position.y) < 0.90:
            self.gate_exit_at = None
            return cmd
        if self.previous_command is not None and self.previous_command[1] > 0.12:
            exit_command = deepcopy(cmd)
            exit_command.linear.x = min(0.60, self.previous_command[1])
            exit_command.angular.z = limit(cmd.angular.z, -0.65, 0.65)
            if self.depth_status(now, exit_command) is None:
                return exit_command
        return cmd

    def recover_blocked_search(self, now, pose, cmd):
        goal = self.search_goal
        if (self.passage is not None or self.mission_state not in ('', 'REACQUIRING')
                or goal is None or not self.sensor_current(now, Time.from_msg(goal.header.stamp))):
            self.search_progress = self.search_backoff_until = None
            return cmd
        position = pose.position
        if self.search_progress is None:
            self.search_progress = (now, position.x, position.y)
        moved_at, x, y = self.search_progress
        if self.search_backoff_until is not None:
            if now <= self.search_backoff_until and self.directional_lidar_status(now, -0.32, 0.0) is None:
                cmd.linear.x, cmd.linear.y, cmd.angular.z = -0.32, 0.0, 0.0
                return cmd
            self.search_backoff_until = None
            self.search_progress = (now, position.x, position.y)
            return cmd
        if hypot(position.x - x, position.y - y) >= 0.22:
            self.search_progress = (now, position.x, position.y)
            return cmd
        if (now - moved_at).nanoseconds < 1_100_000_000 or self.horizontal_speed > 0.12:
            return cmd
        look_ahead = Twist()
        look_ahead.linear.x = 0.25
        if (self.depth_status(now, look_ahead) == 'obstacle in flight corridor'
                and self.directional_lidar_status(now, -0.32, 0.0) is None):
            self.search_backoff_until = now + Duration(seconds=1.2)
            cmd.linear.x, cmd.linear.y, cmd.angular.z = -0.32, 0.0, 0.0
            self.report('SEARCH: backing away from a blocked corridor')
        return cmd

    def command_flight(self):
        if self.position is None:
            return
        now = self.get_clock().now()
        stamp, pose = self.position
        altitude = pose.position.z
        cmd = Twist()
        using_yopo = False
        if 0 <= (now - stamp).nanoseconds <= 400_000_000:
            returning = self.mission_state in ('RETURNING', 'HOME', 'RETURN_BLOCKED')
            observed_at, observed_target = self.observed_position(now, self.targets) if self.follow_z else (None, None)
            landing = self.remember_landing_site(now, observed_target)
            target = observed_target if not returning else None
            if returning:
                self.height = self.hover_height
                goal = self.return_goal
                if (self.mission_state == 'RETURNING' and goal is not None
                        and 0 <= (now - Time.from_msg(goal.header.stamp)).nanoseconds <= 500_000_000):
                    target = goal.pose.position
            elif target is not None and hypot(target.x - pose.position.x, target.y - pose.position.y) > 0.65:
                prediction = self.prediction
                if (prediction is not None and
                        0 <= (now - Time.from_msg(prediction.header.stamp)).nanoseconds <= 280_000_000):
                    self.height = limit(prediction.point.z - 0.20, 0.48, 1.12)
                else:
                    self.height = limit(target.z - 0.20, 0.48, 1.12)
            if landing:
                self.height = max(self.height, 0.92)
            if returning and self.landing_site is not None:
                site = self.landing_site
                if hypot(site.x - pose.position.x, site.y - pose.position.y) < 1.45:
                    self.height = max(self.height, site.z + 0.74)
            cmd.linear.z = limit(1.8 * (self.height - altitude), -0.35, 0.45)
            if self.navigation is not None and altitude >= 0.43:
                received, navigation = self.navigation
                if 0 <= (now - received).nanoseconds <= 350_000_000:
                    # Slow both components together to preserve the planned turn radius.
                    scale = NAVIGATION_YAW_LIMIT / max(NAVIGATION_YAW_LIMIT, abs(navigation.angular.z))
                    cmd.linear.x = navigation.linear.x * scale
                    cmd.angular.z = navigation.angular.z * scale
            gate_target = target
            if (gate_target is None and not returning and self.search_goal is not None and
                    0 <= (now - Time.from_msg(self.search_goal.header.stamp)).nanoseconds <= 400_000_000):
                gate_target = self.search_goal.pose.position
            self.finish_passage(now, pose)
            cmd = self.continue_after_gate(now, pose, target, cmd)
            if self.passage is None and altitude >= 0.43 and (cmd.linear.x > 0.02 or gate_target is not None):
                self.update_gate(now)
                obstruction = self.depth_status(now, cmd)
                gate_problem = self.start_passage(now, pose, cmd, gate_target, obstruction)
                if self.passage is None:
                    planned = self.yopo_tracking(now, pose, target, cmd)
                    if planned is not None:
                        cmd = planned
                        using_yopo = True
                        self.report('YOPO: local trajectory')
                    elif obstruction and cmd.linear.x > 0.02 and not self.try_slower_forward(now, cmd, obstruction):
                        cmd.linear.x = 0.0
                        cmd.linear.z = 0.0
                        self.report(f'HOLD: {gate_problem or obstruction}')
                    elif self.status != 'PASSED: gate clearance verified' and self.search_backoff_until is None:
                        self.report('CLEAR')
            if self.passage is not None:
                if self.follow_z or cmd.linear.x > 0.02:
                    planned = self.yopo_gate_passage(now, pose)
                    if planned is not None:
                        cmd = planned
                        using_yopo = True
                        self.report('PASSING: YOPO through the opening')
                    else:
                        cmd = self.pass_gate(now, pose)
                else:
                    self.end_passage('HOLD: manual forward command ended')
            if self.follow_z:
                cmd = self.recover_blocked_search(now, pose, cmd)
                self.keep_target_clearance(now, pose, observed_at, observed_target, cmd)
        if self.yopo_path_visible and not using_yopo:
            message = Path()
            message.header.stamp, message.header.frame_id = now.to_msg(), 'odom'
            self.yopo_path.publish(message)
            self.yopo_path_visible = False
            self.yopo_checked = self.yopo_command = None
            if self.status == 'YOPO: local trajectory':
                self.report('CLEAR')
        if self.previous_command is not None:
            last_time, last_speed = self.previous_command
            dt = limit((now - last_time).nanoseconds * 1e-9, 0.0, 0.15)
        else:
            last_speed, dt = 0.0, 0.05
        # Limit acceleration into flight, while passing stop requests directly
        # to Gazebo's inertial controller so it can apply braking immediately.
        if cmd.linear.x > max(0.0, last_speed):
            requested_speed = cmd.linear.x
            cmd.linear.x = min(requested_speed, max(0.0, last_speed) + 1.35 * dt)
            cmd.linear.y *= cmd.linear.x / requested_speed
        self.previous_command = (now, cmd.linear.x)
        self.publisher.publish(cmd)


def main():
    rclpy.init()
    node = FlightVelocity()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
