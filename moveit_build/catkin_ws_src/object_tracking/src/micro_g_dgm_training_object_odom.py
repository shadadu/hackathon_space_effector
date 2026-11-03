#!/usr/bin/env python3
import time
import traceback
from pathlib import Path

import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import Point
from moveit_commander import MoveGroupCommander, RobotCommander
from moveit_msgs.msg import MotionPlanResponse, MoveItErrorCodes
from moveit_msgs.srv import GetMotionPlan, GetMotionPlanResponse
from nav_msgs.msg import Odometry

from object_tracking.dgm_jax import load_checkpoint
from object_tracking.fk_client import FKClient
from object_tracking.micro_g_dgm_rollout import (
    MicroGRolloutConfig,
    is_target_reachable,
    object_state_from_odom,
    rollout_micro_g_dgm_persistent_policy,
    rollout_micro_g_dgm_policy,
    target_reach_distance,
)


def as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y", "on")
    return False


def odom_from_goal(goal_pos, frame_id):
    odom = Odometry()
    odom.header.stamp = rospy.Time.now()
    odom.header.frame_id = frame_id
    odom.child_frame_id = "object_link"
    odom.pose.pose.position = Point(float(goal_pos[0]), float(goal_pos[1]), float(goal_pos[2]))
    odom.pose.pose.orientation.w = 1.0
    return odom


def frame_id_equal(a, b):
    return (a or "").lstrip("/") == (b or "").lstrip("/")


def point_to_np(point):
    return np.array([point.x, point.y, point.z], dtype=np.float64)


def rotate_vector_by_quaternion(v, q):
    q_vec = np.array([q.x, q.y, q.z], dtype=np.float64)
    q_w = float(q.w)
    uv = np.cross(q_vec, v)
    uuv = np.cross(q_vec, uv)
    return v + 2.0 * (q_w * uv + uuv)


def transform_position(transform, position):
    p = point_to_np(position)
    t = transform.transform.translation
    trans = np.array([t.x, t.y, t.z], dtype=np.float64)
    return rotate_vector_by_quaternion(p, transform.transform.rotation) + trans


class ObjectOdomSubscriber:
    def __init__(self):
        self.robot = RobotCommander()
        self.group_name = rospy.get_param("~group_name", "panda_arm")
        self.ee_link = rospy.get_param("~ee_link", "panda_hand")
        self.world_frame = rospy.get_param("~world_frame", "world")
        self.service_name = rospy.get_param("~service_name", "/micro_g_dgm/get_motion_plan")
        self.object_topic = rospy.get_param("~object_topic", "/object/state")
        self.object_max_age_s = float(rospy.get_param("~object_max_age_s", 0.50))
        self.base_odom_topic = rospy.get_param("~base_odom_topic", "/base/odom")
        self.base_odom_max_age_s = float(rospy.get_param("~base_odom_max_age_s", 0.50))
        self.tf_timeout = float(rospy.get_param("~tf_timeout", 0.20))
        self.service_wait_timeout = float(rospy.get_param("~service_wait_timeout", 30.0))

        self.T = float(rospy.get_param("~T", 2.0))
        self.dt = float(rospy.get_param("~dt", 0.02))
        self.R_q_diag = np.array(rospy.get_param("~R_q_diag", [0.15] * 7), dtype=np.float64)
        self.R_b_diag = np.array(rospy.get_param("~R_b_diag", [0.50] * 3), dtype=np.float64)
        
        self.base_vel_limits = np.array(rospy.get_param("~base_vel_limits", [0.08, 0.08, 0.08]), dtype=np.float64)
        self.base_min = np.array(rospy.get_param("~base_min", [-0.50, -0.50, -0.20]), dtype=np.float64)
        self.base_max = np.array(rospy.get_param("~base_max", [0.50, 0.50, 0.50]), dtype=np.float64)
        self.base_position = np.array(rospy.get_param("~base_position", [0.0, 0.0, 0.0]), dtype=np.float64)
        self.reach_min = float(rospy.get_param("~reach_min", 0.20))
        self.reach_max = float(rospy.get_param("~reach_max", 0.75))
        self.reach_margin = float(rospy.get_param("~reach_margin", 0.02))
        self.hard_reachability_checks = as_bool(rospy.get_param("~hard_reachability_checks", True))

        
        self.last_odom = None
        self.last_base_odom = None
        self.tf_buffer = tf2_ros.Buffer()
        # self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        rospy.Subscriber(self.object_topic, Odometry, self.cb_object, queue_size=1)
        if self.base_odom_topic:
            rospy.Subscriber(self.base_odom_topic, Odometry, self.cb_base_odom, queue_size=1)
            rospy.loginfo("Micro-g DGM planner listening for base odometry on %s", self.base_odom_topic)

        model_path = Path(rospy.get_param(
            "~model_path",
            "/root/catkin_ws/src/object_tracking/models/micro_g_dgm_v1.pkl",
        ))
        self.model = None
        if model_path.exists():
            self.model, meta = load_checkpoint(str(model_path))
            if int(meta.get("in_dim", 17)) != 17:
                rospy.logwarn("Loaded checkpoint in_dim=%s, expected 17 for micro-g DGM", meta.get("in_dim"))
            rospy.loginfo("Loaded micro-g DGM model: %s", model_path)
        else:
            rospy.logwarn("Micro-g DGM model not found at %s", model_path)

        fk_service = rospy.get_param("~fk_service", "/compute_fk")
        rospy.loginfo(
            "Waiting up to %.1fs for MoveIt FK service: %s",
            self.service_wait_timeout,
            fk_service,
        )
        try:
            self.fk = FKClient(
                service=fk_service,
                ee_link=self.ee_link,
                frame=self.world_frame,
                timeout=self.service_wait_timeout,
            )
        except rospy.ROSException as exc:
            raise rospy.ROSInitException(
                "Cannot start micro-g DGM planner without FK service '{}': {}".format(
                    fk_service, exc
                )
            )
        rospy.loginfo("Micro-g DGM Object Odom subscriber service ready: %s", self.service_name)

    def cb_object(self, msg):
        self.last_odom = msg

    def cb_base_odom(self, msg):
        self.last_base_odom = msg

    def latest_object_odom(self):
        if self.last_odom is None:
            return None
        stamp = self.last_odom.header.stamp if self.last_odom.header.stamp != rospy.Time(0) else rospy.Time.now()
        age = (rospy.Time.now() - stamp).to_sec()
        if 0.0 <= age <= self.object_max_age_s:
            return self.last_odom
        return None

    def latest_base_position(self):
        if self.last_base_odom is None:
            return None
        stamp = self.last_base_odom.header.stamp
        msg_time = stamp if stamp != rospy.Time(0) else rospy.Time.now()
        age = (rospy.Time.now() - msg_time).to_sec()
        if age < 0.0 or age > self.base_odom_max_age_s:
            rospy.logwarn_throttle(
                2.0,
                "Base odometry is stale or future-dated: age %.3f s; using internal base_position %s",
                age,
                self.base_position,
            )
            return None

        source_frame = self.last_base_odom.header.frame_id or self.world_frame
        if frame_id_equal(source_frame, self.world_frame):
            return point_to_np(self.last_base_odom.pose.pose.position)

        try:
            transform = self.tf_buffer.lookup_transform(
                self.world_frame,
                source_frame,
                stamp if stamp != rospy.Time(0) else rospy.Time(0),
                rospy.Duration(self.tf_timeout),
            )
            return transform_position(transform, self.last_base_odom.pose.pose.position)
        except Exception as exc:
            rospy.logwarn_throttle(
                2.0,
                "Could not transform base odometry from %s to %s: %s; using internal base_position %s",
                source_frame,
                self.world_frame,
                exc,
                self.base_position,
            )
            return None

    def current_base_position(self):
        measured = self.latest_base_position()
        if measured is None:
            return self.base_position.copy()
        if np.any(measured < self.base_min) or np.any(measured > self.base_max):
            rospy.logwarn_throttle(
                2.0,
                "Measured base position %s is outside configured base box [%s, %s]",
                measured,
                self.base_min,
                self.base_max,
            )
        self.base_position = measured.copy()
        return self.base_position.copy()

    
    def can_enter_reach_shell_within_horizon(self, object_odom, base_position):
        p_o, v_o, _ = object_state_from_odom(object_odom)
        dist_now = target_reach_distance(base_position, p_o)
        range_change_budget = (float(np.linalg.norm(self.base_vel_limits)) + float(np.linalg.norm(v_o))) * self.T
        too_far = dist_now > self.reach_max + self.reach_margin + range_change_budget
        too_near = dist_now < self.reach_min - self.reach_margin - range_change_budget
        return not (too_far or too_near), dist_now, range_change_budget

    