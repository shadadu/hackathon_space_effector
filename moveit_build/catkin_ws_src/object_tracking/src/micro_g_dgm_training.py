#!/usr/bin/env python3
import os
import pickle
import sys
import time
from pathlib import Path
from typing import List

# When this file is executed directly by rosrun, Python may not have the package
# source tree on sys.path. Recover that path before importing the package.
_script_dir = Path(__file__).resolve().parent
for candidate in (_script_dir, *_script_dir.parents):
    src_dir = candidate / "src"
    if (src_dir / "object_tracking").exists():
        sys.path.insert(0, str(src_dir))
        break
    if (candidate / "object_tracking").exists():
        sys.path.insert(0, str(candidate))
        break

import jax
import jax.numpy as jnp
import numpy as np
import rospy
import tf2_ros
from moveit_commander import MoveGroupCommander
from moveit_msgs.srv import GetStateValidity
from nav_msgs.msg import Odometry
import random

from object_tracking.dgm_jax import (
    init_mlp_params,
    init_piratenet_params,
    fit_piratenet_output_lstsq,
    load_checkpoint,
    save_checkpoint,
)
from object_tracking.fk_client import FKClient
from object_tracking.micro_g_dgm_hjb_loss import adam_init, build_input, make_batch, train_step
from object_tracking.micro_g_dgm_rollout import object_state_from_odom

try:
    from object_tracking.micro_g_dgm_training_object_odom import ObjectOdomSubscriber
except ImportError:
    # ROS script execution can happen before the package is on the import path.
    module_dir = str(Path(__file__).resolve().parent)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    from micro_g_dgm_training_object_odom import ObjectOdomSubscriber

from moveit_msgs.msg import RobotState 
from sensor_msgs.msg import JointState




def robot_state_from_q(active_joints, q):
    state = RobotState()
    state.joint_state = JointState(
        name=list(active_joints),
        position=[float(x) for x in q],
    )
    return state


def as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y", "on")
    return False


def panda_joint_limits():
    jmin = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64)
    jmax = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=np.float64)
    return jmin, jmax


def sample_box(n, lo, hi):
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    return np.random.uniform(lo, hi, (n, lo.shape[0])).astype(np.float64)


def sample_outside_goal(n, lo, hi, goal_tol):
    """Sample relative positions only from the HJB continuation region."""
    rows = []
    attempts = 0
    max_attempts = max(100, n * 50)
    while len(rows) < n and attempts < max_attempts:
        candidates = sample_box(n - len(rows), lo, hi)
        attempts += candidates.shape[0]
        rows.extend(candidates[np.linalg.norm(candidates, axis=1) > goal_tol])
    if len(rows) < n:
        raise ValueError("Relative-position bounds do not contain enough points outside the goal set")
    return np.asarray(rows[:n], dtype=np.float64)


def sample_absorbing_goal(n, goal_tol):
    """Sample the absorbing ball, with half the samples on its boundary."""
    directions = np.random.normal(size=(n, 3))
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    radii = goal_tol * np.cbrt(np.random.uniform(0.0, 1.0, (n, 1)))
    radii[:n // 2] = goal_tol
    return directions * radii


def sample_controlled_entry_pde(n, lo, hi, goal_tol, guard_width):
    """Mix global PDE points with points inside and around the entry guard."""
    samples = sample_box(n, lo, hi)
    near_count = max(1, n // 3)
    directions = np.random.normal(size=(near_count, 3))
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    radii = (goal_tol + guard_width) * np.cbrt(
        np.random.uniform(0.0, 1.0, (near_count, 1))
    )
    near_samples = directions * radii
    samples[:near_count] = np.minimum(np.maximum(near_samples, lo), hi)
    return samples

def sample_const_velocities(n, lo, hi):
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    # rospy.loginfo("Sampling constant velocities: lo=%s, hi=%s, n=%s, lo.shape=%s", lo, hi, n, lo.shape[0])
    return np.tile(np.random.uniform(lo, hi, lo.shape[0]), (n, 1)).astype(np.float64)


def is_state_valid(svc, active_joints, q_row, group_name):
    req = type("Req", (), {})()
    try:
        from moveit_msgs.srv import GetStateValidityRequest
        req = GetStateValidityRequest()
        req.group_name = group_name
        req.robot_state = robot_state_from_q(active_joints, q_row)
        return bool(svc(req).valid)
    except Exception as exc:
        rospy.logwarn_throttle(2.0, "State validity check failed; accepting sampled state for now: %s", exc)
        return True


def sample_q_batch(validity_svc, active_joints, group_name, jmin, jmax, batch_size, use_validity):
    if not use_validity:
        return np.random.uniform(jmin, jmax, (batch_size, 7)).astype(np.float64)

    rows = []
    attempts = 0
    max_attempts = max(100, batch_size * 30)
    while len(rows) < batch_size and attempts < max_attempts:
        q = np.random.uniform(jmin, jmax, (7,)).astype(np.float64)
        attempts += 1
        if is_state_valid(validity_svc, active_joints, q, group_name):
            rows.append(q)
    if len(rows) < batch_size:
        raise RuntimeError(f"Only sampled {len(rows)}/{batch_size} valid q states")
    return np.asarray(rows, dtype=np.float64)


def jacobian_batch(group, q_np):
    out = np.zeros((q_np.shape[0], 3, 7), dtype=np.float64)
    for i in range(q_np.shape[0]):
        jac = np.asarray(group.get_jacobian_matrix([float(x) for x in q_np[i].tolist()]), dtype=np.float64)
        if jac.shape[0] < 3:
            raise RuntimeError(f"Jacobian shape {jac.shape} does not include translational rows")
        out[i, :, :] = jac[:3, :7]
    return out


def fk_position_batch(fk_client, active_joints, q_np):
    out = np.zeros((q_np.shape[0], 3), dtype=np.float64)
    for i in range(q_np.shape[0]):
        out[i, :] = fk_client.ee_position(active_joints, q_np[i])
    return out

def batch_object_state_from_odom(fk_client, active_joints, q_np, b_np, r_np, v_o_np):
    p_ee_local_np = fk_position_batch(fk_client, active_joints, q_np)
    p_ee_np = b_np + p_ee_local_np
    p_o_np = p_ee_np - r_np
    return object_state_from_odom(p_o_np, v_o_np)

def online_collect_object_state_from_odom(
        dt, q_row, object_odom, dt_delta=0.01, max_age_s=0.5
):
    """
     Collect object state(position, velocity, time_lapse) from odometry at time interval dt.
    """
    p_o, v_o, stamp = object_state_from_odom(object_odom)
    stamp_sec = stamp.to_sec() if hasattr(stamp, "to_sec") else float(stamp)
    odom_age = rospy.get_time() - stamp_sec
    if odom_age < 0.0:
        rospy.logwarn("Object odometry timestamp is in the future: dt=%.3f", odom_age)
        return []
    if odom_age > max_age_s:
        rospy.logwarn("Object odometry timestamp is too old: dt=%.3f", odom_age)
        return []

    object_state_list = []
    for _ in range(q_row.shape[0]):
        noisy_age = odom_age + odom_age * dt_delta * random.uniform(-1, 1)
        object_state_list.append((p_o, v_o, noisy_age))
    # Keep this as a list: make_training_batch may pad it with .append().
    return object_state_list


def wait_for_fresh_object_odom(subscriber, timeout_s):
    """Wait for a current message instead of reusing a stale training snapshot."""
    deadline = time.monotonic() + timeout_s
    while not rospy.is_shutdown():
        object_odom = subscriber.latest_object_odom()
        if object_odom is not None:
            return object_odom
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "No fresh object odometry received on {!r} within {:.1f} s; "
                "check the topic publisher and ~object_max_age_s".format(
                    subscriber.object_topic, timeout_s
                )
            )
        rospy.sleep(0.02)
    raise rospy.ROSInterruptException("ROS shutdown while waiting for object odometry")


def reachability_shell_cost(p_ee_local_np, r_np, reach_min, reach_max, weight):
    if weight <= 0.0:
        return np.zeros((r_np.shape[0],), dtype=np.float64)
    object_from_base = p_ee_local_np - r_np
    dist = np.linalg.norm(object_from_base, axis=1)
    near = np.maximum(0.0, reach_min - dist)
    far = np.maximum(0.0, dist - reach_max)
    return 0.5 * weight * (near * near + far * far)


def load_pretrain(path):
    model, meta = load_checkpoint(path)
    opt_state = adam_init(model)
    try:
        with Path(path).open("rb") as f:
            ckpt = pickle.load(f)
        if "opt_state" in ckpt:
            opt_state = jax.tree_util.tree_map(jnp.asarray, ckpt["opt_state"])
    except Exception as exc:
        rospy.logwarn("Could not restore optimizer state from %s: %s", path, exc)
    return model, opt_state, meta


def make_training_batch(
        group,
        validity_svc,
        active_joints,
        group_name,
        batch_size,
        bt_size,
        T,
        jmin,
        jmax,
        base_min,
        base_max,
        rel_min,
        rel_max,
        vo_min,
        vo_max,
        R_q_diag,
        R_b_diag,
        Qr,
        QrT,
        Qv,
        Qreach,
        QreachT,
        reach_min,
        reach_max,
        goal_tol,
        goal_vel_tol,
        entry_guard_width,
        entry_velocity_weight,
        timeout_failure_cost,
        running_time_cost,
        fk_client,
        object_odom_subscriber,
        object_odom_wait_timeout,
        use_validity,

):
    q_np = sample_q_batch(validity_svc, active_joints, group_name, jmin, jmax, batch_size, use_validity)
    b_np = sample_box(batch_size, base_min, base_max)
    # Include near/inside-position points; the loss masks only states whose
    # derived policy meets both position and relative-velocity entry tests.
    r_np = sample_controlled_entry_pde(
        batch_size, rel_min, rel_max, goal_tol, entry_guard_width
    )
    v_o_np = sample_const_velocities(batch_size, vo_min, vo_max) # sample constant object velocities, consistent with the t/tau progression in the rollout
    tau_np = np.random.uniform(0.0, T, (batch_size, 1)).astype(np.float64)[::-1]

    # tau_np = np.array([state[2] for state in object_state_list], dtype=np.float64)

    # Sampling valid robot states may take long enough for an earlier odometry
    # snapshot to expire, so fetch the message immediately before using it.
    object_odom = wait_for_fresh_object_odom(
        object_odom_subscriber, object_odom_wait_timeout
    )
    object_state_list = online_collect_object_state_from_odom(
        tau_np,
        q_np,
        object_odom,
        dt_delta=0.01,
        max_age_s=object_odom_subscriber.object_max_age_s,
    )
    if len(object_state_list) < batch_size:
        rospy.logwarn("Only collected %d/%d object states from odometry; using last known state for remaining samples", len(object_state_list), batch_size)
        if not object_state_list:
            raise RuntimeError("No usable object odometry samples were collected")
        last_state = object_state_list[-1]
        for _ in range(batch_size - len(object_state_list)):
            object_state_list.append(last_state)
    p_o_np = np.array([state[0] for state in object_state_list], dtype=np.float64)
    v_o_np = np.array([state[1] for state in object_state_list], dtype=np.float64)
    
    
    # tau_np = p.random.uniform(0.0, T, (batch_size, 1)).astype(np.float64)[::-1]
    # tau_np = np.sort(np.random.uniform(0.0, T, (batch_size, 1)).astype(np.float64))
    # tau_np = np.asarray(list(range(batch_size, 0, -1)), dtype=np.float64).reshape((batch_size, 1)) * (T / batch_size) # linearly decreasing tau from T to 0
    jac_np = jacobian_batch(group, q_np)
    p_ee_local_np = fk_position_batch(fk_client, active_joints, q_np)

    q_t_np = sample_q_batch(validity_svc, active_joints, group_name, jmin, jmax, bt_size, use_validity)


    b_t_np = sample_box(bt_size, base_min, base_max)
    # tau is remaining time, so horizon expiration is always tau == 0.
    r_t_np = sample_outside_goal(bt_size, rel_min, rel_max, goal_tol)
    # Reuse measured object velocities for the timeout boundary. A Jacobian
    # maps joint velocity (not joint position) to end-effector velocity, and no
    # timeout control velocity is available while constructing this batch.
    v_o_t_np = v_o_np[
        np.random.choice(v_o_np.shape[0], size=bt_size, replace=True), :
    ]
    tau_t_np = np.zeros((bt_size, 1), dtype=np.float64)
    p_ee_local_t_np = fk_position_batch(fk_client, active_joints, q_t_np)

    distance_to_goal_np = np.maximum(0.0, np.linalg.norm(r_np, axis=1) - goal_tol)
    running_cost_np = 0.5 * Qr * distance_to_goal_np ** 2 # + running_time_cost
    # running_cost_np += reachability_shell_cost(p_ee_local_np, r_np, reach_min, reach_max, Qreach)

    timeout_distance_np = np.maximum(0.0, np.linalg.norm(r_t_np, axis=1) - goal_tol)
    phi_t_np = 0.5 * QrT * timeout_distance_np ** 2 + timeout_failure_cost
    # phi_t_np += 0.5 * Qv * np.sum(v_o_t_np * v_o_t_np, axis=1)
    # phi_t_np += reachability_shell_cost(p_ee_local_t_np, r_t_np, reach_min, reach_max, QreachT)

    # Absorption is a spatial boundary condition for every remaining time.
    q_g_np = sample_q_batch(validity_svc, active_joints, group_name, jmin, jmax, bt_size, use_validity)
    b_g_np = sample_box(bt_size, base_min, base_max)
    r_g_np = sample_absorbing_goal(bt_size, goal_tol)
    v_o_g_np = sample_const_velocities(bt_size, vo_min, vo_max)
    tau_g_np = np.random.uniform(0.0, T, (bt_size, 1)).astype(np.float64)[::-1]
    # tau_g_np = np.sort(np.random.uniform(0.0, T, (bt_size, 1)).astype(np.float64)) 
    # tau_g_np = np.asarray(list(range(bt_size, 0, -1)), dtype=np.float64).reshape((bt_size, 1)) * (T / bt_size) # linearly decreasing tau from T to 0
    phi_g_np = np.zeros((bt_size,), dtype=np.float64)
    jac_g_np = jacobian_batch(group, q_g_np)

    return make_batch(
        q_np=q_np,
        b_np=b_np,
        r_np=r_np,
        p_o_np=p_o_np,
        v_o_np=v_o_np,
        tau_np=tau_np,
        jac_ee_np=jac_np,
        running_cost_np=running_cost_np,
        q_t_np=q_t_np,
        b_t_np=b_t_np,
        r_t_np=r_t_np,
        p_o_t_np=p_ee_local_t_np - r_t_np,
        v_o_t_np=v_o_t_np,
        tau_t_np=tau_t_np,
        phi_t_np=phi_t_np,
        q_g_np=q_g_np,
        b_g_np=b_g_np,
        r_g_np=r_g_np,
        p_o_g_np=p_ee_local_t_np - r_g_np,
        v_o_g_np=v_o_g_np,
        tau_g_np=tau_g_np,
        phi_g_np=phi_g_np,
        jac_ee_g_np=jac_g_np,
        goal_pos_tol=goal_tol,
        goal_vel_tol=goal_vel_tol,
        entry_guard_width=entry_guard_width,
        entry_velocity_weight=entry_velocity_weight,
        r_q_diag_np=R_q_diag,
        r_b_diag_np=R_b_diag,
    )


def main():
    rospy.init_node("micro_g_dgm_training")
    rospy.loginfo("JAX devices: %s", jax.devices())

    group_name = rospy.get_param("~group_name", "panda_arm")
    group = MoveGroupCommander(group_name)
    active_joints = group.get_active_joints()
    if len(active_joints) != 7:
        raise RuntimeError(f"Expected 7 active joints, got {len(active_joints)}: {active_joints}")

    in_dim = 20
    T = float(rospy.get_param("~T", 2.0))
    iters = int(rospy.get_param("~iters", 5000))
    batch = int(rospy.get_param("~batch", 192))
    bt = int(rospy.get_param("~bt", max(64, batch // 3)))
    lr = float(rospy.get_param("~lr", 3e-4))
    grad_clip_norm = float(rospy.get_param("~grad_clip_norm", 1.0))
    if grad_clip_norm <= 0.0:
        raise ValueError("~grad_clip_norm must be positive")  
    hidden = int(rospy.get_param("~hidden", 256))
    depth = int(rospy.get_param("~depth", 84))
    architecture = str(rospy.get_param("~architecture", "piratenet")).strip().lower()
    pirate_blocks = int(rospy.get_param("~pirate_blocks", 14))
    fourier_scale = float(rospy.get_param("~fourier_scale", 1.0))
    physics_init = as_bool(rospy.get_param("~physics_init", True))
    seed = int(rospy.get_param("~seed", 0))
    load_model = as_bool(rospy.get_param("~load_model", False))
    out_path = rospy.get_param(
        "~out_path",
        "/root/catkin_ws/src/object_tracking/models/micro_g_dgm_v1.pkl",
    )
    pretrain_path = rospy.get_param("~pretrain_path", out_path)

    Qr = float(rospy.get_param("~Qr", 1e-2))
    QrT = float(rospy.get_param("~Qr_terminal", 5.0))
    Qv = float(rospy.get_param("~Qv_terminal", 0.20))
    Qreach = float(rospy.get_param("~Qreach", 1e-4))
    QreachT = float(rospy.get_param("~Qreach_terminal", 50e-2))

    Cpd = float(rospy.get_param("~Cpd", 1e5))
    Ctr = float(rospy.get_param("~Ctr", 2.0))
    Cgoal = float(rospy.get_param("~Cgoal", 1.0))
    Cd = float(rospy.get_param("~Cd", 1e3))

    goal_tol = float(rospy.get_param("~goal_tol", 1e-1))
    goal_vel_tol = float(
        rospy.get_param("~goal_vel_tol", rospy.get_param("~grasp_vel_tol", 0.5))
    )
    entry_guard_width = float(rospy.get_param("~entry_guard_width", 0.20))
    entry_velocity_weight = float(rospy.get_param("~entry_velocity_weight", 10.0))
    timeout_failure_cost = float(rospy.get_param("~timeout_failure_cost", 0.0))
    running_time_cost = float(rospy.get_param("~running_time_cost", 0.0))
    if not 0.0 < goal_tol:
        raise ValueError("~goal_tol must be positive")
    if not 0.0 < goal_vel_tol:
        raise ValueError("~goal_vel_tol must be positive")
    if not 0.0 < entry_guard_width:
        raise ValueError("~entry_guard_width must be positive")
    if entry_velocity_weight < 0.0:
        raise ValueError("~entry_velocity_weight must be non-negative")

    R_q_diag = np.array(rospy.get_param("~R_q_diag", [0.15] * 7), dtype=np.float64)
    R_b_diag = np.array(rospy.get_param("~R_b_diag", [0.50] * 3), dtype=np.float64)

    jmin, jmax = panda_joint_limits()
    base_min = np.array(rospy.get_param("~base_min", [-0.50, -0.50, -0.20]), dtype=np.float64)
    base_max = np.array(rospy.get_param("~base_max", [0.50, 0.50, 0.50]), dtype=np.float64)
    p_o_min = np.array(rospy.get_param("~p_o_min", [-5.0, -5.0, -1.0]), dtype=np.float64)
    p_o_max = np.array(rospy.get_param("~p_o_max", [10.0, 5.0, 1.0]), dtype=np.float64)
    rel_min = np.array(rospy.get_param("~rel_min", [-0.60, -0.60, -0.60]), dtype=np.float64)
    rel_max = np.array(rospy.get_param("~rel_max", [0.60, 0.60, 0.60]), dtype=np.float64)
    reach_min = float(rospy.get_param("~reach_min", 0.20))
    reach_max = float(rospy.get_param("~reach_max", 0.75))
    vo_min = np.array(rospy.get_param("~vo_min", [-0.05, -0.05, -0.02]), dtype=np.float64)
    vo_max = np.array(rospy.get_param("~vo_max", [0.05, 0.05, 0.02]), dtype=np.float64)


    fk_service = rospy.get_param("~fk_service", "/compute_fk")
    service_wait_timeout = float(rospy.get_param("~service_wait_timeout", 30.0))
    fk_client = FKClient(
        service=fk_service,
        ee_link=rospy.get_param("~ee_link", "panda_hand"),
        frame=rospy.get_param("~world_frame", "world"),
        timeout=service_wait_timeout,
    )

    object_odom_subscriber = ObjectOdomSubscriber()
    object_odom_wait_timeout = float(
        rospy.get_param("~object_odom_wait_timeout", service_wait_timeout)
    )
    if object_odom_wait_timeout <= 0.0:
        raise ValueError("~object_odom_wait_timeout must be positive")


    use_validity = as_bool(rospy.get_param("~use_state_validity", True))
    validity_svc = None
    if use_validity:
        service = rospy.get_param("~state_validity_service", "/check_state_validity")
        try:
            rospy.wait_for_service(service, timeout=10.0)
            validity_svc = rospy.ServiceProxy(service, GetStateValidity)
        except Exception as exc:
            rospy.logwarn("State validity unavailable; sampling q without collision filtering: %s", exc)
            use_validity = False

    if load_model:
        model, opt_state, loaded_meta = load_pretrain(pretrain_path)
        architecture = str(loaded_meta.get("architecture", "mlp")).lower()
    else:
        if architecture == "piratenet":
            model = init_piratenet_params(
                jax.random.PRNGKey(seed),
                in_dim=in_dim,
                hidden=hidden,
                blocks=pirate_blocks,
                fourier_scale=fourier_scale,
                input_min=np.concatenate([jmin, base_min, rel_min, vo_min, p_o_min, [0.0]]),
                input_max=np.concatenate([jmax, base_max, rel_max, vo_max, p_o_max, [T]]),
            )
        elif architecture == "mlp":
            model = init_mlp_params(jax.random.PRNGKey(seed), in_dim=in_dim, hidden=hidden, depth=depth)
        else:
            raise ValueError("~architecture must be either 'mlp' or 'piratenet'")
        opt_state = adam_init(model)

    train_perf_path = rospy.get_param(
        "~train_perf_path",
        "/root/catkin_ws/src/object_tracking/models/micro_g_train_perf_data.csv",
    )

    meta = {
        "format": "micro_g_dgm_v1",
        "in_dim": in_dim,
        "hidden": hidden,
        "depth": depth,
        "architecture": architecture,
        "pirate_blocks": pirate_blocks,
        "fourier_scale": fourier_scale,
        "physics_init": physics_init,
        "T": T,
        "state": "q,b,r,v_o,tau",
        "controls": "joint_velocity,base_velocity",
        "reach_min": reach_min,
        "reach_max": reach_max,
        "Qreach": Qreach,
        "Qreach_terminal": QreachT,
        "goal_tol": goal_tol,
        "goal_vel_tol": goal_vel_tol,
        "entry_guard_width": entry_guard_width,
        "entry_velocity_weight": entry_velocity_weight,
        "entry_condition": "position_and_derived_relative_velocity",
        "time_coordinate": "tau_is_remaining_time_terminal_at_zero",
        "first_exit": True,
        "grad_clip_norm": grad_clip_norm,
        "framework": "jax",
    }

    os.makedirs(os.path.dirname(train_perf_path), exist_ok=True)
    with open(train_perf_path, "a") as f:
        f.write("iter,loss_pde,loss_timeout,loss_goal,loss,elapsed_s\n")

    t0 = time.time()
    last_loss = 0.0
    physics_init_pending = physics_init and architecture == "piratenet" and not load_model
    log_every = int(rospy.get_param("~log_every", 50))
    for it in range(1, iters + 1):
        train_batch = make_training_batch(
            group=group,
            validity_svc=validity_svc,
            active_joints=active_joints,
            group_name=group_name,
            batch_size=batch,
            bt_size=bt,
            T=T,
            jmin=jmin,
            jmax=jmax,
            base_min=base_min,
            base_max=base_max,
            rel_min=rel_min,
            rel_max=rel_max,
            vo_min=vo_min,
            vo_max=vo_max,
            R_q_diag=R_q_diag,
            R_b_diag=R_b_diag,
            Qr=Qr,
            QrT=QrT,
            Qv=Qv,
            Qreach=Qreach,
            QreachT=QreachT,
            reach_min=reach_min,
            reach_max=reach_max,
            goal_tol=goal_tol,
            goal_vel_tol=goal_vel_tol,
            entry_guard_width=entry_guard_width,
            entry_velocity_weight=entry_velocity_weight,
            timeout_failure_cost=timeout_failure_cost,
            running_time_cost=running_time_cost,
            fk_client=fk_client,
            object_odom_subscriber=object_odom_subscriber,
            object_odom_wait_timeout=object_odom_wait_timeout,
            use_validity=use_validity,
        )
        if physics_init_pending:
            boundary_x = jnp.concatenate([
                build_input(
                    train_batch["q_t"], train_batch["b_t"], train_batch["r_t"],
                    train_batch["p_o_t"],
                    train_batch["v_o_t"], train_batch["tau_t"],
                ),
                build_input(
                    train_batch["q_g"], train_batch["b_g"], train_batch["r_g"],
                    train_batch["p_o_g"], train_batch["v_o_g"], train_batch["tau_g"],
                ),
            ], axis=0)
            boundary_targets = jnp.concatenate([train_batch["phi_t"], train_batch["phi_g"]])
            model = fit_piratenet_output_lstsq(model, boundary_x, boundary_targets)
            opt_state = adam_init(model)
            physics_init_pending = False
            rospy.loginfo("Initialized PirateNet output layer from timeout and goal boundaries")
        model, opt_state, loss, loss_pde, loss_timeout, loss_goal, loss_distance = train_step(
            model, opt_state, train_batch, lr, Cpd,  Ctr, Cd, Cgoal, grad_clip_norm
        )
        last_loss = float(loss)

        if it % log_every == 0:
            elapsed = time.time() - t0
            save_checkpoint(out_path, model, opt_state, meta=meta, loss=last_loss)
            rospy.loginfo(
                "micro_g iter=%d pde=%.6f timeout=%.6f goal=%.6f distance=%.6f loss=%.6f elapsed=%.1fs",
                it, float(loss_pde), float(loss_timeout), float(loss_goal), float(loss_distance), last_loss, elapsed,
            )
            with open(train_perf_path, "a") as f:
                f.write(
                    f"{it},{float(loss_pde)},{float(loss_timeout)},{float(loss_goal)},{float(loss_distance)},{last_loss},{elapsed}\n"
                )

    save_checkpoint(out_path, model, opt_state, meta=meta, loss=last_loss)
    rospy.loginfo("Saved micro-g DGM checkpoint: %s", out_path)


if __name__ == "__main__":
    main()
