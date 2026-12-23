"""Collect Piper episodes using running OpenPI and Robometer services."""

import argparse
import json
import math
import os
import re
import signal
import sys
import termios
import threading
import time
import tty
from contextlib import ExitStack
from pathlib import Path
from typing import get_type_hints

import numpy as np
import rospy

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from autodagger.collection.async_inference import AsyncInference
from autodagger.collection.clients import OpenpiClient
from autodagger.collection.core import PolicySwitcher, collect_label_for_policy
from autodagger.collection.monitor import AutomaticRobometerMonitor, local_monitor
from autodagger.collection.piper import AutoDAggerRecorder, AutoDAggerRosOperator
from autodagger.services.monitor import Settings
from inference.infer_async_ensemble import build_parser
from inference.utils import TASK_CONFIGS as PIPER_TASK_CONFIGS
from inference.utils import (
    check_keyboard_input,
    get_config,
    get_rollout_observation,
    handle_interactive_mode,
    process_action,
)

DEFAULT_CONFIG = ROOT / "autodagger" / "configs" / "config.json"
TASK_CONFIGS = {task: cfg for task, cfg in PIPER_TASK_CONFIGS.items() if task != "shared_defaults"}
POLICY_CLIENTS = {"openpi": OpenpiClient}
PLACEHOLDER = re.compile(r"<[A-Z0-9_]+>")

# Prompt, scorer URL and stall timeout come from the task and service endpoints.
MONITOR_FIELDS = {
    key: kind
    for key, kind in get_type_hints(Settings).items()
    if key not in {"prompt", "robometer_url", "failure_timeout"}
}
ENDPOINT = {"host": str, "port": int}
POLICY = {**ENDPOINT, "dashboard_port": int, "failure_timeout": float, "success_duration": float}


def _validate_section(name, settings, fields):
    unknown = settings.keys() - fields.keys()
    if unknown:
        raise ValueError(f"Unknown setting: {name}.{min(unknown)}")
    for key, kind in fields.items():
        value = settings.get(key)
        if kind is float:
            valid = type(value) in (float, int)
        elif kind in (list, tuple):
            valid = isinstance(value, (list, tuple))
        else:
            valid = type(value) is kind
        if not valid:
            raise TypeError(f"Invalid value for {name}.{key}: {value!r}")


def load_config(path=None, task=None):
    """Merge Piper defaults, JSON settings and the selected task profile in that order."""
    defaults = json.loads(DEFAULT_CONFIG.read_text())
    cfg = json.loads(Path(path).read_text()) if path else defaults.copy()
    if not isinstance(cfg, dict):
        raise TypeError("Collection config must be a JSON object")
    task = cfg.get("task") if task is None else task
    if not isinstance(task, str) or task not in TASK_CONFIGS:
        raise ValueError(f"Unknown task {task!r}. Check inference/task_configs.yaml")
    cfg["task"] = task
    profile = {}
    if "profiles" in cfg:
        profiles = cfg["profiles"]
        if not isinstance(profiles, dict) or not isinstance(profiles.get(task), dict):
            raise ValueError(f"Expected a JSON object at profiles.{task}")
        profile = profiles[task]
        cfg["output"] = profile.get("output")

    piper = {
        action.dest: action.default
        for action in build_parser()._actions
        if action.dest not in {"help", "task", "save_dir", "save_rollout", "model", "host", "port"}
    }
    defaults["collection"] = {**piper, **defaults.get("collection", {})}
    sections = {
        "student": POLICY,
        "teacher": POLICY,
        "robometer": ENDPOINT,
        "monitor": {**MONITOR_FIELDS, "dashboard_host": str},
        "collection": {
            **{key: type(value) for key, value in piper.items()},
            "robometer_poll_interval": float,
        },
    }
    for name, fields in sections.items():
        shared, overrides = cfg.get(name, {}), profile.get(name, {})
        if not isinstance(shared, dict) or not isinstance(overrides, dict):
            raise TypeError(f"{name} must be a JSON object")
        values = {**shared, **overrides}
        if "host" in fields and not ENDPOINT.keys() <= values.keys():
            raise ValueError(f"Set both {name}.host and {name}.port")
        cfg[name] = {**defaults.get(name, {}), **values}
        _validate_section(name, cfg[name], fields)
    return cfg


def publish_action(config, ros_operator, action):
    left, right = process_action(config["task"], action)
    if config["ctrl_type"] == "joint":
        ros_operator.follower_arm_publish(left, right)
    elif config["ctrl_type"] == "eef":
        ros_operator.follower_arm_pose_publish(left, right)
    else:
        raise ValueError(f"Unknown ctrl_type: {config['ctrl_type']}")
    return np.concatenate((left, right))


def build_policy_switcher(args, config, resources):
    def connect(role, model, host, port, dashboard_port, failure_timeout):
        settings = Settings(
            prompt=config["language_instruction"],
            robometer_url=args.robometer_url,
            failure_timeout=failure_timeout,
            **{key: getattr(args, key) for key in MONITOR_FIELDS},
        )
        print(f"Connecting to {role} at {host}:{port}")
        state = resources.enter_context(local_monitor(settings, args.dashboard_host, dashboard_port))
        return POLICY_CLIENTS[model](
            host=host,
            port=port,
            image_size=args.image_size,
            prompt=settings.prompt,
            monitor=state,
        )

    student = connect(
        "student", args.model, args.host, args.port, args.student_dashboard_port, args.student_failure_timeout
    )
    teacher = connect(
        "teacher",
        args.teacher_model,
        args.teacher_host,
        args.teacher_port,
        args.teacher_dashboard_port,
        args.teacher_failure_timeout,
    )
    return PolicySwitcher(student, teacher)


def model_inference(args, config, ros_operator, shutdown_event):
    with ExitStack() as resources:
        switcher = build_policy_switcher(args, config, resources)
        recorder = AutoDAggerRecorder(args, config)
        session = AsyncInference(args, config, ros_operator, shutdown_event, policy_switcher=switcher)
        command_lock = threading.Lock()
        monitor = AutomaticRobometerMonitor(
            switcher,
            ros_operator,
            command_lock,
            student_success_duration=args.student_success_duration,
            teacher_success_duration=args.teacher_success_duration,
            shutdown_event=shutdown_event,
            poll_interval=args.robometer_poll_interval,
        )
        session.start()
        resources.callback(session.stop)
        monitor.start()
        resources.callback(monitor.stop)

        def stopping():
            return shutdown_event.is_set() or rospy.is_shutdown()

        def check_faults():
            monitor.check_fault()
            session.check_fault()

        def start_phase():
            check_faults()
            switcher.active_policy.monitor.reset()
            monitor.set_phase(switcher.active_name)
            return session.prime(monitor.check_fault)

        def hold():
            with command_lock:
                if not ros_operator.stop_follower_arms():
                    raise RuntimeError("Could not hold both follower arms")

        def run_episode(task_time):
            if switcher.active_name != "student":
                switcher.switch_to("student")
            switcher.policies["teacher"].monitor.reset(standby=True)
            if not start_phase():
                return "quit"

            rate = rospy.Rate(args.publish_rate)
            step = 0
            while step < config["episode_len"] and not stopping():
                check_faults()
                outcome = monitor.outcome
                if outcome == "success":
                    print(f"Robometer confirmed {switcher.active_name} success.")
                    return "save" if switcher.active_name == "teacher" else "discard"
                if outcome == "failure":
                    if switcher.active_name == "teacher":
                        print("Teacher stalled. Discarding episode.")
                        return "discard"
                    print("Student stalled. Switching to Teacher.")
                    session.reset()
                    switcher.switch_to("teacher")
                    if not start_phase():
                        return "quit"
                    continue

                if check_keyboard_input() == " ":
                    monitor.set_phase("idle")
                    hold()
                    session.reset()
                    check_faults()
                    result, _ = handle_interactive_mode(task_time, policy_switcher=switcher)
                    if result == "quit":
                        return "quit"
                    if result == "reset":
                        return "discard"
                    # Never replay queued actions or reuse pre-pause scores, even on 'c'.
                    if not start_phase():
                        return "quit"
                    continue

                action = session.next_action()
                if action is None:
                    rate.sleep()
                    continue
                observation = get_rollout_observation(args, config, ros_operator)
                if observation is None:
                    rospy.logwarn("Observation unavailable, discarding episode")
                    return "discard"

                with command_lock:
                    check_faults()
                    if stopping():
                        return "quit"
                    if monitor.outcome is not None:
                        continue
                    published = publish_action(config, ros_operator, action)
                label = collect_label_for_policy(switcher.active_name)
                recorder.add_step(observation, published, collect_label=label)
                step += 1
                rate.sleep()

            if stopping():
                return "quit"
            print("Episode limit reached without confirmed Teacher success. Discarding.")
            return "discard"

        poses = config["left0"], config["right0"]
        try:
            ros_operator.follower_arm_publish_continuous(*poses)
            for role, policy in switcher.policies.items():
                print(f"Warming up the {role} policy server...")
                policy.warmup()
            input("Press enter to continue")
            task_time = time.time()
            ros_operator.follower_arm_publish_continuous(*poses)

            while not stopping():
                result = run_episode(task_time)
                monitor.set_phase("idle")
                if result == "quit" or stopping():
                    return
                session.reset()
                check_faults()
                if stopping():
                    return
                if result == "save":
                    recorder.save_episode()
                else:
                    recorder.reset()
                if stopping():
                    return
                hold()
                if stopping():
                    return
                ros_operator.follower_arm_publish_continuous(*poses)
                input("Episode reset. Press enter to start the next instruction")
                task_time = time.time()
        finally:
            shutdown_event.set()
            if not rospy.is_shutdown():
                with command_lock:
                    ros_operator.stop_follower_arms()


def validate_args(args, parser):
    if args.ctrl_type not in ("joint", "eef"):
        parser.error("collection.ctrl_type must be joint or eef")
    if args.camera not in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
        parser.error("monitor.camera must be cam_high, cam_left_wrist or cam_right_wrist")
    if (
        args.publish_rate <= 0
        or args.max_publish_step <= 0
        or len(args.image_size) != 2
        or not all(type(size) is int and size > 0 for size in args.image_size)
    ):
        parser.error("publish_rate, max_publish_step and image dimensions must be positive")
    if len(args.arm_steps_length) != 7 or not all(
        type(step) in (int, float) and math.isfinite(step) and step > 0 for step in args.arm_steps_length
    ):
        parser.error("arm_steps_length must be finite and positive")
    if args.exec_horizon < 1 or not 0 <= args.delay <= args.exec_horizon <= args.chunk_size:
        parser.error("Require a positive exec_horizon and 0 <= delay <= exec_horizon <= chunk_size")
    if args.min_smooth_steps < 1:
        parser.error("min_smooth_steps must be greater than or equal to 1")
    for name in (
        "teacher_success_duration",
        "student_success_duration",
        "robometer_poll_interval",
        "timeout",
        "student_failure_timeout",
        "teacher_failure_timeout",
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{name} must be finite and positive")
    if args.max_frames <= 0 or not math.isfinite(args.monitor_interval) or args.monitor_interval < 0:
        parser.error("max_frames must be positive and monitor_interval finite and nonnegative")
    if not 0 <= args.progress_epsilon <= 1 or not 0 <= args.success_threshold <= 1:
        parser.error("progress_epsilon and success_threshold must be in [0, 1]")
    if not all(0 <= port <= 65535 for port in (args.student_dashboard_port, args.teacher_dashboard_port)):
        parser.error("Dashboard ports must be in [0, 65535], with 0 disabling a dashboard")
    if args.host == args.teacher_host and args.port == args.teacher_port:
        parser.error("Student and Teacher policy ports must differ when both servers use the same host")
    if args.student_dashboard_port and args.student_dashboard_port == args.teacher_dashboard_port:
        parser.error("Both dashboards run on the collector and must use different ports")


def get_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, help="JSON settings (default: autodagger/configs/config.json)")
    parser.add_argument("--task", choices=TASK_CONFIGS, help="Override the configured task profile")
    parser.add_argument("--save_dir", help="Override the HDF5 output directory")
    parser.add_argument("--model", choices=POLICY_CLIENTS, default="openpi", help="Student model")
    parser.add_argument("--teacher_model", choices=POLICY_CLIENTS, default="openpi", help="Teacher model")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config, args.task)
        args.task = cfg["task"]
        output = args.save_dir if args.save_dir is not None else cfg.get("output")
        if not isinstance(output, str) or not output.strip() or PLACEHOLDER.search(output):
            parser.error("Set the collection output directory in the config or pass --save_dir")
        output = Path(output).expanduser().resolve()
        for name, profile in cfg.get("profiles", {}).items():
            if name == args.task or not isinstance(profile, dict):
                continue
            other = profile.get("output")
            if isinstance(other, str) and other.strip() and Path(other).expanduser().resolve() == output:
                parser.error(f"Use separate HDF5 output directories for {args.task} and {name}")
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    vars(args).update(cfg["monitor"])
    vars(args).update(cfg["collection"])
    args.save_dir = str(output)
    args.save_rollout = True
    args.host, args.port = cfg["student"]["host"], cfg["student"]["port"]
    args.teacher_host, args.teacher_port = cfg["teacher"]["host"], cfg["teacher"]["port"]
    args.robometer_url = f"http://{cfg['robometer']['host']}:{cfg['robometer']['port']}"
    for role in ("student", "teacher"):
        for key in ("dashboard_port", "success_duration", "failure_timeout"):
            setattr(args, f"{role}_{key}", cfg[role][key])
    validate_args(args, parser)
    return args


def main():
    # Keep loopback traffic local even with a system proxy.
    bypass = os.environ.get("no_proxy", os.environ.get("NO_PROXY", ""))
    os.environ["no_proxy"] = ",".join(filter(None, (bypass, "localhost", "127.0.0.1", "::1")))
    args = get_arguments()

    shutdown_event = threading.Event()
    config = get_config(args)
    ros_operator = AutoDAggerRosOperator(args, mode="inference")

    def on_sigint(signum, frame):
        shutdown_event.set()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, on_sigint)
    old_settings = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())
    try:
        model_inference(args, config, ros_operator, shutdown_event)
    except KeyboardInterrupt:
        rospy.signal_shutdown("SIGINT")
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)


if __name__ == "__main__":
    main()
