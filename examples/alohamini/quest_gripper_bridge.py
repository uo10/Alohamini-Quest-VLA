"""
quest_gripper_bridge.py

单 trigger 增量式夹爪控制：
- 右 trigger 往下按得更深：夹爪继续闭合
- 右 trigger 往回松：夹爪继续张开
- trigger 保持在某个角度不动：夹爪目标保持不动
- 碰到物体时限制目标不要远小于实际位置，避免一直硬顶导致过流

重要：
1. 本脚本只控制一个明确的 gripper_key，不控制机械臂大关节。
2. action 基于当前 observation 全量构造，只覆盖 gripper_key。
3. 如果 action key 和 observation key 不一致，直接报错，不用 0 填充。
4. 推荐先用保守范围测试，例如 close_limit=0, open_limit=50。
5. 你已标定完全闭合约为 -20，但夹物体不建议一开始就用 -20，可逐步放开。

运行前先启动 host：
python -m lerobot.robots.alohamini.lekiwi_host --robot_model alohamini2

典型运行：
python examples/alohamini/quest_gripper_bridge.py \
  --listen-host 0.0.0.0 \
  --listen-port 5005 \
  --remote-ip 127.0.0.1 \
  --robot-model alohamini2 \
  --gripper-key arm_right_gripper.pos \
  --trigger-key r_trigger \
  --fps 10 \
  --close-limit 0 \
  --open-limit 50 \
  --hold-margin 2.0
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import time
from typing import Any, Dict, Optional, Tuple

from lerobot.robots.alohamini import LeKiwiClient, LeKiwiClientConfig


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def get_float(payload: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = float(payload.get(key, default))
        if not math.isfinite(value):
            return default
        return value
    except Exception:
        return default


def make_robot_config(remote_ip: str, robot_model: str):
    """
    兼容不同版本的 LeKiwiClientConfig。
    """
    try:
        return LeKiwiClientConfig(
            remote_ip=remote_ip,
            id="quest_gripper_bridge",
            robot_model=robot_model,
        )
    except TypeError:
        return LeKiwiClientConfig(
            remote_ip=remote_ip,
            id="quest_gripper_bridge",
        )


def build_safe_action_from_observation(robot, obs: Dict[str, Any]) -> Dict[str, float]:
    """
    从当前 observation 构造完整 action，只覆盖夹爪字段。

    不允许缺失字段用 0.0 填充，否则可能导致肩、肘、腕关节突然回零。
    """
    action: Dict[str, float] = {}
    missing = []

    for key in robot.action_features.keys():
        if key not in obs:
            missing.append(key)
        else:
            try:
                action[key] = float(obs[key])
            except Exception as exc:
                raise RuntimeError(
                    f"Observation value for key '{key}' is not numeric: {obs[key]}"
                ) from exc

    if missing:
        raise RuntimeError(
            "Action/observation keys mismatch. Refuse to fill missing keys with 0.0. "
            f"Missing keys: {missing}"
        )

    # 不让桥接脚本控制底盘
    for key in ("x.vel", "y.vel", "theta.vel"):
        if key in action:
            action[key] = 0.0

    return action


class SingleTriggerDeltaGripperController:
    """
    单 trigger 增量控制器。

    约定：
    - gripper value 越小，夹爪越闭合；
    - gripper value 越大，夹爪越张开；
    - trigger 从小变大：闭合；
    - trigger 从大变小：张开；
    - trigger 不变：target 不变。

    防过流思路：
    - 闭合时，target 不允许比 actual_pos 小太多；
      也就是最多维持 actual_pos - hold_margin 的轻微夹紧。
    - 如果能读到电流且电流过高，target 立刻向打开方向松一点。
    """

    def __init__(
        self,
        close_limit: float,
        open_limit: float,
        trigger_gain: float,
        delta_deadzone: float,
        hold_margin: float,
        current_limit_ma: float,
        relax_step: float,
    ) -> None:
        self.close_limit = float(close_limit)
        self.open_limit = float(open_limit)
        self.trigger_gain = float(trigger_gain)
        self.delta_deadzone = float(delta_deadzone)
        self.hold_margin = float(hold_margin)
        self.current_limit_ma = float(current_limit_ma)
        self.relax_step = float(relax_step)

        if self.close_limit > self.open_limit:
            raise ValueError("close_limit must be <= open_limit")
        if self.trigger_gain <= 0:
            raise ValueError("trigger_gain must be positive")

        self.target: Optional[float] = None
        self.last_trigger: Optional[float] = None

    def reset(self, actual_pos: float, trigger_value: float) -> None:
        self.target = clamp(float(actual_pos), self.close_limit, self.open_limit)
        self.last_trigger = clamp(float(trigger_value), 0.0, 1.0)

    def update(
        self,
        trigger_value: float,
        actual_pos: float,
        current_ma: Optional[float] = None,
    ) -> Tuple[float, float]:
        trigger_value = clamp(float(trigger_value), 0.0, 1.0)
        actual_pos = float(actual_pos)

        if self.target is None or self.last_trigger is None:
            self.reset(actual_pos=actual_pos, trigger_value=trigger_value)
            return self.target, 0.0

        # 电流保护：电流偏高时稍微打开
        if current_ma is not None and math.isfinite(float(current_ma)):
            if float(current_ma) >= self.current_limit_ma:
                self.target = min(self.open_limit, self.target + self.relax_step)
                self.last_trigger = trigger_value
                return self.target, 0.0

        delta_trigger = trigger_value - self.last_trigger
        self.last_trigger = trigger_value

        if abs(delta_trigger) < self.delta_deadzone:
            # trigger 保持在某个角度：target 不变
            return self.target, 0.0

        # delta_trigger > 0：手指继续按下，夹爪闭合，value 变小
        if delta_trigger > 0:
            proposed_target = self.target - self.trigger_gain * delta_trigger

            # 接触/夹持保护：
            # 如果物体挡住，actual_pos 会比 target 更大。
            # 不允许 target 无限小于 actual_pos，只给 hold_margin 的夹持余量。
            contact_limited_target = actual_pos - self.hold_margin
            proposed_target = max(proposed_target, contact_limited_target)

            self.target = clamp(proposed_target, self.close_limit, self.open_limit)

        # delta_trigger < 0：手指松开，夹爪张开，value 变大
        else:
            proposed_target = self.target + self.trigger_gain * (-delta_trigger)
            self.target = clamp(proposed_target, self.close_limit, self.open_limit)

        return self.target, delta_trigger


def find_current_value(obs: Dict[str, Any], current_key: Optional[str]) -> Optional[float]:
    if not current_key:
        return None
    if current_key not in obs:
        print(f"[WARN] current_key '{current_key}' not found; current protection disabled.")
        return None
    try:
        value = float(obs[current_key])
        if not math.isfinite(value):
            return None
        return value
    except Exception:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-trigger Quest/Unity UDP -> AlohaMini gripper bridge")

    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=5005)

    parser.add_argument("--remote-ip", default="127.0.0.1")
    parser.add_argument("--robot-model", default="alohamini2")

    parser.add_argument(
        "--gripper-key",
        default="arm_right_wrist_roll.pos",
        help="你手动确认过的真实夹爪 action/observation key。",
    )
    parser.add_argument(
        "--trigger-key",
        default="r_trigger",
        help="用于控制夹爪的单个 trigger 字段，例如 r_trigger 或 l_trigger。",
    )
    parser.add_argument(
        "--current-key",
        default=None,
        help="可选：夹爪电流 observation key。如果不知道就不填。",
    )

    parser.add_argument("--fps", type=float, default=10.0)

    parser.add_argument("--close-limit", type=float, default=0.0)
    parser.add_argument("--open-limit", type=float, default=50.0)
    parser.add_argument(
        "--trigger-gain",
        type=float,
        default=None,
        help="trigger 从 0 到 1 变化时，夹爪目标变化多少。默认 open_limit - close_limit。",
    )
    parser.add_argument("--delta-deadzone", type=float, default=0.01)
    parser.add_argument(
        "--hold-margin",
        type=float,
        default=2.0,
        help="夹到物体后，target 最多比 actual_pos 再小多少，用来提供轻微夹持力。",
    )

    parser.add_argument("--current-limit-ma", type=float, default=1500.0)
    parser.add_argument("--relax-step", type=float, default=3.0)

    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--print-keys", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    trigger_gain = args.trigger_gain
    if trigger_gain is None:
        trigger_gain = abs(args.open_limit - args.close_limit)

    period = 1.0 / max(args.fps, 0.1)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.listen_host, args.listen_port))
    sock.settimeout(0.2)

    print(f"[UDP] Listening on {args.listen_host}:{args.listen_port}")
    print("[CTRL] Single-trigger delta mode")
    print(f"[CTRL] trigger_key={args.trigger_key}")
    print(f"[CTRL] gripper_key={args.gripper_key}")
    print(f"[CTRL] close_limit={args.close_limit}, open_limit={args.open_limit}, trigger_gain={trigger_gain}")
    print(f"[CTRL] hold_margin={args.hold_margin}, delta_deadzone={args.delta_deadzone}")
    print(f"[MODE] dry_run={args.dry_run}")

    robot = None
    initial_actual = args.open_limit
    initial_trigger = 0.0

    if not args.dry_run:
        cfg = make_robot_config(args.remote_ip, args.robot_model)
        robot = LeKiwiClient(cfg)
        print("[ROBOT] Connecting to LeKiwi host...")
        robot.connect()
        print("[ROBOT] Connected.")

        obs = robot.get_observation()

        if args.print_keys:
            print("\n=== ACTION FEATURES ===")
            for k in robot.action_features.keys():
                print(k)
            print("\n=== OBSERVATION KEYS ===")
            for k in obs.keys():
                print(k, "=", obs[k])
            print("=" * 60)

        if args.gripper_key not in robot.action_features:
            print("[ERROR] gripper_key is not in robot.action_features.")
            print("Available action keys:")
            for k in robot.action_features.keys():
                print("  ", k)
            robot.disconnect()
            raise SystemExit(1)

        if args.gripper_key not in obs:
            print("[ERROR] gripper_key is not in observation keys.")
            print("Available observation keys:")
            for k in obs.keys():
                print("  ", k)
            robot.disconnect()
            raise SystemExit(1)

        initial_actual = float(obs[args.gripper_key])
        print(f"[ROBOT] Initial gripper pos: {initial_actual:.3f}")

    controller = SingleTriggerDeltaGripperController(
        close_limit=args.close_limit,
        open_limit=args.open_limit,
        trigger_gain=trigger_gain,
        delta_deadzone=args.delta_deadzone,
        hold_margin=args.hold_margin,
        current_limit_ma=args.current_limit_ma,
        relax_step=args.relax_step,
    )

    latest_payload: Optional[Dict[str, Any]] = None
    latest_addr: Optional[Tuple[str, int]] = None
    last_send = 0.0

    try:
        while True:
            try:
                data, addr = sock.recvfrom(65535)
                payload = json.loads(data.decode("utf-8"))
                if isinstance(payload, dict):
                    latest_payload = payload
                    latest_addr = addr
            except socket.timeout:
                pass
            except Exception as exc:
                print("[UDP][WARN]", exc)
                continue

            if latest_payload is None:
                continue

            now = time.time()
            if now - last_send < period:
                continue
            last_send = now

            trigger = get_float(latest_payload, args.trigger_key, 0.0)

            if args.dry_run:
                fake_actual = controller.target if controller.target is not None else initial_actual
                target, delta = controller.update(
                    trigger_value=trigger,
                    actual_pos=fake_actual,
                    current_ma=None,
                )
                print(
                    f"[DRY] from={latest_addr} "
                    f"trigger={trigger:.3f}, delta={delta:+.3f}, target={target:.3f}"
                )
                continue

            assert robot is not None
            obs = robot.get_observation()
            action = build_safe_action_from_observation(robot, obs)

            actual_pos = float(obs[args.gripper_key])
            current_ma = find_current_value(obs, args.current_key)

            target, delta = controller.update(
                trigger_value=trigger,
                actual_pos=actual_pos,
                current_ma=current_ma,
            )

            action[args.gripper_key] = float(target)
            robot.send_action(action)

            current_text = "None" if current_ma is None else f"{current_ma:.1f}"
            print(
                f"[SEND] from={latest_addr} "
                f"trigger={trigger:.3f}, delta={delta:+.3f}, "
                f"actual={actual_pos:.3f}, target={target:.3f}, current_ma={current_text}"
            )

    except KeyboardInterrupt:
        print("\n[EXIT] KeyboardInterrupt")
    finally:
        try:
            sock.close()
        except Exception:
            pass

        if robot is not None:
            try:
                if robot.is_connected:
                    robot.disconnect()
                    print("[ROBOT] Disconnected.")
            except Exception:
                pass


if __name__ == "__main__":
    main()
