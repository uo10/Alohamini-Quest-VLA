import time
from lerobot.robots.alohamini import LeKiwiClient, LeKiwiClientConfig

# 改成你确认过的真实夹爪 key
KEY = "arm_right_wrist_roll.pos"

# 先保守扫 0~100
TEST_VALUES = [-20, 100, 120, 130, 140, 150, 160, 170, 180, 190, 200]

cfg = LeKiwiClientConfig(
    remote_ip="127.0.0.1",
    id="gripper_sweep_test",
    robot_model="alohamini2",
)

robot = LeKiwiClient(cfg)
robot.connect()

print("Connected.")
print("Testing key:", KEY)

obs = robot.get_observation()

if KEY not in robot.action_features:
    print("ERROR: key not in action_features")
    print("Available action keys:")
    for k in robot.action_features.keys():
        print(k)
    robot.disconnect()
    raise SystemExit

def build_hold_action():
    obs = robot.get_observation()
    action = {}

    missing = []
    for k in robot.action_features.keys():
        if k not in obs:
            missing.append(k)
        else:
            action[k] = float(obs[k])

    if missing:
        print("Missing keys in observation:", missing)
        robot.disconnect()
        raise RuntimeError("Do not continue. Action/observation keys mismatch.")

    # 保证底盘不动
    for k in ("x.vel", "y.vel", "theta.vel"):
        if k in action:
            action[k] = 0.0

    return action

try:
    for v in TEST_VALUES:
        action = build_hold_action()
        action[KEY] = float(v)

        input(f"\n准备发送 {KEY} = {v}，确认机械臂周围安全后按 Enter...")
        print("send", KEY, "=", v)

        robot.send_action(action)
        time.sleep(1.0)

except KeyboardInterrupt:
    print("\nStopped.")

finally:
    robot.disconnect()
    print("Disconnected.")
