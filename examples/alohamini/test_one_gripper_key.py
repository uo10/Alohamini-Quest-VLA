import time
from lerobot.robots.alohamini import LeKiwiClient, LeKiwiClientConfig

KEY = "arm_right_wrist_roll.pos"   # 如果不对，改成你 inspect 出来的真实 key

cfg = LeKiwiClientConfig(
    remote_ip="127.0.0.1",
    id="test_one_gripper_key",
    robot_model="alohamini2",
)

robot = LeKiwiClient(cfg)
robot.connect()

print("Connected.")
print("Testing key:", KEY)

obs = robot.get_observation()

print("Current value:", obs.get(KEY, "MISSING"))

if KEY not in robot.action_features:
    print("ERROR: key not in action_features")
    print("Available action keys:")
    for k in robot.action_features.keys():
        print(k)
    robot.disconnect()
    raise SystemExit

# 关键：先尽量用 observation 保持当前所有关节
action = {}
for k in robot.action_features.keys():
    if k in obs:
        action[k] = float(obs[k])
    else:
        print("WARNING: action key not found in obs:", k)
        action[k] = 0.0

base = float(obs.get(KEY, 50.0))
targets = [base, base + 5, base, base - 5, base]

for v in targets:
    action[KEY] = float(v)
    print("send", KEY, "=", v)
    robot.send_action(action)
    time.sleep(1.0)

robot.disconnect()
print("Done.")
