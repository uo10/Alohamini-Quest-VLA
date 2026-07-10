from lerobot.robots.alohamini import LeKiwiClient, LeKiwiClientConfig

cfg = LeKiwiClientConfig(
    remote_ip="127.0.0.1",
    id="inspect_action_keys",
    robot_model="alohamini2",
)

robot = LeKiwiClient(cfg)
robot.connect()

print("\n=== ACTION FEATURES ===")
for k in robot.action_features.keys():
    print(k)

obs = robot.get_observation()

print("\n=== OBSERVATION KEYS ===")
for k in obs.keys():
    print(k, "=", obs[k])

robot.disconnect()
