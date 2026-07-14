
#!/usr/bin/env bash

set -e



cd /nvme/lerobot_alohamini

rm -f /tmp/alohamini_estop

mkdir -p logs/safety



python examples/alohamini/quest_arm_safe_bridge.py \

  --listen-host 0.0.0.0 \

  --listen-port 5005 \

  --remote-ip 127.0.0.1 \

  --robot-model alohamini2 \

  --hand left \

  --fps 14 \

  --udp-timeout 0.5 \

  --estop-file /tmp/alohamini_estop \

  --pos-scale 70 \

  --rot-scale 200 \

  --wrist-flex-axis pitch \

  --wrist-yaw-axis yaw \

  --wrist-roll-axis roll \

  --safe-pan 50 \

  --safe-lift 45 \

  --safe-elbow 45 \

  --safe-wrist-flex 45 \

  --safe-wrist-yaw 12 \

  --safe-wrist-roll 20 \

  --max-step-arm 1.5 \

  --max-step-wrist 1.5 \

  --max-step-wrist-roll 0.9 \

  --sign-pan 1 \

  --sign-lift 1 \

  --sign-elbow 1 \

  --sign-wrist-flex 1 \ 

  --sign-wrist-yaw 1 \ 

  --sign-wrist-roll 1 \ 

  2>&1 | tee "logs/safety/left_arm_$(date +%Y%m%d_%H%M%S).log"

