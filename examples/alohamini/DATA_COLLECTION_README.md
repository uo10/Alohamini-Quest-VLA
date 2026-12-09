AlohaMini + Quest 数据采集操作说明

适用对象：负责使用 Quest 遥操作 AlohaMini 并采集训练数据的同学项目目录：/nvme/lerobot_alohaminiConda 环境：lerobot_alohamini

1. 当前系统会记录什么

每次采集会同时记录：

左右机械臂关节状态；

左右夹爪状态和控制动作；

Quest 手柄原始 UDP 数据；

Bridge 实际发送给机器人的动作；

五路摄像头视频：forward、backward、chest、wrist_left、wrist_right；

时间戳、帧序号和安全状态；

LeRobot Dataset 格式的 Parquet 数据。

默认保存位置：

/nvme/alohamini_data/alohamini_quest_YYYYMMDD_HHMMSS/

2. 安全注意事项

开始采集前必须遵守：

机器人周围不得有人、线缆、桌椅或其他障碍物。

每次采集前，将双臂放到统一、安全的初始姿态。

当前程序启动时不自动复位，不要等待程序自动回到初始位。

第一次动作幅度要小，确认方向正确后再继续。

左侧腕部 ID6 是已知异常关节，系统不会通过 Quest 控制它；不要专门测试、拉扯或手动改变该关节。

未经项目负责人确认，不要操作升降轴，也不要做高速底盘运动。

达到边界、出现异响、明显卡顿或异常发热时，立即松开手柄使能键。

串口占用、USB 掉线取证和舵机保护寄存器的只读读回，见 `docs/project/现场排障手册.md`。

软件急停命令：

touch /tmp/alohamini_estop

急停触发后需要重启 Bridge 才能恢复。

3. Quest 热点和 UDP 配置

3.1 当前已经验证的网络配置

当前项目负责人的热点环境中：

Quest 内网 IP：192.168.137.87
Quest UDP 目的 IP：192.168.137.1
UDP 端口：5005
UDP delay：0.05 秒

说明：

192.168.137.87 是 Quest 连接热点后获得的地址；

192.168.137.1 是当前热点主机在该局域网中的地址；

Quest 应把 UDP 数据发送到 192.168.137.1:5005；

UDP 发送间隔设置为 0.05 s，对应约 20 Hz。

3.2 其他同学使用自己的热点

不要直接照抄 192.168.137.1。使用自己的热点时，应重新确认热点主机 IP。

Windows 查看热点网卡地址：

ipconfig

找到“移动热点”“本地连接”或相关虚拟网卡的 IPv4 地址。

Ubuntu 查看地址：

hostname -I

或：

ip addr

然后在 Quest/Unity 的 UDP 配置中设置：

Destination IP = 自己热点主机的内网 IP
Destination Port = 5005
UDP Delay = 0.05 s

Quest 必须连接到同一个热点。

3.3 UDP delay 必须配置

Quest 端不要在每一个 Unity Update() 中无间隔发送数据，也不要把 delay 设为 0。

无论配置项名称是 udpDelay、sendInterval 还是 sendDelay，都设置为：

0.05 s

建议范围：

推荐：0.05 s
可用：0.04～0.06 s
不要小于：0.03 s
不要大于：0.10 s

发送过快会增加 CPU、网络和机器人通信负载；发送过慢会产生明显控制延迟。

4. Quest 手柄操作说明

4.1 控制方式总览

Quest 操作

控制对象

作用

按住左手 Grip

左机械臂

启用左臂增量控制

按住右手 Grip

右机械臂

启用右臂增量控制

左手 Trigger

左夹爪

松开时张开，逐渐按下时逐渐闭合

右手 Trigger

右夹爪

松开时张开，逐渐按下时逐渐闭合

按住左摇杆按键（把左摇杆向下按）

移动底盘

启用底盘控制

左摇杆上下

移动底盘

前进 / 后退

左摇杆左右

移动底盘

左移 / 右移

右摇杆左右，同时按住左摇杆按键

移动底盘

原地左转 / 右转

按住右摇杆按键（把右摇杆向下按）

升降轴

启用升降控制

右摇杆上下，同时按住右摇杆按键

升降轴

上升 / 下降

注意：Grip 是手柄侧面的握把键，Trigger 是食指扳机键；“摇杆按键”是把摇杆本体垂直按下，而不是推动摇杆。

4.2 左右机械臂如何跟随手柄

左手柄控制左机械臂，右手柄控制右机械臂。两侧操作逻辑相同：

将手柄放在舒适位置；

按住对应侧的 Grip；

第一次按下 Grip 只会建立当前手柄参考姿态，机械臂不会突然跳动；

保持 Grip 按下，再平移或旋转手柄，机械臂才会按增量运动；

松开 Grip 后，程序会捕获机械臂当前真实位置并保持。

当前系统属于手柄增量映射到关节，不是机械臂末端与手柄完全一比一的位置跟随：

手柄动作

机械臂关节

手柄左右平移

肩部水平旋转 shoulder_pan

手柄上下平移

肩部抬升 shoulder_lift

手柄前后平移

肘关节弯曲 elbow_flex

像拧门把手一样滚转手柄（Roll）

腕部俯仰 wrist_flex

手柄朝左 / 朝右转向（Yaw）

腕部偏航 wrist_yaw

手柄前端向上 / 向下倾斜（Pitch）

腕部滚转 wrist_roll

需要重新调整手柄姿势、但不想让机械臂跟着动时：

先松开 Grip → 把手柄移到舒适位置 → 再次按住 Grip

不要按着 Grip 把手柄快速移回原位，否则机械臂也会产生反向运动。

左侧腕部 ID6 是已知异常关节，当前配置中左臂 wrist_roll 不接受 Quest 控制；左手柄做对应 Pitch 动作时，该关节不应运动。不要为了确认它是否工作而反复大幅转动手柄。

4.3 如何控制夹爪

夹爪只在对应侧 Grip 按住、该侧机械臂已经启用时响应 Trigger：

Trigger = 0：夹爪张开
逐渐按下 Trigger：夹爪逐渐闭合
Trigger 处于中间位置：夹爪保持相应开合程度

系统带有接触、堵转和端点卸力保护。夹到物体后不要继续反复猛按扳机，也不要长时间用最大闭合力挤压物体。需要放开时，逐渐松开 Trigger。

4.4 如何控制移动底盘

底盘采用“按住使能键才运动”的方式：

把左摇杆本体向下按住，即 l_stick_click；

左摇杆向上 / 向下：机器人前进 / 后退；

左摇杆向左 / 向右：机器人横向左移 / 右移；

保持左摇杆按键按下时，右摇杆向左 / 向右：机器人原地左转 / 右转；

松开左摇杆按键：底盘立即停止，不继续滑行。

摇杆中心附近设置了死区，轻微漂移不会让底盘自行运动。数据采集时先低幅推动摇杆，确认机器人周围没有障碍物后再继续。

4.5 如何控制升降轴

升降轴同样需要按住使能键：

把右摇杆本体向下按住，即 r_stick_click；

在保持右摇杆按键按下的同时，向上推动右摇杆：升降轴上升；

向下推动右摇杆：升降轴下降；

松开右摇杆按键：停止更新升降目标，并保持当前高度。

升降运动较慢且存在上下边界。未经项目负责人确认，不要测试极限位置；到达边界、出现异响或运动不顺畅时立即松开右摇杆按键。

4.6 底盘和升降互锁

左、右两个摇杆按键不能同时按下：

左摇杆按键 + 右摇杆按键同时按下
→ 底盘停止
→ 升降保持

这是防止误操作的安全互锁，不是程序故障。控制底盘时只按左摇杆按键，控制升降时只按右摇杆按键。

4.7 启动、超时和重新解锁

Bridge 刚启动时，先完全松开：

左 Grip、右 Grip、左摇杆按键、右摇杆按键

程序检测到所有使能键都已释放后才允许控制，防止启动瞬间机器人突然运动。

如果 Quest UDP 暂时中断：

双臂冻结并保持；

底盘立即停止；

升降保持当前目标；

UDP 恢复后不会立即重新运动。

恢复控制前，必须先完全松开左右 Grip 和两个摇杆按键，看到重新解锁日志后，再重新按下需要的使能键。

4.8 第一次操作推荐顺序

第一次使用该系统时，按下面顺序逐项测试，不要一上来同时控制全部机构：

1. 右臂小幅平移和旋转
2. 右夹爪开合
3. 左臂小幅平移和旋转
4. 左夹爪开合
5. 底盘小幅前后、横移和旋转
6. 经负责人确认后，小幅测试升降轴

每项确认方向、边界和通信都正常后，再开始正式数据采集。

5. 采集前检查

5.1 检查磁盘空间

df -h /nvme

五路视频会持续占用磁盘，不要在空间不足时开始长时间采集。

5.2 检查摄像头

ls -l /dev/v4l/by-id/ 2>/dev/null || true
ls -l /dev/v4l/by-path/ 2>/dev/null || true

五个摄像头应全部连接。

5.3 检查 Quest UDP

sudo tcpdump -ni any udp port 5005

操作 Quest 后应看到 UDP 数据包持续到达。按 Ctrl+C 结束 tcpdump。

6. 启动数据采集

需要两个终端。

6.1 终端一：启动 AlohaMini Host

cd /nvme/lerobot_alohamini_current_protection
conda activate lerobot_alohamini
export PYTHONPATH=/nvme/lerobot_alohamini_current_protection/src
export ALOHAMINI_CAMERA_CONFIG=/nvme/lerobot_alohamini/config/alohamini_cameras.json

python -c "import lerobot; print(lerobot.__file__)"

python -u -m lerobot.robots.alohamini.lekiwi_host \
  --robot_model alohamini2 \
  --left-port  /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B14113967-if00 \
  --right-port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B14033178-if00 \
  --camera-read-mode latest \
  --max-loop-freq 30 \
  --obs-publish-hz 20 \
  --current-diag-path /nvme/alohamini_data/diag/$(date +%F)_field1.jsonl \
  2>&1 | tee /tmp/host_$(date +%F)_field1.log

必须使用 by-id 串口路径，不要用 /dev/ttyACM*：重新插拔后编号会变。

左总线 = 5B14113967（ID 1–11，含底盘和升降）；右总线 = 5B14033178（ID 1–7）。

同一天多次运行请把命令里的 field1 改成 field2（或更后面的编号），避免覆盖诊断日志。

运行前确认 `python -c "import lerobot; print(lerobot.__file__)"` 指向协同工作树，
否则跑的是原目录的旧代码。

出现校准提示时，直接按 Enter 使用已有校准文件。

Host 正常启动后保持该终端运行，不要关闭。

6.2 终端二：启动 Quest Bridge、实时视频和数据记录

cd /nvme/lerobot_alohamini_current_protection
conda activate lerobot_alohamini
export PYTHONPATH=/nvme/lerobot_alohamini_current_protection/src
export ALOHAMINI_CAMERA_CONFIG=/nvme/lerobot_alohamini/config/alohamini_cameras.json

sudo fuser -k 5005/udp 2>/dev/null || true
rm -f /tmp/alohamini_estop
sleep 2

python -u examples/alohamini/quest_mobile_dual_arm_safe_bridge.py --fps 30

调试阶段先加 --no-record，确认五路相机稳定后再录正式数据。

正常启动后应看到类似：

[UDP] Listening on 0.0.0.0:5005
[ROBOT] Connected.
[VIDEO] 实时预览：http://<Ubuntu_IP>:8080
[RECORD] 数据集目录：/nvme/alohamini_data/alohamini_quest_...
[RECORD] 记录功能已启用

7. 检查五路实时画面

查询 Ubuntu IP：

hostname -I

在同一局域网浏览器中打开：

http://Ubuntu_IP:8080

检查：

五路画面都有图像；

名称和物理位置一致；

左右腕摄像头没有接反；

画面持续刷新；

没有长时间黑屏或冻结；

左腕画面可能存在少量黑边，这是尺寸规范化的正常现象。

检查预览帧数：

curl http://127.0.0.1:8080/health
sleep 3
curl http://127.0.0.1:8080/health

两次输出中的 frames 应增加。

8. 标准采集流程

8.1 一条数据只做一个任务

一个 episode 中只完成一个明确任务，例如：

拿起方块并放入盒子
抓取瓶子并放到指定位置
打开抽屉
将物体从左侧移动到右侧

不要在同一个 episode 中连续做多个无关任务。

8.2 推荐时间顺序

前 3～5 秒：保持不动，记录初始状态
中间阶段：完成一次完整任务
最后 2～3 秒：任务完成后保持不动

任务失败也不要中途慌乱重做。正常结束，并在采集日志中标记为失败样本。

8.3 操作原则

按住对应 Grip 后再控制机械臂；

松开 Grip 后机械臂保持当前目标；

Trigger 控制对应夹爪；

动作平稳、连续，不要突然大幅甩动；

夹取物体时不要长时间持续挤压；

每条数据尽量使用相同初始姿态；

不要遮挡腕部摄像头；

不要站在前后摄像头视野中。

9. 正常结束一次采集

任务完成后，在 Bridge 终端按：

Ctrl+C

随后必须等待：

[RECORD][CLOSE] 正在完成数据集……
[RECORD] 正在保存 episode 并编码五路视频……
[RECORD][OK] 已保存 ... 帧
[ROBOT] Disconnected.

看到 [RECORD][OK] 后，才可以关闭终端或开始下一次采集。

不要直接关闭终端、kill -9、关机或拔电源，否则可能留下：

frames = 0
finalized = false

这种数据不能作为完整训练数据使用。

10. 检查最新采集结果

SESSION="$(
  find /nvme/alohamini_data \
    -maxdepth 1 \
    -type d \
    -name 'alohamini_quest_*' \
  | sort \
  | tail -n 1
)"

echo "$SESSION"

10.1 检查会话信息

cat "$SESSION/meta/quest_session.json"

必须确认：

frames > 0
finalized = true

10.2 检查五路视频

find "$SESSION" -type f -name '*.mp4' | sort

echo "视频数量："
find "$SESSION" -type f -name '*.mp4' | wc -l

正常结果：

5

10.3 检查状态和动作数据

find "$SESSION" -type f -name '*.parquet' | sort

至少应存在一个 Parquet 文件。

10.4 检查 Quest 原始 UDP 数据

wc -l "$SESSION/meta/quest_raw.jsonl"

行数应大于 0。

11. 采集日志要求

每完成一个 episode，都应在采集记录表中填写：

字段

内容示例

session

alohamini_quest_20260725_192441

task

抓取红色方块并放入盒子

operator

张三

result

success / failure

initial_pose

标准初始位 A

object

红色方块

scene

桌面场景 1

notes

第一次夹取滑落，最终失败

finalized

true

video_count

5

失败数据也保留，但必须明确标记，不要混入成功数据。

12. 常见问题

12.1 Bridge 没有收到 Quest 数据

检查：

sudo tcpdump -ni any udp port 5005

再确认：

Quest 是否连接当前热点；

Quest UDP 目的 IP 是否为热点主机 IP；

端口是否为 5005；

UDP delay 是否为 0.05 s；

防火墙是否允许 UDP 5005；

是否有其他程序占用端口。

释放端口：

sudo fuser -k 5005/udp 2>/dev/null || true

12.2 Host 突然退出

先停止操作，不要立即重启机械臂。查看 Host 最后日志。

当前程序会对偶发机械臂通信错误进行容错；若连续失败后退出，应检查：

舵机串联线；

USB 串口适配器；

电源和供电压降；

左右臂电机接头；

系统 USB 日志。

dmesg -T | grep -Ei \
  "usb|ttyUSB|ttyACM|disconnect|reset|over-current" \
  | tail -n 120

12.3 数据显示 finalized=false

说明采集没有正常完成。这种目录不要作为正式训练数据。

mv "$SESSION" "${SESSION}_incomplete"

12.4 实时画面正常但操作有明显延迟

检查 Quest UDP delay 是否为：

0.05 s

同时确认 Quest 没有把数据发送到错误 IP，也不要同时运行多个 Bridge。

13. 每次采集前后的检查清单

采集前

Quest 已连接当前热点

Quest UDP 目的 IP 已改为当前热点主机 IP

UDP 端口为 5005

UDP delay 为 0.05 s

双臂处于统一安全初始位

周围没有障碍物

五路摄像头都有画面

/nvme 空间充足

Host 正常运行

Bridge 显示 [ROBOT] Connected

采集后

Bridge 使用 Ctrl+C 正常结束

出现 [RECORD][OK]

finalized=true

frames>0

MP4 数量为 5

Parquet 文件存在

quest_raw.jsonl 非空

已填写 success/failure 和备注

已将机器人恢复到安全姿态

14. 固定启动命令速查

Host：

cd /nvme/lerobot_alohamini_current_protection
conda activate lerobot_alohamini
export PYTHONPATH=/nvme/lerobot_alohamini_current_protection/src
export ALOHAMINI_CAMERA_CONFIG=/nvme/lerobot_alohamini/config/alohamini_cameras.json

python -u -m lerobot.robots.alohamini.lekiwi_host \
  --robot_model alohamini2 \
  --left-port  /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B14113967-if00 \
  --right-port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B14033178-if00 \
  --camera-read-mode latest \
  --max-loop-freq 30 \
  --obs-publish-hz 20 \
  --current-diag-path /nvme/alohamini_data/diag/$(date +%F)_field1.jsonl \
  2>&1 | tee /tmp/host_$(date +%F)_field1.log

Bridge：

cd /nvme/lerobot_alohamini_current_protection
conda activate lerobot_alohamini
export PYTHONPATH=/nvme/lerobot_alohamini_current_protection/src
export ALOHAMINI_CAMERA_CONFIG=/nvme/lerobot_alohamini/config/alohamini_cameras.json

sudo fuser -k 5005/udp 2>/dev/null || true
rm -f /tmp/alohamini_estop
sleep 2

python -u examples/alohamini/quest_mobile_dual_arm_safe_bridge.py --fps 30

急停：

touch /tmp/alohamini_estop

实时预览：

http://Ubuntu_IP:8080

数据目录：

/nvme/alohamini_data/