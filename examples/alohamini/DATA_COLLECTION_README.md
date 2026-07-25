# AlohaMini + Quest 数据采集操作说明

> 适用对象：负责使用 Quest 遥操作 AlohaMini 并采集训练数据的同学  
> 项目目录：`/nvme/lerobot_alohamini`  
> Conda 环境：`lerobot_alohamini`

---

## 1. 当前系统会记录什么

每次采集会同时记录：

- 左右机械臂关节状态；
- 左右夹爪状态和控制动作；
- Quest 手柄原始 UDP 数据；
- Bridge 实际发送给机器人的动作；
- 五路摄像头视频：`forward`、`backward`、`chest`、`wrist_left`、`wrist_right`；
- 时间戳、帧序号和安全状态；
- LeRobot Dataset 格式的 Parquet 数据。

默认保存位置：

```text
/nvme/alohamini_data/alohamini_quest_YYYYMMDD_HHMMSS/
```

---

## 2. 安全注意事项

开始采集前必须遵守：

1. 机器人周围不得有人、线缆、桌椅或其他障碍物。
2. 每次采集前，将双臂放到统一、安全的初始姿态。
3. 当前程序启动时**不自动复位**，不要等待程序自动回到初始位。
4. 第一次动作幅度要小，确认方向正确后再继续。
5. 左侧腕部 ID6 是已知异常关节，系统不会通过 Quest 控制它；不要专门测试、拉扯或手动改变该关节。
6. 未经项目负责人确认，不要操作升降轴，也不要做高速底盘运动。
7. 达到边界、出现异响、明显卡顿或异常发热时，立即松开手柄使能键。
8. 软件急停命令：

```bash
touch /tmp/alohamini_estop
```

急停触发后需要重启 Bridge 才能恢复。

---

## 3. Quest 热点和 UDP 配置

### 3.1 当前已经验证的网络配置

当前项目负责人的热点环境中：

```text
Quest 内网 IP：192.168.137.87
Quest UDP 目的 IP：192.168.137.1
UDP 端口：5005
UDP delay：0.05 秒
```

说明：

- `192.168.137.87` 是 Quest 连接热点后获得的地址；
- `192.168.137.1` 是当前热点主机在该局域网中的地址；
- Quest 应把 UDP 数据发送到 `192.168.137.1:5005`；
- UDP 发送间隔设置为 `0.05 s`，对应约 `20 Hz`。

### 3.2 其他同学使用自己的热点

不要直接照抄 `192.168.137.1`。使用自己的热点时，应重新确认热点主机 IP。

Windows 查看热点网卡地址：

```powershell
ipconfig
```

找到“移动热点”“本地连接”或相关虚拟网卡的 IPv4 地址。

Ubuntu 查看地址：

```bash
hostname -I
```

或：

```bash
ip addr
```

然后在 Quest/Unity 的 UDP 配置中设置：

```text
Destination IP = 自己热点主机的内网 IP
Destination Port = 5005
UDP Delay = 0.05 s
```

Quest 必须连接到同一个热点。

### 3.3 UDP delay 必须配置

Quest 端不要在每一个 Unity `Update()` 中无间隔发送数据，也不要把 delay 设为 `0`。

无论配置项名称是 `udpDelay`、`sendInterval` 还是 `sendDelay`，都设置为：

```text
0.05 s
```

建议范围：

```text
推荐：0.05 s
可用：0.04～0.06 s
不要小于：0.03 s
不要大于：0.10 s
```

发送过快会增加 CPU、网络和机器人通信负载；发送过慢会产生明显控制延迟。

---

## 4. 采集前检查

### 4.1 检查磁盘空间

```bash
df -h /nvme
```

五路视频会持续占用磁盘，不要在空间不足时开始长时间采集。

### 4.2 检查摄像头

```bash
ls -l /dev/v4l/by-id/ 2>/dev/null || true
ls -l /dev/v4l/by-path/ 2>/dev/null || true
```

五个摄像头应全部连接。

### 4.3 检查 Quest UDP

```bash
sudo tcpdump -ni any udp port 5005
```

操作 Quest 后应看到 UDP 数据包持续到达。按 `Ctrl+C` 结束 `tcpdump`。

---

## 5. 启动数据采集

需要两个终端。

### 5.1 终端一：启动 AlohaMini Host

```bash
cd /nvme/lerobot_alohamini
conda activate lerobot_alohamini

python -u -m lerobot.robots.alohamini.lekiwi_host \
  --robot_model alohamini2
```

出现校准提示时，直接按 `Enter` 使用已有校准文件。

Host 正常启动后保持该终端运行，不要关闭。

### 5.2 终端二：启动 Quest Bridge、实时视频和数据记录

```bash
cd /nvme/lerobot_alohamini
conda activate lerobot_alohamini

sudo fuser -k 5005/udp 2>/dev/null || true
rm -f /tmp/alohamini_estop
sleep 2

python -u examples/alohamini/quest_mobile_dual_arm_safe_bridge.py
```

正常启动后应看到类似：

```text
[UDP] Listening on 0.0.0.0:5005
[ROBOT] Connected.
[VIDEO] 实时预览：http://<Ubuntu_IP>:8080
[RECORD] 数据集目录：/nvme/alohamini_data/alohamini_quest_...
[RECORD] 记录功能已启用
```

---

## 6. 检查五路实时画面

查询 Ubuntu IP：

```bash
hostname -I
```

在同一局域网浏览器中打开：

```text
http://Ubuntu_IP:8080
```

检查：

- 五路画面都有图像；
- 名称和物理位置一致；
- 左右腕摄像头没有接反；
- 画面持续刷新；
- 没有长时间黑屏或冻结；
- 左腕画面可能存在少量黑边，这是尺寸规范化的正常现象。

检查预览帧数：

```bash
curl http://127.0.0.1:8080/health
sleep 3
curl http://127.0.0.1:8080/health
```

两次输出中的 `frames` 应增加。

---

## 7. 标准采集流程

### 7.1 一条数据只做一个任务

一个 episode 中只完成一个明确任务，例如：

```text
拿起方块并放入盒子
抓取瓶子并放到指定位置
打开抽屉
将物体从左侧移动到右侧
```

不要在同一个 episode 中连续做多个无关任务。

### 7.2 推荐时间顺序

```text
前 3～5 秒：保持不动，记录初始状态
中间阶段：完成一次完整任务
最后 2～3 秒：任务完成后保持不动
```

任务失败也不要中途慌乱重做。正常结束，并在采集日志中标记为失败样本。

### 7.3 操作原则

- 按住对应 Grip 后再控制机械臂；
- 松开 Grip 后机械臂保持当前目标；
- Trigger 控制对应夹爪；
- 动作平稳、连续，不要突然大幅甩动；
- 夹取物体时不要长时间持续挤压；
- 每条数据尽量使用相同初始姿态；
- 不要遮挡腕部摄像头；
- 不要站在前后摄像头视野中。

---

## 8. 正常结束一次采集

任务完成后，在 **Bridge 终端**按：

```text
Ctrl+C
```

随后必须等待：

```text
[RECORD][CLOSE] 正在完成数据集……
[RECORD] 正在保存 episode 并编码五路视频……
[RECORD][OK] 已保存 ... 帧
[ROBOT] Disconnected.
```

看到 `[RECORD][OK]` 后，才可以关闭终端或开始下一次采集。

不要直接关闭终端、`kill -9`、关机或拔电源，否则可能留下：

```text
frames = 0
finalized = false
```

这种数据不能作为完整训练数据使用。

---

## 9. 检查最新采集结果

```bash
SESSION="$(
  find /nvme/alohamini_data \
    -maxdepth 1 \
    -type d \
    -name 'alohamini_quest_*' \
  | sort \
  | tail -n 1
)"

echo "$SESSION"
```

### 9.1 检查会话信息

```bash
cat "$SESSION/meta/quest_session.json"
```

必须确认：

```text
frames > 0
finalized = true
```

### 9.2 检查五路视频

```bash
find "$SESSION" -type f -name '*.mp4' | sort

echo "视频数量："
find "$SESSION" -type f -name '*.mp4' | wc -l
```

正常结果：

```text
5
```

### 9.3 检查状态和动作数据

```bash
find "$SESSION" -type f -name '*.parquet' | sort
```

至少应存在一个 Parquet 文件。

### 9.4 检查 Quest 原始 UDP 数据

```bash
wc -l "$SESSION/meta/quest_raw.jsonl"
```

行数应大于 0。

---

## 10. 采集日志要求

每完成一个 episode，都应在采集记录表中填写：

| 字段 | 内容示例 |
|---|---|
| session | `alohamini_quest_20260725_192441` |
| task | 抓取红色方块并放入盒子 |
| operator | 张三 |
| result | success / failure |
| initial_pose | 标准初始位 A |
| object | 红色方块 |
| scene | 桌面场景 1 |
| notes | 第一次夹取滑落，最终失败 |
| finalized | true |
| video_count | 5 |

失败数据也保留，但必须明确标记，不要混入成功数据。

---

## 11. 常见问题

### 11.1 Bridge 没有收到 Quest 数据

检查：

```bash
sudo tcpdump -ni any udp port 5005
```

再确认：

- Quest 是否连接当前热点；
- Quest UDP 目的 IP 是否为热点主机 IP；
- 端口是否为 `5005`；
- UDP delay 是否为 `0.05 s`；
- 防火墙是否允许 UDP 5005；
- 是否有其他程序占用端口。

释放端口：

```bash
sudo fuser -k 5005/udp 2>/dev/null || true
```

### 11.2 Host 突然退出

先停止操作，不要立即重启机械臂。查看 Host 最后日志。

当前程序会对偶发机械臂通信错误进行容错；若连续失败后退出，应检查：

- 舵机串联线；
- USB 串口适配器；
- 电源和供电压降；
- 左右臂电机接头；
- 系统 USB 日志。

```bash
dmesg -T | grep -Ei \
  "usb|ttyUSB|ttyACM|disconnect|reset|over-current" \
  | tail -n 120
```

### 11.3 数据显示 `finalized=false`

说明采集没有正常完成。这种目录不要作为正式训练数据。

```bash
mv "$SESSION" "${SESSION}_incomplete"
```

### 11.4 实时画面正常但操作有明显延迟

检查 Quest UDP delay 是否为：

```text
0.05 s
```

同时确认 Quest 没有把数据发送到错误 IP，也不要同时运行多个 Bridge。

---

## 12. 每次采集前后的检查清单

### 采集前

- [ ] Quest 已连接当前热点
- [ ] Quest UDP 目的 IP 已改为当前热点主机 IP
- [ ] UDP 端口为 5005
- [ ] UDP delay 为 0.05 s
- [ ] 双臂处于统一安全初始位
- [ ] 周围没有障碍物
- [ ] 五路摄像头都有画面
- [ ] `/nvme` 空间充足
- [ ] Host 正常运行
- [ ] Bridge 显示 `[ROBOT] Connected`

### 采集后

- [ ] Bridge 使用 `Ctrl+C` 正常结束
- [ ] 出现 `[RECORD][OK]`
- [ ] `finalized=true`
- [ ] `frames>0`
- [ ] MP4 数量为 5
- [ ] Parquet 文件存在
- [ ] `quest_raw.jsonl` 非空
- [ ] 已填写 success/failure 和备注
- [ ] 已将机器人恢复到安全姿态

---

## 13. 固定启动命令速查

Host：

```bash
cd /nvme/lerobot_alohamini
conda activate lerobot_alohamini

python -u -m lerobot.robots.alohamini.lekiwi_host \
  --robot_model alohamini2
```

Bridge：

```bash
cd /nvme/lerobot_alohamini
conda activate lerobot_alohamini

sudo fuser -k 5005/udp 2>/dev/null || true
rm -f /tmp/alohamini_estop
sleep 2

python -u examples/alohamini/quest_mobile_dual_arm_safe_bridge.py
```

急停：

```bash
touch /tmp/alohamini_estop
```

实时预览：

```text
http://Ubuntu_IP:8080
```

数据目录：

```text
/nvme/alohamini_data/
```
