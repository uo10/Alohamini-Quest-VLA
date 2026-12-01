#!/usr/bin/env python
# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""只读读取 AlohaMini 飞特舵机的保护寄存器。

用途：为阶段三核对每轴的 `Unloading_Condition`、`Protection_Current`、
`Over_Current_Protection_Time`、`Status`，以及电压、温度和扭矩状态。

安全约束：
- 只调用 `read`，不写任何寄存器，不改 ID、不标定、不归零。
- 关闭串口时显式 `disable_torque=False`，避免默认路径写 `Torque_Enable=0`。
- 同一串口只允许一个进程访问；运行前先停止 Host/Bridge。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from typing import Any

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.motors.feetech.tables import STS_CURRENT_MA_PER_COUNT

LEFT_IDS = tuple(range(1, 12))  # 左臂 1-7、底盘 8-10、升降 11
RIGHT_IDS = tuple(range(1, 8))  # 右臂 1-7

REGISTERS = (
    "Present_Voltage",
    "Present_Temperature",
    "Status",
    "Torque_Enable",
    "Unloading_Condition",
    "Protection_Current",
    "Over_Current_Protection_Time",
    "Min_Position_Limit",
    "Max_Position_Limit",
    "Homing_Offset",
    "Present_Position",
    "Present_Current",
)


def _print_warning() -> None:
    print(
        "只读探针：不会写入寄存器、不会改 ID/标定/归零。",
        file=sys.stderr,
    )
    print(
        "同一串口只允许一个进程访问；请先停止 Host/Bridge 及任何监视脚本。",
        file=sys.stderr,
    )


def _make_bus(port: str, ids: tuple[int, ...], model: str) -> FeetechMotorsBus:
    motors = {
        f"id_{motor_id}": Motor(motor_id, model, MotorNormMode.DEGREES)
        for motor_id in ids
    }
    return FeetechMotorsBus(port=port, motors=motors)


def _read_motor(bus: FeetechMotorsBus, name: str) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for register in REGISTERS:
        try:
            values[register] = bus.read(register, name, normalize=False, num_retry=0)
        except Exception as exc:  # noqa: BLE001 - one bad register must not abort the scan
            values[register] = f"ERR:{type(exc).__name__}"
    return values


def _format_value(register: str, value: Any) -> str:
    if isinstance(value, str):
        return value
    if register == "Status":
        return f"0x{int(value) & 0xFFFF:04x} (raw {value})"
    if register in ("Present_Current", "Protection_Current"):
        ma = abs(float(value)) * STS_CURRENT_MA_PER_COUNT
        return f"{value} counts ({ma:.0f} mA)"
    return str(value)


def _print_bus(
    label: str,
    port: str,
    ids: tuple[int, ...],
    data: dict[str, dict[str, Any]],
    responded: int,
) -> None:
    print()
    print(f"=== {label.upper()} {port} — {responded}/{len(ids)} motors responded ===")
    for motor_id in ids:
        entry = data[str(motor_id)]
        if entry.get("missing"):
            print(f"[{label} id {motor_id:2d}] missing")
            continue
        print(f"[{label} id {motor_id:2d}]")
        for register in REGISTERS:
            print(f"    {register} = {_format_value(register, entry[register])}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="只读读取 AlohaMini 飞特舵机保护寄存器（不会写入任何寄存器）。",
    )
    parser.add_argument("--left-port", help="左总线串口，建议使用 /dev/serial/by-id/...")
    parser.add_argument("--right-port", help="右总线串口，建议使用 /dev/serial/by-id/...")
    parser.add_argument("--model", default="sts3215", help="舵机型号（alohamini2pro 用 sts3095）")
    parser.add_argument("--baudrate", type=int, default=1_000_000)
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument(
        "--scan",
        action="store_true",
        help="只扫描端口上响应的 ID（每个支持的波特率），读取寄存器前使用",
    )
    args = parser.parse_args()
    if not args.left_port and not args.right_port:
        parser.error("至少提供 --left-port 或 --right-port")
    return args


def main() -> int:
    args = _parse_args()
    _print_warning()

    ports = [port for port in (args.left_port, args.right_port) if port]
    if args.scan:
        for port in ports:
            print(f"\n=== scan {port} ===")
            FeetechMotorsBus.scan_port(port)
        return 0

    targets: list[tuple[str, str, tuple[int, ...]]] = []
    if args.left_port:
        targets.append(("left", args.left_port, LEFT_IDS))
    if args.right_port:
        targets.append(("right", args.right_port, RIGHT_IDS))

    result: dict[str, Any] = {}
    exit_code = 0

    for label, port, ids in targets:
        bus = _make_bus(port, ids, args.model)
        try:
            try:
                bus.connect(handshake=False)
            except Exception as exc:  # noqa: BLE001 - report a field-friendly error
                print(f"[{label}] 无法打开 {port}: {exc}", file=sys.stderr)
                print(
                    "  检查端口是否被 Host/监视脚本占用；"
                    "同一串口只允许一个进程。",
                    file=sys.stderr,
                )
                result[label] = {"port": port, "error": str(exc)}
                exit_code = 2
                continue

            bus.set_baudrate(args.baudrate)
            data: dict[str, dict[str, Any]] = {}
            responded = 0
            for motor_id in ids:
                name = f"id_{motor_id}"
                if bus.ping(motor_id, num_retry=1) is None:
                    data[str(motor_id)] = {"missing": True}
                    continue
                responded += 1
                data[str(motor_id)] = _read_motor(bus, name)

            result[label] = {
                "port": port,
                "responded": responded,
                "total": len(ids),
                "motors": data,
            }
            if responded == 0:
                exit_code = max(exit_code, 1)
            if not args.json:
                _print_bus(label, port, ids, data, responded)
        finally:
            with contextlib.suppress(Exception):
                bus.disconnect(disable_torque=False)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
