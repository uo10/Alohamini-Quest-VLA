#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

"""AlohaMini 阶段一诊断输出：逐电机电流与反馈时序。

只写文件，不参与任何保护判定。写入失败时停用自身并打印一次警告，
避免诊断本身影响控制循环。
"""

import contextlib
import json
import math
import time
from pathlib import Path
from typing import Any


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return number if math.isfinite(number) else None


class CurrentDiagnostics:
    """以 JSONL 记录电流样本、循环时序和保护事件。"""

    def __init__(self, path: str | Path, flush_every: int = 200):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8", buffering=64 * 1024)
        self._flush_every = max(1, int(flush_every))
        self._line_count = 0
        self._write_failed = False
        self._failure_reported = False

    def record_current(
        self,
        *,
        bus: str,
        motor_id: int | None,
        motor_name: str,
        model: str | None,
        counts: int,
        ma: float,
        limit_ma: float,
        consecutive: int,
        over_limit: bool,
        current_read_ms: float | None,
        poll_interval_ms: float | None,
        pos: float | None = None,
        pos_unit: str | None = None,
        pos_age_ms: float | None = None,
        pos_fresh: bool | None = None,
        goal: float | None = None,
        goal_unit: str | None = None,
        goal_age_ms: float | None = None,
        goal_error: float | None = None,
        speed: float | None = None,
        speed_unit: str | None = None,
        raw_velocity: float | None = None,
    ) -> None:
        self._write(
            "current",
            {
                "bus": bus,
                "motor_id": motor_id,
                "motor_name": motor_name,
                "model": model,
                "counts": counts,
                "ma": ma,
                "limit_ma": limit_ma,
                "consecutive": consecutive,
                "over_limit": over_limit,
                "current_read_ms": current_read_ms,
                "poll_interval_ms": poll_interval_ms,
                "pos": pos,
                "pos_unit": pos_unit,
                "pos_age_ms": pos_age_ms,
                "pos_fresh": pos_fresh,
                "goal": goal,
                "goal_unit": goal_unit,
                "goal_age_ms": goal_age_ms,
                "goal_error": goal_error,
                "speed": speed,
                "speed_unit": speed_unit,
                "raw_velocity": raw_velocity,
            },
        )

    def record_loop(self, *, loop_kind: str, **fields: Any) -> None:
        self._write("loop", {"loop_kind": loop_kind, **fields})

    def record_event(self, event: str, **fields: Any) -> None:
        self._write("event", {"event": event, **fields})

    def close(self) -> None:
        if self._file.closed:
            return
        with contextlib.suppress(OSError, ValueError):
            self._file.close()

    def _write(self, kind: str, fields: dict[str, Any]) -> None:
        if self._write_failed:
            return

        record = {
            "kind": kind,
            "t_mono": time.monotonic(),
            "t_wall": time.time(),
        }
        record.update({key: _json_safe(value) for key, value in fields.items()})

        try:
            self._file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        except (OSError, ValueError) as exc:
            self._disable(f"{type(exc).__name__}: {exc}")
            return

        self._line_count += 1
        if self._line_count % self._flush_every == 0:
            try:
                self._file.flush()
            except OSError as exc:
                self._disable(f"{type(exc).__name__}: {exc}")

    def _disable(self, reason: str) -> None:
        self._write_failed = True
        if not self._failure_reported:
            self._failure_reported = True
            print(f"[CurrentDiagnostics] 写入失败，诊断输出已停用：{reason}")
        self.close()
