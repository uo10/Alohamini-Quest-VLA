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

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus


@pytest.mark.parametrize("model", ["sts3215", "sts3250", "sts3095"])
def test_sts_present_current_decodes_direction(model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("scservo_sdk")
    bus = FeetechMotorsBus(
        port="unused",
        motors={
            "reverse": Motor(1, model, MotorNormMode.DEGREES),
            "forward": Motor(2, model, MotorNormMode.DEGREES),
            "zero": Motor(3, model, MotorNormMode.DEGREES),
        },
    )
    monkeypatch.setattr(bus, "port_handler", SimpleNamespace(is_open=True))
    monkeypatch.setattr(bus, "_read", Mock(return_value=(0x800A, 0, 0)))
    monkeypatch.setattr(bus, "_sync_read", Mock(return_value=({1: 0x800A, 2: 0x000A, 3: 0x8000}, 0)))

    assert bus.read("Present_Current", "reverse", normalize=False) == -10
    assert bus.sync_read("Present_Current", normalize=False) == {"reverse": -10, "forward": 10, "zero": 0}


@pytest.mark.parametrize(
    ("raw_counts", "expected"),
    [
        (0x800A, -10),
        (0x000A, 10),
        (0x8000, 0),
        (0x7FFF, 32767),
        (0xFFFF, -32767),
    ],
)
def test_sts_present_current_sign_magnitude_boundaries(
    raw_counts: int, expected: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("scservo_sdk")
    bus = FeetechMotorsBus(
        port="unused",
        motors={"only": Motor(1, "sts3215", MotorNormMode.DEGREES)},
    )
    monkeypatch.setattr(bus, "port_handler", SimpleNamespace(is_open=True))
    monkeypatch.setattr(bus, "_read", Mock(return_value=(raw_counts, 0, 0)))

    assert bus.read("Present_Current", "only", normalize=False) == expected


def test_sts_present_current_decodes_mixed_models(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("scservo_sdk")
    bus = FeetechMotorsBus(
        port="unused",
        motors={
            "light": Motor(1, "sts3215", MotorNormMode.DEGREES),
            "heavy": Motor(2, "sts3095", MotorNormMode.DEGREES),
        },
    )
    monkeypatch.setattr(bus, "port_handler", SimpleNamespace(is_open=True))
    monkeypatch.setattr(bus, "_sync_read", Mock(return_value=({1: 0x800A, 2: 0x000A}, 0)))

    assert bus.sync_read("Present_Current", normalize=False) == {"light": -10, "heavy": 10}
