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

"""左腕 flex 机械限位约束的离线测试（不需要硬件）。"""

import sys
from pathlib import Path

import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "alohamini"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from quest_mobile_dual_arm_safe_bridge import MECHANICAL_LIMITS, make_joint  # noqa: E402

LEFT_WRIST_FLEX_KEY = "arm_left_wrist_flex.pos"
LEFT_WRIST_FLEX_MIN = 47.0

RIGHT_WRIST_YAW_KEY = "arm_right_wrist_yaw.pos"
RIGHT_WRIST_YAW_MIN = -46.0


def _left_wrist_flex(current: float):
    return make_joint(
        {LEFT_WRIST_FLEX_KEY: current},
        "left_wrist_flex",
        LEFT_WRIST_FLEX_KEY,
        0.0,
        1.5,
        4.0,
    )


def _right_wrist_yaw(current: float):
    return make_joint(
        {RIGHT_WRIST_YAW_KEY: current},
        "right_wrist_yaw",
        RIGHT_WRIST_YAW_KEY,
        0.0,
        1.5,
        4.0,
    )


def test_limit_is_configured():
    assert MECHANICAL_LIMITS["left_wrist_flex"][0] == pytest.approx(LEFT_WRIST_FLEX_MIN)


def test_target_is_clamped_when_resting_on_mechanical_stop():
    joint = _left_wrist_flex(45.3)

    assert joint.target == pytest.approx(LEFT_WRIST_FLEX_MIN)
    assert joint.min_value == pytest.approx(LEFT_WRIST_FLEX_MIN)


def test_downward_input_cannot_go_below_mechanical_stop():
    joint = _left_wrist_flex(45.3)

    for _ in range(50):
        joint.apply_delta(-10.0)

    assert joint.target >= LEFT_WRIST_FLEX_MIN


def test_normal_range_above_stop_is_unchanged():
    joint = _left_wrist_flex(60.0)

    assert joint.target == pytest.approx(60.0)
    assert joint.min_value == pytest.approx(LEFT_WRIST_FLEX_MIN)


def test_right_yaw_limit_is_configured():
    assert MECHANICAL_LIMITS["right_wrist_yaw"][0] == pytest.approx(RIGHT_WRIST_YAW_MIN)


def test_right_yaw_target_is_clamped_at_observed_stop():
    joint = _right_wrist_yaw(-48.083)

    assert joint.target == pytest.approx(RIGHT_WRIST_YAW_MIN)
    assert joint.min_value == pytest.approx(RIGHT_WRIST_YAW_MIN)


def test_right_yaw_cannot_be_pushed_below_stop():
    joint = _right_wrist_yaw(-48.083)

    for _ in range(50):
        joint.apply_delta(-10.0)

    assert joint.target >= RIGHT_WRIST_YAW_MIN


def test_right_yaw_normal_range_is_unchanged():
    joint = _right_wrist_yaw(-20.0)

    assert joint.target == pytest.approx(-20.0)
    assert joint.min_value == pytest.approx(RIGHT_WRIST_YAW_MIN)


def test_other_joints_keep_absolute_limits():
    joint = make_joint(
        {"arm_left_shoulder_pan.pos": 45.0},
        "left_pan",
        "arm_left_shoulder_pan.pos",
        0.0,
        6.0,
        8.0,
    )

    assert joint.min_value == pytest.approx(-100.0)
    assert joint.target == pytest.approx(45.0)


def test_joint_debug_counts_clamped_deltas():
    joint = _left_wrist_flex(70.0)
    joint.reset_debug()
    joint.apply_delta(10.0)  # max_step=1.5

    summary = joint.debug_summary()
    assert summary["calls"] == pytest.approx(1.0)
    assert summary["clamp_pct"] == pytest.approx(100.0)
    assert summary["requested"] == pytest.approx(10.0)
    assert summary["applied"] == pytest.approx(1.5)
