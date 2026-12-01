from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Protocol
import time

class BusLike(Protocol):
    motors: Dict[str, object]
    def read(self, item: str, name: str) -> float: ...
    def write(self, item: str, name: str, value: float) -> None: ...
    def sync_write(self, item: str, values: Dict[str, float]) -> None: ...

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import OperatingMode
from lerobot.motors.feetech.tables import STS_CURRENT_MA_PER_COUNT


@dataclass
class LiftAxisConfig:
    enabled: bool = True
    name: str = "lift_axis"
    bus: str = "left"                 # "left" or "right" (select which existing bus to use)
    motor_id: int = 11
    motor_model: str = "sts3215"

    # Mechanical conversion (1 rev = 360° = 4096 ticks); adjust for your leadscrew/gear ratio
    lead_mm_per_rev: float = 84      # Lead screw pitch (mm per revolution)
    output_gear_ratio: float = 1.0    # Servo angle → lead screw angle transmission ratio
    soft_min_mm: float = 0.0
    soft_max_mm: float = 600        # Lift travel range
    descent_floor_mm: float = 5.0   # Hard lower guard: refuse downward motion below this height

    # Homing (drive downward to the hard stop, then zero at the stop)
    home_down_speed: int = 250      # Downward target velocity in velocity mode
    home_stall_current_ma: int = 150  # Sustained current that indicates the hard stop
    home_stall_speed_ticks_s: float = 40.0  # At or below this speed counts as stopped
    home_stall_hold_s: float = 0.3   # Sustained time before confirming the stop
    home_motion_grace_s: float = 0.3  # Ignore stall checks during acceleration
    home_no_current_hold_s: float = 1.0  # Speed-only confirmation window (use_current=False)
    home_timeout_s: float = 90.0     # Max descent time before failing
    home_sample_interval_s: float = 0.05
    home_settle_s: float = 0.2
    # Reserved: a rebound would move the zero point off the hard stop.
    home_backoff_deg: float = 5.0

    # Velocity closed-loop gains
    kp_vel: float = 15              # (target speed units / mm)
    v_max: int = 180                # Velocity limit (depends on motor)
    on_target_mm: int = 1.0          # Position tolerance (mm)
    
    dir_sign: int = -1               # +1 no inversion; -1 invert direction
    step_mm: float = 2              # Step per key press (mm)



class LiftAxis:
    """Z-axis controller merged into existing left/right bus (velocity mode + multi-turn counter + mm-level closed loop)"""
    def __init__(
        self,
        cfg: LiftAxisConfig,
        bus_left: Optional[BusLike],
        bus_right: Optional[BusLike],
    ):
        self.cfg = cfg
        self._bus = (bus_left if cfg.bus == "left" else bus_right)
        self.enabled = bool(cfg.enabled and self._bus is not None)
        self._ticks_per_rev = 4096.0
        self._deg_per_tick = 360.0 / self._ticks_per_rev
        self._mm_per_deg = (cfg.lead_mm_per_rev * cfg.output_gear_ratio) / 360.0

        # Multi-turn tick tracking
        self._last_tick: float = 0.0
        self._extended_ticks: float = 0.0  # cumulative total
        # Zero reference (extended angle)
        self._z0_deg: float = 0.0

        self._configured = False

    def attach(self) -> None:
        if not self.enabled: return
        if self.cfg.name not in self._bus.motors:
            self._bus.motors[self.cfg.name] = Motor(self.cfg.motor_id, self.cfg.motor_model, MotorNormMode.DEGREES)

    def configure(self) -> None:
        if not self.enabled: return
        if self._configured: return   
        self._bus.write("Operating_Mode", self.cfg.name, OperatingMode.VELOCITY.value)
        self._last_tick = float(self._bus.read("Present_Position", self.cfg.name, normalize=False))
        self._extended_ticks = 0.0
        self._configured = True

    def _update_extended_ticks(self) -> None:
        if not self.enabled: return
        cur = float(self._bus.read("Present_Position", self.cfg.name, normalize=False))  # 0..4095
        delta = cur - self._last_tick
        half = self._ticks_per_rev * 0.5
        if   delta > +half: delta -= self._ticks_per_rev
        elif delta < -half: delta += self._ticks_per_rev
        self._extended_ticks += delta
        self._last_tick = cur

    def _extended_deg(self) -> float:
        return self.cfg.dir_sign * self._extended_ticks * self._deg_per_tick 

    def get_height_mm(self) -> float:
        if not self.enabled: return 0.0
        self._update_extended_ticks()
        raw_mm = (self._extended_deg() - self._z0_deg) * self._mm_per_deg
        #print(f"[lift_axis.get_height_mm] raw_mm={raw_mm:.2f}, extended_deg={self._extended_deg():.2f}, z0_deg={self._z0_deg:.2f}")  # debug
        return raw_mm

    def _read_current_ma(self, name: str) -> float | None:
        """Return the absolute current in mA, or None when the read fails."""
        try:
            counts = self._bus.read("Present_Current", name, normalize=False)
        except Exception:
            return None
        return abs(float(counts)) * STS_CURRENT_MA_PER_COUNT

    def _stop_velocity(self, name: str) -> None:
        try:
            self._bus.write("Goal_Velocity", name, 0)
        except Exception as exc:
            print(f"[lift_axis.home] ERROR: failed to write Goal_Velocity=0: {exc}")

    def _ensure_torque_enabled(self, name: str) -> None:
        # Clear any stale velocity target before enabling torque, otherwise the
        # axis could start moving immediately at the old target.
        self._bus.write("Goal_Velocity", name, 0)
        self._bus.write("Torque_Enable", name, 1)
        last_error: Exception | None = None
        for _ in range(3):
            try:
                if int(self._bus.read("Torque_Enable", name, normalize=False)) == 1:
                    return
            except Exception as exc:
                last_error = exc
            time.sleep(0.02)
        raise RuntimeError(
            f"升降电机 {name} 扭矩使能确认失败"
            + (f": {last_error}" if last_error is not None else "")
        )

    # Homing (down to the hard stop, then zero at the stop)
    def home(self, use_current: bool = True) -> None:
        """Drive downward and set the hard-stop position as zero.

        The stop is confirmed only when the measured speed stays near zero
        and the current stays above the stall threshold for a sustained
        period. If the stop cannot be confirmed, the zero is left unchanged
        and RuntimeError is raised.
        """
        if not self.enabled:
            return
        name = self.cfg.name

        # Clear a stale velocity target before configuring or enabling torque.
        self._stop_velocity(name)
        self.configure()
        self._ensure_torque_enabled(name)

        if not use_current:
            print(
                "[lift_axis.home] WARN: current feedback disabled; "
                f"confirming the stop with a {self.cfg.home_no_current_hold_s:.1f}s "
                "zero-speed window"
            )

        drive_t = time.monotonic()
        prev_t = drive_t
        prev_ext = self._extended_ticks
        stall_since: float | None = None
        current_error_logged = False
        confirmed = False
        last_report_t = drive_t

        self._bus.write("Goal_Velocity", name, self.cfg.home_down_speed)
        try:
            while True:
                time.sleep(self.cfg.home_sample_interval_s)
                now = time.monotonic()
                dt = max(now - prev_t, 1e-6)
                elapsed = now - drive_t

                cur_ma = self._read_current_ma(name) if use_current else None
                if use_current and cur_ma is None and not current_error_logged:
                    current_error_logged = True
                    print(
                        "[lift_axis.home] WARN: Present_Current unavailable; "
                        "the stop cannot be confirmed until current feedback returns"
                    )

                self._update_extended_ticks()
                cur_ext = self._extended_ticks
                speed_ticks_s = abs(cur_ext - prev_ext) / dt
                prev_ext, prev_t = cur_ext, now

                if now - last_report_t >= 1.0:
                    last_report_t = now
                    current_text = (
                        f"{cur_ma:.0f} mA" if cur_ma is not None else "unavailable"
                    )
                    print(
                        f"[lift_axis.home] elapsed={elapsed:.1f}s "
                        f"current={current_text} speed={speed_ticks_s:.1f} ticks/s "
                        f"ticks={cur_ext:.1f}"
                    )

                if elapsed < self.cfg.home_motion_grace_s:
                    stall_since = None
                else:
                    enough_current = (
                        cur_ma is not None
                        and cur_ma >= self.cfg.home_stall_current_ma
                    )
                    moving_slowly = (
                        speed_ticks_s <= self.cfg.home_stall_speed_ticks_s
                    )
                    if use_current:
                        candidate = enough_current and moving_slowly
                        hold_s = self.cfg.home_stall_hold_s
                    else:
                        candidate = moving_slowly
                        hold_s = self.cfg.home_no_current_hold_s

                    if candidate:
                        if stall_since is None:
                            stall_since = now
                        if now - stall_since >= hold_s:
                            confirmed = True
                            break
                    else:
                        stall_since = None

                if elapsed >= self.cfg.home_timeout_s:
                    break
        finally:
            self._stop_velocity(name)

        if not confirmed:
            raise RuntimeError(
                f"升降归零超时（{self.cfg.home_timeout_s:.1f}s），"
                "未能确认到达机械下限；未设置 0 点，"
                "请检查升降是否卡住或启动位置是否异常"
            )

        time.sleep(self.cfg.home_settle_s)
        self._update_extended_ticks()
        self._z0_deg = self._extended_deg()
        print("Lift homing stopped; torque remains enabled")
        print(f"Extended ticks after homing: {self._extended_ticks:.1f}")
        h_now = self.get_height_mm()
        print(
            f"[home] set-zero z0_deg={self._z0_deg:.2f}, "
            f"height_now={h_now:.2f} mm"
        )



    # Lightweight coupling with action/obs
    def contribute_observation(self, obs: Dict[str, float]) -> None:
        """Export convenient observation fields: height_mm and velocity"""
        if not self.enabled: return
        obs[f"{self.cfg.name}.height_mm"] = self.get_height_mm()
        try:
            obs[f"{self.cfg.name}.vel"] = int(self._bus.read("Present_Velocity", self.cfg.name, normalize=False))
        except Exception:
            pass

    def apply_action(self, action: Dict[str, float]) -> None:
        """
        Supports two action keys:
        - f"{name}.height_mm": target height (mm)  (recommended)
        - f"{name}.vel"      : target velocity     (advanced)
        """
        #print(f"[lift_axis.apply_action] action={action}")  # debug
        if not self.enabled: return
        key_h = f"{self.cfg.name}.height_mm"
        key_v = f"{self.cfg.name}.vel"
        if key_h in action:
            target_mm = float(action[key_h])
            cur_mm = self.get_height_mm()
            err = target_mm - cur_mm
            if abs(err) <= self.cfg.on_target_mm:
                v_cmd = 0
            else:
                v_cmd = self.cfg.kp_vel * err
                if v_cmd > self.cfg.v_max:
                    v_cmd = self.cfg.v_max
                elif v_cmd < -self.cfg.v_max:
                    v_cmd = -self.cfg.v_max
            # Descent floor guard
            if v_cmd < 0 and cur_mm <= self.cfg.descent_floor_mm:
                print(
                    f"[LiftAxis] Descent guard active: height {cur_mm:.1f} mm is at or below "
                    f"the floor limit ({self.cfg.descent_floor_mm} mm). "
                    "Downward motion blocked to prevent motor stall."
                )
                v_cmd = 0
            # Soft boundary limit
            if (cur_mm >= self.cfg.soft_max_mm and v_cmd > 0) or (
                cur_mm <= self.cfg.soft_min_mm and v_cmd < 0
            ):
                v_cmd = 0
            self._bus.write("Goal_Velocity", self.cfg.name, int(self.cfg.dir_sign * v_cmd))
        if key_v in action:
            # Direct velocity clears height target
            v = int(action[key_v])
            v = max(-self.cfg.v_max, min(self.cfg.v_max, v))
            # Limit if already at boundary
            try:
                cur_mm = self.get_height_mm()
                # Descent floor guard
                if v < 0 and cur_mm <= self.cfg.descent_floor_mm:
                    print(
                        f"[LiftAxis] Descent guard active: height {cur_mm:.1f} mm is at or below "
                        f"the floor limit ({self.cfg.descent_floor_mm} mm). "
                        "Downward motion blocked to prevent motor stall."
                    )
                    v = 0
                elif (cur_mm >= self.cfg.soft_max_mm and v > 0) or (cur_mm <= self.cfg.soft_min_mm and v < 0):
                    v = 0
            except Exception:
                pass
            self._bus.write("Goal_Velocity", self.cfg.name, v * self.cfg.dir_sign)


    def stop(self) -> None:
        """立即向升降电机发送零速度，并保持电机扭矩。"""
        if not self.enabled:
            return

        self._bus.write(
            "Goal_Velocity",
            self.cfg.name,
            0,
        )

        print(
            "[LiftAxis] Goal_Velocity=0; "
            "lift motion stopped"
        )
        
        # ticks = int(self._bus.read("Present_Position", self.cfg.name, normalize=False))
        # print(f"[lift_axis] Z-axis ticks: {ticks}")
        # print(f"[lift_axis] Z-axis height: {self.get_height_mm():.2f} mm")
