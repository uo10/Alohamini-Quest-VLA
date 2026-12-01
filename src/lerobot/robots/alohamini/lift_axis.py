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

    # Homing (drive downward to the hard stop, then zero above it)
    home_down_speed: int = 250      # Downward target velocity in velocity mode
    home_stall_current_ma: int = 150  # Sustained current that indicates the hard stop
    home_abort_current_ma: int = 800  # Stop homing immediately at this current
    home_stall_speed_ticks_s: float = 40.0  # At or below this speed counts as stopped
    home_stall_hold_s: float = 0.1   # Sustained time before confirming the stop
    home_motion_grace_s: float = 0.3  # Ignore stall checks during acceleration
    home_no_current_hold_s: float = 1.0  # Speed-only confirmation window (use_current=False)
    home_timeout_s: float = 90.0     # Max descent time before failing
    home_sample_interval_s: float = 0.05
    home_settle_s: float = 0.2

    # The lift is backdrivable (it slides down when torque is off), so pressing
    # into the bottom stop draws a large holding current. Back off, verify the
    # holding current, and fail safe by returning to the stop and disabling torque.
    home_backoff_deg: float = 10.0
    home_backoff_speed: int = 100
    home_backoff_grace_s: float = 0.2
    home_backoff_max_current_ma: int = 1500
    home_hold_check_s: float = 0.5
    home_hold_check_interval_s: float = 0.1
    home_hold_current_limit_ma: int = 1500
    home_return_timeout_s: float = 5.0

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
        self._last_height_mm: float = 0.0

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
        if not self.enabled:
            return 0.0
        try:
            self._update_extended_ticks()
        except Exception as exc:
            print(
                "[LiftAxis] WARN: Present_Position read failed; "
                f"using last height: {exc}"
            )
            return self._last_height_mm
        raw_mm = (self._extended_deg() - self._z0_deg) * self._mm_per_deg
        self._last_height_mm = raw_mm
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

    def _backoff_after_stop(self, name: str, stop_tick: float) -> tuple[bool, float]:
        """Move up by home_backoff_deg after reaching the bottom stop.

        Returns (moved_away_from_stop, peak_current_ma). The peak current is
        checked only after a short grace period so the motor can unload the
        stop before the reading is trusted.
        """
        backoff_ticks = self.cfg.home_backoff_deg / 360.0 * self._ticks_per_rev
        if backoff_ticks <= 0:
            return True, 0.0

        start_tick = self._extended_ticks
        start_t = time.monotonic()
        timeout = max(
            1.0,
            backoff_ticks / max(self.cfg.home_backoff_speed, 1) * 4.0,
        )
        peak_ma = 0.0
        self._bus.write("Goal_Velocity", name, -abs(self.cfg.home_backoff_speed))
        try:
            while True:
                time.sleep(self.cfg.home_sample_interval_s)
                self._update_extended_ticks()
                elapsed = time.monotonic() - start_t

                cur_ma = self._read_current_ma(name)
                if cur_ma is not None:
                    peak_ma = max(peak_ma, cur_ma)
                    if (
                        elapsed >= self.cfg.home_backoff_grace_s
                        and cur_ma >= self.cfg.home_backoff_max_current_ma
                    ):
                        return False, peak_ma

                moved_up_ticks = start_tick - self._extended_ticks
                if moved_up_ticks >= backoff_ticks:
                    return True, peak_ma
                if elapsed >= timeout:
                    return False, peak_ma
        finally:
            self._stop_velocity(name)

    def _check_hold_current(self, name: str) -> float | None:
        """Return the peak holding current in mA, or None if feedback is missing."""
        count = max(
            1,
            int(round(self.cfg.home_hold_check_s / self.cfg.home_hold_check_interval_s)),
        )
        peak_ma = 0.0
        for _ in range(count):
            time.sleep(self.cfg.home_hold_check_interval_s)
            cur_ma = self._read_current_ma(name)
            if cur_ma is None:
                return None
            peak_ma = max(peak_ma, cur_ma)
        return peak_ma

    def _return_to_stop(self, name: str, stop_tick: float) -> bool:
        """Drive down until the recorded stop position, then stop motion.

        Torque is left enabled; the caller decides whether disabling it is safe.
        Returns True when the recorded stop was reached.
        """
        reached = self._extended_ticks >= stop_tick - 2.0
        start_t = time.monotonic()
        if not reached:
            self._bus.write("Goal_Velocity", name, abs(self.cfg.home_backoff_speed))
        try:
            while not reached:
                time.sleep(self.cfg.home_sample_interval_s)
                self._update_extended_ticks()
                if self._extended_ticks >= stop_tick - 2.0:
                    reached = True
                    break
                if time.monotonic() - start_t >= self.cfg.home_return_timeout_s:
                    break
        finally:
            self._stop_velocity(name)
        return reached

    # Homing (down to the hard stop, then zero above it)
    def home(self, use_current: bool = True) -> None:
        """Drive downward, confirm the bottom stop, back off, and set zero.

        The stop is confirmed only when the measured speed stays near zero
        and the current stays above the stall threshold for a sustained
        period. Because the lift is backdrivable, the carriage is backed off
        by home_backoff_deg and the holding current is verified before the
        zero is set. On failure the carriage is returned to the stop and
        torque is disabled there; RuntimeError is raised.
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
                    if (
                        cur_ma is not None
                        and cur_ma >= self.cfg.home_abort_current_ma
                    ):
                        print(
                            "[lift_axis.home] current limit reached "
                            f"({cur_ma:.0f} mA); stopping before the stop is pressed"
                        )
                        confirmed = True
                        break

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

        stop_tick = self._extended_ticks

        if not use_current:
            # Without current feedback the holding current cannot be verified.
            # The bottom stop bears the load, so leave torque disabled there.
            time.sleep(self.cfg.home_settle_s)
            self._update_extended_ticks()
            self._z0_deg = self._extended_deg()
            self._bus.write("Torque_Enable", name, 0)
            print(
                "Lift homing stopped at the bottom stop; "
                "torque disabled (no current feedback)"
            )
            print(f"Extended ticks after homing: {self._extended_ticks:.1f}")
            h_now = self.get_height_mm()
            print(
                f"[home] set-zero z0_deg={self._z0_deg:.2f}, "
                f"height_now={h_now:.2f} mm"
            )
            return

        backoff_ok, backoff_peak_ma = self._backoff_after_stop(name, stop_tick)
        if not backoff_ok:
            reached = self._return_to_stop(name, stop_tick)
            if reached:
                self._bus.write("Torque_Enable", name, 0)
            raise RuntimeError(
                "升降回退失败或回退电流过高"
                f"（peak={backoff_peak_ma:.0f} mA, reached_stop={reached}）；"
                + (
                    "已回到最低位并卸力"
                    if reached
                    else "扭矩仍保持且未回到最低位，请现场检查"
                )
            )

        time.sleep(self.cfg.home_settle_s)
        hold_ma = self._check_hold_current(name)
        if hold_ma is None or hold_ma >= self.cfg.home_hold_current_limit_ma:
            reached = self._return_to_stop(name, stop_tick)
            if reached:
                self._bus.write("Torque_Enable", name, 0)
            reason = (
                "保持电流反馈不可用"
                if hold_ma is None
                else f"保持电流 {hold_ma:.0f} mA"
            )
            raise RuntimeError(
                f"升降{reason}，超过安全上限 "
                f"{self.cfg.home_hold_current_limit_ma} mA；"
                + (
                    "已回到最低位并卸力"
                    if reached
                    else "扭矩仍保持且未回到最低位，请现场检查"
                )
            )

        self._update_extended_ticks()
        self._z0_deg = self._extended_deg()
        print("Lift homing stopped; torque remains enabled")
        print(
            f"[home] backoff_peak={backoff_peak_ma:.0f} mA "
            f"hold={hold_ma:.0f} mA "
            f"(limit {self.cfg.home_hold_current_limit_ma} mA)"
        )
        print(f"Extended ticks after homing: {self._extended_ticks:.1f}")
        h_now = self.get_height_mm()
        print(
            f"[home] set-zero z0_deg={self._z0_deg:.2f}, "
            f"height_now={h_now:.2f} mm"
        )



    # Lightweight coupling with action/obs
    def contribute_observation(self, obs: Dict[str, float]) -> None:
        """Export convenient observation fields: height_mm and velocity"""
        if not self.enabled:
            obs[f"{self.cfg.name}.height_mm"] = 0.0
            obs[f"{self.cfg.name}.vel"] = 0
            return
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
