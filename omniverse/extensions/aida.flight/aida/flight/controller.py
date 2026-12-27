"""
Standalone XC Controller for Omniverse.

Expert cross-country controller: SN65 -> KHUT with approach pattern.
Ported from scripts/generalized_xc_controller.py.

No LLM, no BIRL, no CBF — pure autopilot FSM.
"""

import numpy as np
from dataclasses import dataclass
from enum import Enum


KTS_TO_FPS = 1.68781
NM_TO_FT = 6076.12
M_TO_FT = 3.28084


class XCPhase(Enum):
    GROUND_ROLL = "GROUND_ROLL"
    ROTATION = "ROTATION"
    INITIAL_CLIMB = "INITIAL_CLIMB"
    CLIMB = "CLIMB"
    CRUISE_TO_TP = "CRUISE_TO_TP"
    TURN_TO_INTERCEPT = "TURN_TO_INTERCEPT"
    INTERCEPT_LEG = "INTERCEPT_LEG"
    FINAL_APPROACH = "FINAL_APPROACH"
    SHORT_FINAL = "SHORT_FINAL"
    FLARE = "FLARE"
    ROLLOUT = "ROLLOUT"
    LANDING = "LANDING"
    LANDED = "LANDED"


@dataclass
class AirportConfig:
    icao: str
    name: str
    x_ft: float
    y_ft: float
    elevation_ft: float
    runway_heading_deg: float


class XCController:
    """Expert cross-country flight controller — ported from WSL generalized_xc_controller."""

    def __init__(self, origin: AirportConfig, destination: AirportConfig,
                 cruise_altitude_ft: float = 5500.0,
                 pattern_altitude_ft: float = 1000.0,
                 tp_distance_nm: float = 10.0):

        self.origin = origin
        self.destination = destination
        self.cruise_altitude_ft = cruise_altitude_ft
        self.pattern_altitude_ft = pattern_altitude_ft

        # Speeds
        self.v_rotate = 54.0 * KTS_TO_FPS
        self.v_climb = 74.0 * KTS_TO_FPS
        self.v_cruise = 110.0 * KTS_TO_FPS
        self.v_approach = 65.0 * KTS_TO_FPS

        # Altitudes (AGL — simulator ground is Z=0)
        self.initial_climb_alt_ft = 100.0
        self.turn_to_cruise_altitude_ft = 1000.0
        self.flare_altitude_ft = 50.0
        self.touchdown_altitude_ft = 3.0
        self.short_final_distance_ft = 2500.0

        # Runway parameters
        self.departure_heading = np.deg2rad(origin.runway_heading_deg)
        self.runway_heading = np.deg2rad(destination.runway_heading_deg)
        self.backcourse = (self.runway_heading + np.pi) % (2 * np.pi)

        # Destination positions (relative to origin, x=East, y=North)
        self.dest_x_ft = destination.x_ft - origin.x_ft
        self.dest_y_ft = destination.y_ft - origin.y_ft

        # Threshold at the runway start (our scene places the runway origin at the approach threshold)
        self.threshold_x_ft = self.dest_x_ft
        self.threshold_y_ft = self.dest_y_ft

        # Aimpoint: touchdown target 1000ft past threshold (1st quarter of runway)
        aimpoint_offset_ft = 1000.0
        self.aimpoint_x_ft = self.threshold_x_ft + aimpoint_offset_ft * np.sin(self.runway_heading)
        self.aimpoint_y_ft = self.threshold_y_ft + aimpoint_offset_ft * np.cos(self.runway_heading)

        # Turning point: tp_distance behind threshold on the backcourse
        # Navigation convention: x = East = dist*sin(heading), y = North = dist*cos(heading)
        tp_distance_ft = tp_distance_nm * NM_TO_FT
        self.tp_x_ft = self.threshold_x_ft + tp_distance_ft * np.sin(self.backcourse)
        self.tp_y_ft = self.threshold_y_ft + tp_distance_ft * np.cos(self.backcourse)

        # Cruise heading: direct to TP from origin (nav convention: atan2(East, North))
        self.cruise_heading = np.arctan2(self.tp_x_ft, self.tp_y_ft)

        # Runway direction unit vector (for along-track / cross-track)
        self.rwy_dir_x = np.sin(self.runway_heading)
        self.rwy_dir_y = np.cos(self.runway_heading)

        # Trigger distance for TP (when to start turning)
        self.tp_trigger_distance_ft = 3000.0  # ~0.5nm

        # Control gains (matched to WSL controller)
        self.kp_pitch = 1.0
        self.kd_pitch = 0.4
        self.kp_roll = 1.5
        self.kd_roll = 0.5
        self.turn_bank_angle = np.deg2rad(30.0)

        # Altitude hold integral
        self.alt_integral_ft = 0.0
        self.alt_integral_max = 500.0

        # Target pitch angles
        self.pitch_rotate = np.deg2rad(10.0)
        self.pitch_climb = np.deg2rad(8.0)
        self.pitch_cruise = np.deg2rad(0.0)
        self.pitch_descent = np.deg2rad(-3.0)
        self.pitch_approach = np.deg2rad(-2.0)
        self.pitch_flare = np.deg2rad(5.0)

        self.glideslope_deg = 5.0

        # State
        self.phase = XCPhase.GROUND_ROLL
        self.phase_start_time = 0.0
        self.has_turned_to_cruise = False

    def get_phase_name(self):
        return self.phase.value

    def _normalize_angle(self, angle):
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle

    def _heading_control(self, target, current, roll, roll_rate):
        error = self._normalize_angle(target - current)
        target_roll = np.clip(error * 0.8, -self.turn_bank_angle, self.turn_bank_angle)
        roll_error = target_roll - roll
        return np.clip(self.kp_roll * roll_error - self.kd_roll * roll_rate, -1.0, 1.0)

    def _pitch_control(self, target, current, pitch_rate):
        error = target - current
        return -np.clip(self.kp_pitch * error - self.kd_pitch * pitch_rate, -1.0, 1.0)

    def _inertial_climb_rate(self, state):
        """Compute inertial vertical velocity (ft/s, positive = climbing).

        Uses the full body-to-inertial rotation, matching the dynamics model.
        This gives an accurate vertical speed regardless of pitch/roll attitude,
        unlike the simple -w approximation which only works at small angles.
        """
        u, v, w = state[3], state[4], state[5]
        phi, theta = state[6], state[7]
        sp, cp = np.sin(theta), np.cos(theta)
        sr, cr = np.sin(phi), np.cos(phi)
        # z_dot_ned (NED convention, positive down)
        z_dot_ned = -sp * u + sr * cp * v + cr * cp * w
        # Return positive-up
        return -z_dot_ned

    def _along_track(self, x_ft, y_ft):
        """Compute along-track position relative to aimpoint.

        Returns positive if aircraft has passed the aimpoint (beyond threshold),
        negative if still approaching.
        """
        dx = x_ft - self.aimpoint_x_ft
        dy = y_ft - self.aimpoint_y_ft
        return dx * self.rwy_dir_x + dy * self.rwy_dir_y

    def _cross_track(self, x_ft, y_ft):
        """Compute cross-track distance from extended centerline.

        Positive = right of centerline.
        Convention: x=East, y=North. rwy_dir_x=sin(hdg)=East, rwy_dir_y=cos(hdg)=North.
        Cross-track = ΔEast·cos(hdg) - ΔNorth·sin(hdg)
        """
        dx = x_ft - self.aimpoint_x_ft  # ΔEast
        dy = y_ft - self.aimpoint_y_ft  # ΔNorth
        return dx * self.rwy_dir_y - dy * self.rwy_dir_x

    def compute_action(self, state, sim_time):
        """Compute control action from current state.

        Args:
            state: [x, y, z, u, v, w, phi, theta, psi, p, q, r]
            sim_time: Simulation time in seconds

        Returns:
            [throttle, aileron, elevator, rudder, flaps, spoiler, brake]
        """
        x_ft, y_ft, z_ft = state[0], state[1], state[2]
        u, v, w = state[3], state[4], state[5]
        phi, theta, psi = state[6], state[7], state[8]
        p, q, r = state[9], state[10], state[11]

        altitude_ft = z_ft
        airspeed_fps = np.sqrt(u**2 + v**2 + w**2)
        # Use proper inertial climb rate for accurate vertical speed
        climb_rate_fps = self._inertial_climb_rate(state)

        # Distances
        dist_to_tp_ft = np.sqrt((x_ft - self.tp_x_ft)**2 + (y_ft - self.tp_y_ft)**2)
        dist_to_threshold_ft = np.sqrt((x_ft - self.threshold_x_ft)**2 +
                                        (y_ft - self.threshold_y_ft)**2)
        dist_to_aimpoint_ft = np.sqrt((x_ft - self.aimpoint_x_ft)**2 +
                                       (y_ft - self.aimpoint_y_ft)**2)

        # Along-track position (positive = past aimpoint)
        along_track_ft = self._along_track(x_ft, y_ft)

        # Phase transitions (matched to WSL controller)
        if self.phase == XCPhase.GROUND_ROLL and airspeed_fps >= self.v_rotate:
            self.phase = XCPhase.ROTATION
            self.phase_start_time = sim_time
        elif self.phase == XCPhase.ROTATION and altitude_ft > self.initial_climb_alt_ft:
            self.phase = XCPhase.INITIAL_CLIMB
        elif self.phase == XCPhase.INITIAL_CLIMB and altitude_ft > self.turn_to_cruise_altitude_ft:
            self.phase = XCPhase.CLIMB
        elif self.phase == XCPhase.CLIMB and altitude_ft >= self.cruise_altitude_ft - 50:
            self.phase = XCPhase.CRUISE_TO_TP
            self.alt_integral_ft = 0.0
        elif self.phase == XCPhase.CRUISE_TO_TP and dist_to_tp_ft < self.tp_trigger_distance_ft:
            self.phase = XCPhase.TURN_TO_INTERCEPT
        elif self.phase == XCPhase.TURN_TO_INTERCEPT:
            heading_error = abs(self._normalize_angle(psi - self.runway_heading))
            if heading_error < np.deg2rad(10):
                self.phase = XCPhase.INTERCEPT_LEG
        elif self.phase == XCPhase.INTERCEPT_LEG and dist_to_threshold_ft <= 3 * NM_TO_FT:
            self.phase = XCPhase.FINAL_APPROACH
        elif self.phase == XCPhase.FINAL_APPROACH and dist_to_threshold_ft <= self.short_final_distance_ft:
            self.phase = XCPhase.SHORT_FINAL
        elif self.phase == XCPhase.SHORT_FINAL and altitude_ft <= self.flare_altitude_ft:
            self.phase = XCPhase.FLARE
        elif self.phase == XCPhase.FLARE and altitude_ft <= self.touchdown_altitude_ft:
            self.phase = XCPhase.ROLLOUT
        elif self.phase == XCPhase.ROLLOUT and airspeed_fps < 30.0 * KTS_TO_FPS:
            self.phase = XCPhase.LANDING
        elif self.phase == XCPhase.LANDING and airspeed_fps < 10.0 * KTS_TO_FPS:
            self.phase = XCPhase.LANDED

        # --- Control logic ---
        if self.phase == XCPhase.GROUND_ROLL:
            pre_rotate_elevator = 0.0
            if airspeed_fps > 0.8 * self.v_rotate:
                pre_rotate_elevator = self._pitch_control(np.deg2rad(2.0), theta, q)
            return np.array([1.0, 0.0, pre_rotate_elevator, 0.0, 0.0, 0.0, 0.0])

        elif self.phase == XCPhase.ROTATION:
            elapsed = sim_time - self.phase_start_time
            ramp = min(elapsed / 2.0, 1.0)
            pitch_target = ramp * self.pitch_rotate
            return np.array([1.0, 0.0,
                           self._pitch_control(pitch_target, theta, q),
                           0.0, 0.0, 0.0, 0.0])

        elif self.phase == XCPhase.INITIAL_CLIMB:
            alt_blend = np.clip((altitude_ft - self.initial_climb_alt_ft) / 200.0, 0.0, 1.0)
            pitch_target = self.pitch_rotate * (1 - alt_blend) + self.pitch_climb * alt_blend
            return np.array([1.0,
                           self._heading_control(self.departure_heading, psi, phi, p),
                           self._pitch_control(pitch_target, theta, q),
                           0.0, 0.0, 0.0, 0.0])

        elif self.phase == XCPhase.CLIMB:
            if altitude_ft > self.turn_to_cruise_altitude_ft:
                self.has_turned_to_cruise = True
            hdg = self.cruise_heading if self.has_turned_to_cruise else self.departure_heading
            return np.array([1.0,
                           self._heading_control(hdg, psi, phi, p),
                           self._pitch_control(self.pitch_climb, theta, q),
                           0.0, 0.0, 0.0, 0.0])

        elif self.phase == XCPhase.CRUISE_TO_TP:
            # Steer toward TP
            bearing = np.arctan2(self.tp_x_ft - x_ft, self.tp_y_ft - y_ft)
            target_altitude_ft = self.cruise_altitude_ft
            alt_error_ft = altitude_ft - target_altitude_ft

            # PI altitude hold
            self.alt_integral_ft += alt_error_ft * 0.02
            self.alt_integral_ft = np.clip(self.alt_integral_ft,
                                           -self.alt_integral_max, self.alt_integral_max)
            target_vs_fps = -0.08 * alt_error_ft - 0.005 * self.alt_integral_ft
            target_vs_fps = np.clip(target_vs_fps, -800/60, 800/60)

            vs_error_fps = climb_rate_fps - target_vs_fps
            pitch_correction = np.deg2rad(-0.6 * vs_error_fps)
            pitch_correction = np.clip(pitch_correction, np.deg2rad(-10.0), np.deg2rad(10.0))
            pitch_target = self.pitch_cruise + pitch_correction

            base_throttle = 0.50
            throttle = np.clip(base_throttle - 0.002 * alt_error_ft, 0.3, 0.7)

            return np.array([throttle,
                           self._heading_control(bearing, psi, phi, p),
                           self._pitch_control(pitch_target, theta, q),
                           0.0, 0.0, 0.0, 0.0])

        elif self.phase == XCPhase.TURN_TO_INTERCEPT:
            # Turn to runway heading, throttle back
            return np.array([0.7,
                           self._heading_control(self.runway_heading, psi, phi, p),
                           self._pitch_control(self.pitch_cruise, theta, q),
                           0.0, 0.0, 0.0, 0.0])

        elif self.phase == XCPhase.INTERCEPT_LEG:
            # Cross-track correction to centerline
            cross_track_ft = self._cross_track(x_ft, y_ft)
            intercept_angle = np.clip(-cross_track_ft * 0.0005, -np.deg2rad(20), np.deg2rad(20))
            target_heading = self.runway_heading + intercept_angle

            # Glideslope tracking — proportional controller on altitude error.
            # Self-correcting: if above GS, pitch steepens until aircraft catches up.
            target_alt_ft = dist_to_aimpoint_ft * np.tan(np.deg2rad(self.glideslope_deg))
            alt_error_ft = altitude_ft - target_alt_ft

            # Speed protection
            if airspeed_fps < 50.0 * KTS_TO_FPS:
                pitch = np.deg2rad(0.0)
                throttle, spoiler = 0.9, 0.0
            else:
                # Base descent pitch + proportional correction for GS deviation
                pitch = np.deg2rad(-3.0) - alt_error_ft * 0.0002
                pitch = np.clip(pitch, np.deg2rad(-15), np.deg2rad(2))

                if alt_error_ft > 1000:
                    throttle, spoiler = 0.0, 1.0
                elif alt_error_ft > 500:
                    throttle, spoiler = 0.2, 0.6
                elif alt_error_ft > 200:
                    throttle, spoiler = 0.35, 0.3
                else:
                    throttle, spoiler = 0.45, 0.0

            return np.array([throttle,
                           self._heading_control(target_heading, psi, phi, p),
                           self._pitch_control(pitch, theta, q),
                           0.0, 0.3, spoiler, 0.0])

        elif self.phase == XCPhase.FINAL_APPROACH:
            # Tighter centerline tracking
            cross_track_ft = self._cross_track(x_ft, y_ft)
            intercept_angle = np.clip(-cross_track_ft * 0.001, -np.deg2rad(15), np.deg2rad(15))
            target_heading = self.runway_heading + intercept_angle

            # If we've passed the aimpoint, skip to short final or flare
            if along_track_ft > 0:
                if altitude_ft <= self.flare_altitude_ft:
                    self.phase = XCPhase.FLARE
                else:
                    self.phase = XCPhase.SHORT_FINAL

            # Glideslope tracking — same P-controller, gentler limits
            target_alt_ft = dist_to_aimpoint_ft * np.tan(np.deg2rad(self.glideslope_deg))
            alt_error_ft = altitude_ft - target_alt_ft

            pitch = np.deg2rad(-3.0) - alt_error_ft * 0.0002
            pitch = np.clip(pitch, np.deg2rad(-12), np.deg2rad(2))

            if alt_error_ft > 500:
                throttle, spoiler = 0.2, 0.5
            elif alt_error_ft > 200:
                throttle, spoiler = 0.35, 0.3
            else:
                throttle, spoiler = 0.4, 0.0

            return np.array([throttle,
                           self._heading_control(target_heading, psi, phi, p),
                           self._pitch_control(pitch, theta, q),
                           0.0, 0.5, spoiler, 0.0])

        elif self.phase == XCPhase.SHORT_FINAL:
            # If we've passed the aimpoint, force flare if low enough
            if along_track_ft > 0 and altitude_ft <= self.flare_altitude_ft:
                self.phase = XCPhase.FLARE

            if along_track_ft > 0:
                # Past aimpoint — pitch down to reach ground quickly
                pitch = np.deg2rad(-5.0)
                throttle, spoiler = 0.0, 0.5
            else:
                # Glideslope tracking — same P-controller, tighter on short final
                target_alt_ft = dist_to_aimpoint_ft * np.tan(np.deg2rad(self.glideslope_deg))
                alt_error_ft = altitude_ft - target_alt_ft

                pitch = np.deg2rad(-3.0) - alt_error_ft * 0.0003
                pitch = np.clip(pitch, np.deg2rad(-12), np.deg2rad(2))

                if alt_error_ft > 200:
                    throttle, spoiler = 0.2, 0.4
                elif alt_error_ft > 50:
                    throttle, spoiler = 0.3, 0.2
                else:
                    throttle, spoiler = 0.35, 0.0

            return np.array([throttle,
                           self._heading_control(self.runway_heading, psi, phi, p),
                           self._pitch_control(pitch, theta, q),
                           0.0, 0.7, spoiler, 0.0])

        elif self.phase == XCPhase.FLARE:
            # Flare: idle throttle, pitch up to arrest descent
            pitch_adjust = -climb_rate_fps * 0.005
            pitch = self.pitch_flare + pitch_adjust
            return np.array([0.0,
                           self._heading_control(self.runway_heading, psi, phi, p),
                           self._pitch_control(pitch, theta, q),
                           0.0, 1.0, 0.0, 0.0])

        elif self.phase == XCPhase.ROLLOUT:
            # On ground, braking, maintain runway heading
            return np.array([0.0,
                           self._heading_control(self.runway_heading, psi, phi, p),
                           0.0, 0.0, 0.0, 0.0, 0.8])

        elif self.phase in (XCPhase.LANDING, XCPhase.LANDED):
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

        return np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
