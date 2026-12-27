"""
Standalone 6-DOF Flight Dynamics for Omniverse.

Cessna 172 aerodynamic model — pure NumPy, no external dependencies.
Ported from gpu-flight-dynamics/python/flight_dynamics.py.

State vector (12): [x, y, z, u, v, w, phi, theta, psi, p, q, r]
    - x: East position (ft)
    - y: North position (ft)
    - z: Up position (ft, positive up)
    - u: Forward velocity body-frame (ft/s)
    - v: Side velocity body-frame (ft/s)
    - w: Down velocity body-frame (ft/s)
    - phi: Roll angle (rad)
    - theta: Pitch angle (rad)
    - psi: Heading angle (rad, from north CW)
    - p: Roll rate (rad/s)
    - q: Pitch rate (rad/s)
    - r: Yaw rate (rad/s)

Control vector (7): [throttle, aileron, elevator, rudder, flaps, spoiler, brake]
    All normalized to [-1, 1] except throttle [0, 1] and flaps/brake [0, 1]
"""

import numpy as np


# --- Cessna 172 Parameters ---
MASS = 2300.0           # lbs → slug (2300 / 32.174 ≈ 71.5 slugs)
MASS_SLUG = 71.5
WING_AREA = 174.0       # ft²
WING_SPAN = 36.1        # ft
CHORD = 4.9             # ft (mean aerodynamic chord)
I_XX = 948.0             # slug·ft²
I_YY = 1346.0            # slug·ft²
I_ZZ = 1967.0            # slug·ft²
I_XZ = 0.0

# Engine
MAX_THRUST = 580.0       # lbs (160 HP Lycoming at sea level)

# Stability derivatives (Cessna 172 at cruise)
CL0 = 0.307
CLa = 4.41               # per rad
CLq = 7.95
CLde = 0.43
CLad = 1.7               # alpha-dot

CD0 = 0.0270
CDa = 0.121              # quadratic drag polar approx
K_drag = 0.054           # induced drag factor

Cm0 = 0.04
Cma = -0.613
Cmq = -12.4
Cmde = -1.122
Cmad = -4.36

CYb = -0.31
CYp = -0.037
CYr = 0.21
CYdr = 0.187

Clb = -0.0895
Clp = -0.47
Clr = 0.096
Clda = 0.229
Cldr = 0.0147

Cnb = 0.065
Cnp = -0.03
Cnr = -0.099
Cnda = -0.0216
Cndr = -0.069

# Atmosphere (ISA sea level)
RHO_SL = 0.002378        # slug/ft³
TEMP_SL = 518.67          # Rankine
LAPSE_RATE = 0.003566     # R/ft

GRAVITY = 32.174          # ft/s²


def atmosphere(altitude_ft):
    """ISA atmosphere model. Returns density (slug/ft³)."""
    temp = max(TEMP_SL - LAPSE_RATE * altitude_ft, 390.0)  # Tropopause floor
    rho = RHO_SL * (temp / TEMP_SL) ** 4.256
    return rho


class FlightDynamics:
    """6-DOF flight dynamics integrator for Cessna 172."""

    def __init__(self):
        # State: [x, y, z, u, v, w, phi, theta, psi, p, q, r]
        self.state = np.zeros(12, dtype=np.float64)
        # Start on runway: heading north, at rest, on ground
        self.state[2] = 0.0   # Ground level
        self.state[8] = np.deg2rad(4.0)  # SN65 runway heading
        self.on_ground = True
        self.v_liftoff = 54.0 * 1.68781  # V_rotate in fps

    def get_state(self):
        return self.state.copy()

    def _get_climb_rate(self):
        """Compute inertial vertical velocity (ft/s, positive = climbing)."""
        u, v, w = self.state[3], self.state[4], self.state[5]
        phi, theta = self.state[6], self.state[7]
        sp, cp = np.sin(theta), np.cos(theta)
        sr, cr = np.sin(phi), np.cos(phi)
        # NED z_dot is z-down; negate for z-up
        z_dot_ned = -sp * u + sr * cp * v + cr * cp * w
        return -z_dot_ned

    def set_state(self, state):
        self.state = np.array(state, dtype=np.float64)

    def step(self, controls, dt):
        """RK4 integration step.

        Args:
            controls: [throttle, aileron, elevator, rudder, flaps, spoiler, brake]
            dt: Time step in seconds
        """
        s = self.state
        k1 = self._derivatives(s, controls)
        k2 = self._derivatives(s + 0.5 * dt * k1, controls)
        k3 = self._derivatives(s + 0.5 * dt * k2, controls)
        k4 = self._derivatives(s + dt * k3, controls)
        self.state = s + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

        # Ground contact model
        if self.on_ground:
            # Keep on ground plane
            self.state[2] = 0.0
            self.state[6] = 0.0   # Wings level
            self.state[9] = 0.0   # No roll rate
            # Allow pitch to build from elevator
            self.state[7] = np.clip(self.state[7], np.deg2rad(-1.0), np.deg2rad(12.0))

            # Liftoff check: speed > Vr and positive pitch attitude
            if (self.state[3] > self.v_liftoff and
                    self.state[7] > np.deg2rad(5.0)):
                self.on_ground = False
                # Give initial upward push so z goes positive next step
                self.state[2] = 1.0
        else:
            # Airborne — only land if descending through ground
            if self.state[2] <= 0.0:
                z_dot = self._get_climb_rate()
                if z_dot < -1.0:
                    # Descending into ground → touchdown
                    self.on_ground = True
                    self.state[2] = 0.0
                    self.state[5] = 0.0  # Kill vertical velocity
                else:
                    # Climbing or barely sinking — clamp at ground but stay airborne
                    self.state[2] = 0.1

        # Normalize heading to [0, 2π)
        self.state[8] = self.state[8] % (2 * np.pi)

    def _derivatives(self, state, controls):
        """Compute state derivatives from current state and controls."""
        x, y, z, u, v, w, phi, theta, psi, p, q, r = state
        throttle, da, de, dr, flaps, spoiler, brake = controls

        # Airspeed and angles
        V = max(np.sqrt(u**2 + v**2 + w**2), 1.0)  # Prevent division by zero
        alpha = np.arctan2(w, max(u, 1.0))
        beta = np.arcsin(np.clip(v / V, -1, 1))

        # Atmosphere
        rho = atmosphere(z)
        qbar = 0.5 * rho * V**2  # Dynamic pressure

        # Non-dimensional rates
        p_hat = p * WING_SPAN / (2 * V)
        q_hat = q * CHORD / (2 * V)
        r_hat = r * WING_SPAN / (2 * V)

        # --- Aerodynamic coefficients ---
        CL = CL0 + CLa * alpha + CLq * q_hat + CLde * de
        CD = CD0 + K_drag * CL**2
        CY = CYb * beta + CYp * p_hat + CYr * r_hat + CYdr * dr

        Cl = Clb * beta + Clp * p_hat + Clr * r_hat + Clda * da + Cldr * dr
        Cm = Cm0 + Cma * alpha + Cmq * q_hat + Cmde * de
        Cn = Cnb * beta + Cnp * p_hat + Cnr * r_hat + Cnda * da + Cndr * dr

        # Flaps effect (simplified)
        CL += 0.4 * flaps
        CD += 0.02 * flaps

        # Spoiler effect
        CL -= 0.3 * spoiler
        CD += 0.05 * spoiler

        # --- Forces (body frame) ---
        S = WING_AREA
        L = qbar * S * CL  # Lift
        D = qbar * S * CD  # Drag
        Y = qbar * S * CY  # Side force

        # Rotate aero forces from wind to body frame
        ca, sa = np.cos(alpha), np.sin(alpha)
        Xa = -D * ca + L * sa   # Along x-body (forward)
        Za = -D * sa - L * ca   # Along z-body (down in body)
        Ya = Y

        # Thrust (along x-body)
        T = throttle * MAX_THRUST * (rho / RHO_SL)  # Adjust for altitude

        # Gravity in body frame
        sp, cp = np.sin(theta), np.cos(theta)
        sr, cr = np.sin(phi), np.cos(phi)
        Gx = -GRAVITY * sp
        Gy = GRAVITY * cp * sr
        Gz = GRAVITY * cp * cr

        # Ground reaction (simple spring-damper when z ≈ 0)
        Fground_z = 0.0
        Fground_x = 0.0
        if z < 5.0:  # Near ground
            # Normal force (prevent sinking)
            penetration = max(0.0, -z)
            Fground_z = -(5000.0 * penetration + 200.0 * w) / MASS_SLUG
            if z <= 0.5:
                # Ground friction (braking + rolling resistance)
                mu = 0.02 + 0.4 * brake  # Rolling + braking
                friction = mu * max(MASS_SLUG * GRAVITY, 0)
                if u > 1.0:
                    Fground_x = -friction / MASS_SLUG
                elif u < -1.0:
                    Fground_x = friction / MASS_SLUG

        # Total specific forces (accelerations)
        ax = (Xa + T) / MASS_SLUG + Gx + Fground_x
        ay = Ya / MASS_SLUG + Gy
        az = Za / MASS_SLUG + Gz + Fground_z

        # --- Moments ---
        b = WING_SPAN
        c = CHORD
        L_moment = qbar * S * b * Cl   # Roll moment
        M_moment = qbar * S * c * Cm   # Pitch moment
        N_moment = qbar * S * b * Cn   # Yaw moment

        # Angular accelerations (simplified — ignore cross-coupling products)
        p_dot = L_moment / I_XX
        q_dot = M_moment / I_YY
        r_dot = N_moment / I_ZZ

        # --- Velocity derivatives (body frame, including Coriolis) ---
        u_dot = ax + r * v - q * w
        v_dot = ay - r * u + p * w
        w_dot = az + q * u - p * v

        # --- Euler angle rates ---
        # Kinematic equations
        phi_dot = p + (q * sr + r * cr) * np.tan(theta)
        theta_dot = q * cr - r * sr
        # Prevent division by zero near vertical
        cos_theta = max(abs(cp), 0.001) * np.sign(cp) if cp != 0 else 0.001
        psi_dot = (q * sr + r * cr) / cos_theta

        # --- Position derivatives ---
        # Body velocity to inertial frame (NED standard)
        cph, sph = np.cos(psi), np.sin(psi)
        ct, st = np.cos(theta), np.sin(theta)
        cfi, sfi = np.cos(phi), np.sin(phi)

        # Standard NED DCM gives: North_dot, East_dot
        # N_dot (y in our frame) = (ct*cph)*u + (sfi*st*cph - cfi*sph)*v + (cfi*st*cph + sfi*sph)*w
        # E_dot (x in our frame) = (ct*sph)*u + (sfi*st*sph + cfi*cph)*v + (cfi*st*sph - sfi*cph)*w
        y_dot = (ct*cph)*u + (sfi*st*cph - cfi*sph)*v + (cfi*st*cph + sfi*sph)*w  # North
        x_dot = (ct*sph)*u + (sfi*st*sph + cfi*cph)*v + (cfi*st*sph - sfi*cph)*w  # East
        # z_dot: NED gives z-down, negate for z-up convention
        z_dot_ned = (-st)*u + (sfi*ct)*v + (cfi*ct)*w
        z_dot = -z_dot_ned  # Positive = climbing

        return np.array([
            x_dot, y_dot, z_dot,
            u_dot, v_dot, w_dot,
            phi_dot, theta_dot, psi_dot,
            p_dot, q_dot, r_dot
        ])
