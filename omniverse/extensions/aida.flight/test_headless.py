"""
Headless test of AIDA flight dynamics + XC controller.
Verifies the simulation runs correctly without Omniverse.
"""

import sys
sys.path.insert(0, '.')

import numpy as np
from aida.flight.dynamics import FlightDynamics
from aida.flight.controller import XCController, AirportConfig

# Airports
origin = AirportConfig("SN65", "Lake Waltanna", 0.0, 0.0, 1448.0, 4.0)
dest = AirportConfig("KHUT", "Hutchinson Regional", 173228.0, -69882.0, 1542.0, 314.0)

dynamics = FlightDynamics()
controller = XCController(origin, dest, cruise_altitude_ft=5500.0)

dt = 0.02
sim_time = 0.0
last_phase = None

print("AIDA Headless Flight Test: SN65 -> KHUT")
print("=" * 60)

for step in range(250000):  # ~5000 seconds of sim time (full XC flight with approach)
    state = dynamics.get_state()
    action = controller.compute_action(state, sim_time)
    dynamics.step(action, dt)
    sim_time += dt

    phase = controller.get_phase_name()
    if phase != last_phase:
        alt = state[2]
        spd = np.sqrt(state[3]**2 + state[4]**2 + state[5]**2) / 1.68781
        hdg = np.rad2deg(state[8]) % 360
        print(f"  t={sim_time:7.1f}s  Phase: {last_phase or 'START':20s} -> {phase:20s}  "
              f"alt={alt:7.0f}ft  spd={spd:5.0f}kts  hdg={hdg:5.1f}°")
        last_phase = phase

    if phase == "LANDED":
        print(f"\n  LANDED at t={sim_time:.1f}s")
        break

    # Progress every 100s
    if step % 5000 == 0 and step > 0:
        alt = state[2]
        spd = np.sqrt(state[3]**2 + state[4]**2 + state[5]**2) / 1.68781
        hdg = np.rad2deg(state[8]) % 360
        dx = state[0] - dest.x_ft
        dy = state[1] - dest.y_ft
        dist_dest_nm = np.sqrt(dx**2 + dy**2) / 6076.12
        print(f"  t={sim_time:7.1f}s  {phase:20s}  alt={alt:7.0f}ft  "
              f"spd={spd:5.0f}kts  hdg={hdg:5.1f}  dtd={dist_dest_nm:.1f}nm")

state = dynamics.get_state()
print(f"\nFinal position: x={state[0]:.0f}ft  y={state[1]:.0f}ft  z={state[2]:.1f}ft")
print(f"Final phase: {controller.get_phase_name()}")
