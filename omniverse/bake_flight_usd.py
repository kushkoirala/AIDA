#!/usr/bin/env python3
"""
Bake AIDA flight simulation into a USD animation.

Runs the headless flight sim and writes time-sampled Xform transforms
for the Cessna 172 (including propeller spin) into the scene USD. The
resulting file can be played back in any USD viewer (usdview, Blender,
Omniverse).

Usage:
    python bake_flight_usd.py
    python bake_flight_usd.py --sim-speed 4    # Bake at 4x (fewer frames)
    python bake_flight_usd.py --fps 30         # 30 keyframes per sim-second

Output: assets/environments/flight_animated.usd
"""

import sys
import math
import argparse
import numpy as np
from pathlib import Path

# Add the extension path for dynamics/controller imports
sys.path.insert(0, str(Path(__file__).parent / 'extensions' / 'aida.flight'))

from pxr import Usd, UsdGeom, Gf, Sdf, Vt
from aida.flight.dynamics import FlightDynamics
from aida.flight.controller import XCController, AirportConfig

# Cessna 172 propeller RPM range
PROP_RPM_IDLE = 600.0
PROP_RPM_MAX = 2700.0
PROP_RPM_RANGE = PROP_RPM_MAX - PROP_RPM_IDLE


def bake_flight(output_path: Path, scene_path: Path,
                fps: float = 24.0, sim_speed: float = 1.0,
                max_sim_time: float = 2000.0):
    """Run the simulation and bake transforms into USD."""

    # Open the scene as a template
    src_stage = Usd.Stage.Open(str(scene_path))
    if not src_stage:
        print(f"ERROR: Cannot open scene: {scene_path}")
        return

    # Create output stage by copying (flatten) the source
    stage = Usd.Stage.CreateNew(str(output_path))
    # Copy layer content
    stage.GetRootLayer().TransferContent(src_stage.GetRootLayer())
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))

    # Set stage time metadata
    stage.SetStartTimeCode(0)
    stage.SetTimeCodesPerSecond(fps)

    # Find the aircraft prim
    aircraft_prim = stage.GetPrimAtPath('/World/Cessna172')
    if not aircraft_prim.IsValid():
        print("ERROR: /World/Cessna172 not found in scene")
        return

    # Find the camera prim for chase camera animation
    cam_prim = stage.GetPrimAtPath('/World/Camera/FlightCam')

    # Set up Xformable for the aircraft
    aircraft_xform = UsdGeom.Xformable(aircraft_prim)
    aircraft_xform.ClearXformOpOrder()
    translate_op = aircraft_xform.AddTranslateOp()
    orient_op = aircraft_xform.AddOrientOp()
    # Scale the referenced model to real-world feet dimensions
    # Model wingspan ~0.76 units, real C172 wingspan = 36 ft -> scale ~47
    scale_op = aircraft_xform.AddScaleOp()
    scale_op.Set(Gf.Vec3f(47.0, 47.0, 47.0))

    # Set up propeller Xformable
    prop_prim = stage.GetPrimAtPath('/World/Cessna172/ModelOffset/Center/Propeller')
    prop_translate_op = None
    prop_rotate_op = None
    prop_base_translate = Gf.Vec3d(0, 0, 0)
    if prop_prim and prop_prim.IsValid():
        prop_xform = UsdGeom.Xformable(prop_prim)
        # Read base translation before clearing
        for op in prop_xform.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                prop_base_translate = op.Get()
                break
        prop_xform.ClearXformOpOrder()
        prop_translate_op = prop_xform.AddTranslateOp()
        prop_translate_op.Set(prop_base_translate)  # Static base position
        prop_rotate_op = prop_xform.AddRotateYOp()
        print(f"  Propeller found at /World/Cessna172/ModelOffset/Center/Propeller")
    else:
        print(f"  WARNING: Propeller prim not found — skipping propeller animation")

    # Set up camera Xformable if present
    cam_xform = None
    cam_translate_op = None
    cam_orient_op = None
    if cam_prim and cam_prim.IsValid():
        cam_xform = UsdGeom.Xformable(cam_prim)
        cam_xform.ClearXformOpOrder()
        cam_translate_op = cam_xform.AddTranslateOp()
        cam_orient_op = cam_xform.AddRotateXYZOp()

    # Initialize simulation
    origin = AirportConfig("SN65", "Lake Waltanna", 0.0, 0.0, 1448.0, 4.0)
    dest = AirportConfig("KHUT", "Hutchinson Regional", 173228.0, -69882.0, 1542.0, 314.0)

    dynamics = FlightDynamics()
    controller = XCController(origin, dest, cruise_altitude_ft=5500.0)

    dt = 0.02
    sim_time = 0.0
    frame = 0
    keyframe_interval = 1.0 / fps  # Sim-seconds between keyframes
    next_keyframe_time = 0.0
    last_phase = None
    prop_angle = 0.0  # Cumulative propeller rotation in degrees

    print(f"Baking flight animation: SN65 -> KHUT")
    print(f"  FPS: {fps}  Sim speed: {sim_speed}x")
    print(f"  Output: {output_path}")
    print(f"{'='*60}")

    max_steps = int(max_sim_time / dt)

    for step in range(max_steps):
        state = dynamics.get_state()
        action = controller.compute_action(state, sim_time)
        dynamics.step(action, dt)
        sim_time += dt

        # Accumulate propeller rotation
        throttle = action[0]
        rpm = PROP_RPM_IDLE + throttle * PROP_RPM_RANGE
        prop_angle += (rpm * 6.0) * dt  # rpm * 360 / 60 * dt

        phase = controller.get_phase_name()
        if phase != last_phase:
            alt = state[2]
            spd = np.sqrt(state[3]**2 + state[4]**2 + state[5]**2) / 1.68781
            hdg = np.rad2deg(state[8]) % 360
            print(f"  t={sim_time:7.1f}s  {last_phase or 'START':20s} -> {phase:20s}  "
                  f"alt={alt:7.0f}ft  spd={spd:5.0f}kts  hdg={hdg:5.1f}deg")
            last_phase = phase

        if phase == "LANDED":
            print(f"\n  LANDED at t={sim_time:.1f}s")
            _write_keyframe(state, frame, translate_op, orient_op,
                          cam_translate_op, cam_orient_op,
                          prop_rotate_op, prop_angle)
            frame += 1
            break

        # Write keyframes at the specified FPS
        if sim_time >= next_keyframe_time:
            _write_keyframe(state, frame, translate_op, orient_op,
                          cam_translate_op, cam_orient_op,
                          prop_rotate_op, prop_angle)
            frame += 1
            next_keyframe_time += keyframe_interval

        # Progress
        if step % 10000 == 0 and step > 0:
            alt = state[2]
            spd = np.sqrt(state[3]**2 + state[4]**2 + state[5]**2) / 1.68781
            dist_nm = np.sqrt((state[0]-dest.x_ft)**2 + (state[1]-dest.y_ft)**2) / 6076.12
            print(f"  t={sim_time:7.1f}s  {phase:20s}  alt={alt:7.0f}ft  "
                  f"spd={spd:5.0f}kts  dtd={dist_nm:.1f}nm  [{frame} frames]")

    # Set end time
    stage.SetEndTimeCode(frame - 1)

    # Save
    stage.Save()
    print(f"\n{'='*60}")
    print(f"Animation baked: {frame} keyframes ({frame/fps:.1f}s at {fps} fps)")
    print(f"Saved to: {output_path}")
    print(f"\nView with:  usdview {output_path}")
    print(f"Or import into Blender / Omniverse")


def _write_keyframe(state, frame, translate_op, orient_op,
                    cam_translate_op, cam_orient_op,
                    prop_rotate_op, prop_angle):
    """Write one keyframe of aircraft, propeller, and camera transforms."""
    x_ft = float(state[0])
    y_ft = float(state[1])
    z_ft = float(state[2])
    phi = float(state[6])
    theta = float(state[7])
    psi = float(state[8])

    # Aircraft position: sim (x=east, y=north, z=up) -> USD Y-up (x=east, y=up, z=-north)
    translate_op.Set(Gf.Vec3d(x_ft, z_ft, -y_ft), frame)

    # Aircraft orientation: aerospace Euler -> quaternion -> USD Y-up
    # psi is heading (from North, CW positive) but the ZYX Euler formula
    # expects a math angle (from East, CCW).  Convert: psi_enu = pi/2 - psi
    psi_enu = math.pi / 2 - psi
    cy, sy = math.cos(psi_enu / 2), math.sin(psi_enu / 2)
    cp, sp = math.cos(theta / 2), math.sin(theta / 2)
    cr, sr = math.cos(phi / 2), math.sin(phi / 2)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy

    # Remap to Y-up: swap Y and Z
    orient_op.Set(Gf.Quatf(qw, qx, qz, -qy), frame)

    # Propeller rotation
    if prop_rotate_op:
        prop_rotate_op.Set(float(prop_angle % 360.0), frame)

    # Chase camera: behind and above the aircraft
    if cam_translate_op:
        cam_back = 100.0   # ft behind
        cam_up = 40.0      # ft above

        cos_psi = math.cos(psi)
        sin_psi = math.sin(psi)

        cam_east = x_ft - cam_back * sin_psi
        cam_north = y_ft - cam_back * cos_psi
        cam_alt = z_ft + cam_up

        cam_translate_op.Set(Gf.Vec3d(cam_east, cam_alt, -cam_north), frame)

        hdg_deg = math.degrees(psi)
        cam_yaw = -hdg_deg
        cam_pitch = -10.0
        cam_orient_op.Set(Gf.Vec3f(cam_pitch, cam_yaw, 0.0), frame)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Bake AIDA flight into USD animation')
    parser.add_argument('--fps', type=float, default=24.0,
                        help='Keyframes per sim-second (default: 24)')
    parser.add_argument('--sim-speed', type=float, default=1.0,
                        help='Not used (bakes at full resolution)')
    parser.add_argument('--max-time', type=float, default=2000.0,
                        help='Max sim time in seconds (default: 2000)')
    args = parser.parse_args()

    env_dir = Path(__file__).resolve().parent / 'assets' / 'environments'
    scene = env_dir / 'flight_scene.usd'
    output = env_dir / 'flight_animated.usd'
    bake_flight(output, scene, fps=args.fps, max_sim_time=args.max_time)
