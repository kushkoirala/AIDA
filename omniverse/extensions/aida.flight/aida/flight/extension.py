"""
AIDA Flight Dynamics Extension for NVIDIA Omniverse.

Drives a Cessna 172 USD asset through a cross-country flight (SN65 -> KHUT)
using the generalized XC controller and 6-DOF flight dynamics.

Architecture:
    OnSimTick -> FlightDynamics.step() -> XCController.compute_action()
              -> Update USD Xform (position + orientation)
              -> Spin propeller based on throttle/RPM
              -> Update chase camera
              -> Update HUD overlay
"""

import math
import asyncio
import numpy as np
from pathlib import Path

try:
    import omni.ext
    import omni.kit.app
    import omni.usd
    import omni.timeline
    import carb
    from pxr import Usd, UsdGeom, Gf, Sdf
    HAS_OMNIVERSE = True
except ImportError:
    HAS_OMNIVERSE = False

from .dynamics import FlightDynamics
from .controller import XCController, AirportConfig
from .hud import FlightHUD


# Kansas airports
AIRPORTS = {
    "SN65": AirportConfig(
        icao="SN65", name="Lake Waltanna",
        x_ft=0.0, y_ft=0.0,
        elevation_ft=1448.0, runway_heading_deg=4.0
    ),
    "KHUT": AirportConfig(
        icao="KHUT", name="Hutchinson Regional",
        x_ft=-69882.0, y_ft=173228.0,   # x=East(West), y=North — ~35nm NW of SN65
        elevation_ft=1542.0, runway_heading_deg=314.0
    ),
}

# Cessna 172 propeller constants
PROP_RPM_IDLE = 600.0    # RPM at idle
PROP_RPM_MAX = 2700.0    # RPM at full throttle
PROP_RPM_RANGE = PROP_RPM_MAX - PROP_RPM_IDLE

# Aircraft model scale (model wingspan ~0.76 -> real 36 ft)
AIRCRAFT_SCALE = 47.0

# Chase camera offsets
CAM_BACK = 100.0   # ft behind aircraft
CAM_UP = 40.0      # ft above aircraft
CAM_PITCH = -10.0  # degrees pitch down


if HAS_OMNIVERSE:
    _BaseClass = omni.ext.IExt
else:
    _BaseClass = object


class AidaFlightExtension(_BaseClass):
    """Omniverse extension that runs the AIDA flight simulation."""

    def on_startup(self, ext_id):
        self._log("Flight extension starting up")

        self._settings = carb.settings.get_settings()
        self._dt = self._settings.get("/exts/aida.flight/dt") or 0.02
        self._sim_speed = self._settings.get("/exts/aida.flight/sim_speed") or 1.0
        self._origin_icao = self._settings.get("/exts/aida.flight/origin") or "SN65"
        self._dest_icao = self._settings.get("/exts/aida.flight/destination") or "KHUT"
        self._cruise_alt = self._settings.get("/exts/aida.flight/cruise_altitude_ft") or 5500.0

        # Flight state
        self._dynamics = None
        self._controller = None
        self._aircraft_prim = None
        self._sim_time = 0.0
        self._running = False
        self._last_phase = None

        # Propeller state
        self._propeller_prim = None
        self._prop_angle = 0.0
        self._prop_base_translate = None
        self._last_throttle = 0.0

        # Chase camera state
        self._camera_prim = None

        # Subscribe to timeline events (play/pause/stop)
        timeline = omni.timeline.get_timeline_interface()
        self._timeline_sub = timeline.get_timeline_event_stream().create_subscription_to_pop(
            self._on_timeline_event
        )

        # Subscribe to update loop
        self._update_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            self._on_update
        )

        # Apply render settings for atmosphere
        self._apply_render_settings()

        # Flight HUD overlay
        self._hud = FlightHUD(on_speed_change=self._on_speed_change)

        # Auto-open the flight scene (static scene, no baked animation)
        self._scene_path = (
            self._settings.get("/exts/aida.flight/scene_usd")
            or str(
                Path(__file__).resolve().parents[4]
                / "assets" / "environments" / "flight_scene.usd"
            )
        )
        asyncio.ensure_future(self._auto_open_scene())

        self._log(f"Route: {self._origin_icao} -> {self._dest_icao} at {self._cruise_alt} ft")

        # --- Network diagnostic (temporary) ---
        self._test_network()

    def on_shutdown(self):
        self._log("Flight extension shutting down")
        self._timeline_sub = None
        self._update_sub = None
        self._dynamics = None
        self._controller = None
        if self._hud:
            self._hud.destroy()
            self._hud = None

    def _on_speed_change(self, new_speed):
        """Called when user clicks a speed button in the HUD."""
        self._sim_speed = new_speed
        self._log(f"Sim speed changed to {new_speed}x")

    def _test_network(self):
        """Temporary: test DNS and HTTPS from within Kit process."""
        import socket
        import urllib.request
        tests = [
            ("api.cesium.com", 443),
            ("assets.ion.cesium.com", 443),
            ("dev.virtualearth.net", 443),
        ]
        for host, port in tests:
            try:
                result = socket.getaddrinfo(host, port, socket.AF_INET)
                ip = result[0][4][0] if result else "NO_RESULT"
                # Use log_warn so it shows in console output
                carb.log_warn(f"[NET-TEST] DNS OK: {host} -> {ip}")
            except Exception as e:
                carb.log_error(f"[NET-TEST] DNS FAIL: {host} -> {e}")
        # Quick HTTPS test
        try:
            req = urllib.request.urlopen("https://api.cesium.com/v1/assets", timeout=5)
            carb.log_warn(f"[NET-TEST] HTTPS OK: api.cesium.com status={req.status}")
        except Exception as e:
            carb.log_warn(f"[NET-TEST] HTTPS: api.cesium.com -> {e}")

    async def _auto_open_scene(self):
        """Open the flight scene if the current stage is empty."""
        import os
        context = omni.usd.get_context()
        stage = context.get_stage()
        if stage and stage.GetPrimAtPath('/World').IsValid():
            self._log("Scene already loaded")
            return
        if not os.path.exists(self._scene_path):
            self._log_error(f"Scene file not found: {self._scene_path}")
            return
        self._log(f"Auto-opening scene: {self._scene_path}")
        result, error = await context.open_stage_async(self._scene_path)
        if result:
            self._log("Flight scene loaded successfully")
        else:
            self._log_error(f"Failed to open scene: {error}")

    def _log(self, msg):
        if HAS_OMNIVERSE:
            carb.log_info(f"[AIDA] {msg}")
        else:
            print(f"[AIDA] {msg}")

    def _log_error(self, msg):
        if HAS_OMNIVERSE:
            carb.log_error(f"[AIDA] {msg}")
        else:
            print(f"[AIDA] ERROR: {msg}")

    def _apply_render_settings(self):
        """Set RTX render settings for atmospheric haze and better visuals."""
        s = self._settings
        s.set("/rtx/post/fog/enabled", True)
        s.set("/rtx/post/fog/fogColorR", 0.65)
        s.set("/rtx/post/fog/fogColorG", 0.75)
        s.set("/rtx/post/fog/fogColorB", 0.88)
        s.set("/rtx/post/fog/fogStartDist", 3000.0)
        s.set("/rtx/post/fog/fogEndDist", 200000.0)
        s.set("/rtx/post/fog/fogIntensity", 0.4)
        s.set("/rtx/post/tonemap/op", 6)  # ACES filmic
        s.set("/rtx/post/tonemap/filmIso", 100.0)
        s.set("/rtx/post/tonemap/cameraShutter", 60.0)
        s.set("/rtx/post/tonemap/fNumber", 8.0)
        self._log("Render settings applied (fog, tonemapping)")

    def _on_timeline_event(self, event):
        """Handle play/pause/stop from Omniverse timeline."""
        if event.type == int(omni.timeline.TimelineEventType.PLAY):
            self._start_simulation()
        elif event.type == int(omni.timeline.TimelineEventType.PAUSE):
            self._running = False
            self._log("Simulation paused")
        elif event.type == int(omni.timeline.TimelineEventType.STOP):
            self._running = False
            self._sim_time = 0.0
            self._prop_angle = 0.0
            self._log("Simulation stopped")

    def _start_simulation(self):
        """Initialize dynamics and controller, find aircraft prim."""
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            self._log_error("No USD stage open")
            return

        # Find the aircraft prim
        aircraft_path = self._settings.get("/exts/aida.flight/aircraft_usd") or ""
        if aircraft_path:
            self._aircraft_prim = stage.GetPrimAtPath(aircraft_path)
        else:
            for prim in stage.Traverse():
                if prim.GetName() == 'Cessna172' and prim.IsA(UsdGeom.Xform):
                    self._aircraft_prim = prim
                    break

        if not self._aircraft_prim or not self._aircraft_prim.IsValid():
            self._log_error("Aircraft prim not found in stage")
            return

        # Find propeller prim
        self._find_propeller(stage)

        # Prepare aircraft xform (clear any existing ops, set up fresh)
        aircraft_xform = UsdGeom.Xformable(self._aircraft_prim)
        aircraft_xform.ClearXformOpOrder()
        self._translate_op = aircraft_xform.AddTranslateOp()
        self._orient_op = aircraft_xform.AddOrientOp()
        self._scale_op = aircraft_xform.AddScaleOp()
        self._scale_op.Set(Gf.Vec3f(AIRCRAFT_SCALE, AIRCRAFT_SCALE, AIRCRAFT_SCALE))

        # Prepare camera xform
        self._camera_prim = None
        cam_prim = stage.GetPrimAtPath('/World/Camera/FlightCam')
        if cam_prim and cam_prim.IsValid():
            self._camera_prim = cam_prim
            cam_xform = UsdGeom.Xformable(cam_prim)
            cam_xform.ClearXformOpOrder()
            self._cam_translate_op = cam_xform.AddTranslateOp()
            self._cam_orient_op = cam_xform.AddRotateXYZOp()

        # Prepare propeller xform
        if self._propeller_prim:
            prop_xform = UsdGeom.Xformable(self._propeller_prim)
            prop_xform.ClearXformOpOrder()
            self._prop_translate_op = prop_xform.AddTranslateOp()
            self._prop_translate_op.Set(self._prop_base_translate)
            self._prop_rotate_op = prop_xform.AddRotateYOp()

        # Initialize dynamics
        self._dynamics = FlightDynamics()

        # Initialize controller
        origin = AIRPORTS.get(self._origin_icao)
        dest = AIRPORTS.get(self._dest_icao)
        if not origin or not dest:
            self._log_error(f"Unknown airport: {self._origin_icao} or {self._dest_icao}")
            return

        self._controller = XCController(origin, dest, self._cruise_alt)
        self._sim_time = 0.0
        self._prop_angle = 0.0
        self._last_throttle = 0.0
        self._running = True
        self._last_phase = None

        # Switch viewport to chase camera
        self._activate_chase_camera()

        self._log(f"Simulation started: {self._origin_icao} -> {self._dest_icao}")
        self._log(f"Aircraft prim: {self._aircraft_prim.GetPath()}")

    def _find_propeller(self, stage):
        """Locate the propeller prim inside the referenced Cessna geometry."""
        aircraft_path = self._aircraft_prim.GetPath()
        prop_path = aircraft_path.AppendPath('ModelOffset/Center/Propeller')
        prop_prim = stage.GetPrimAtPath(prop_path)

        if prop_prim and prop_prim.IsValid():
            self._propeller_prim = prop_prim
            # Read the base translation before we clear xform ops
            xformable = UsdGeom.Xformable(prop_prim)
            self._prop_base_translate = Gf.Vec3d(0, 0, 0)
            for op in xformable.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    self._prop_base_translate = op.Get()
                    break
            self._log(f"Propeller found at {prop_path}")
        else:
            self._propeller_prim = None
            self._log("Propeller prim not found — propeller animation disabled")

    def _activate_chase_camera(self):
        """Switch the viewport to the FlightCam."""
        if not self._camera_prim:
            return
        try:
            from omni.kit.viewport.utility import get_active_viewport
            viewport = get_active_viewport()
            if viewport:
                viewport.set_active_camera('/World/Camera/FlightCam')
                self._log("Viewport camera set to FlightCam")
        except Exception as e:
            self._log(f"Could not set viewport camera: {e}")

    def _on_update(self, event):
        """Called every frame — advance simulation and update USD."""
        if not self._running or self._dynamics is None or self._controller is None:
            return

        # Advance by dt * sim_speed
        dt = self._dt * self._sim_speed
        self._sim_time += dt

        # Get current state from dynamics
        state = self._dynamics.get_state()

        # Compute control action from XC controller
        action = self._controller.compute_action(state, self._sim_time)

        # Step dynamics
        self._dynamics.step(action, dt)

        # Get updated state
        new_state = self._dynamics.get_state()

        # Update all USD transforms
        self._update_aircraft(new_state)
        self._update_propeller(action[0], dt)
        self._update_chase_camera(new_state)

        # Log phase transitions
        phase = self._controller.get_phase_name()
        if phase != self._last_phase:
            alt_ft = new_state[2]
            speed_kts = np.sqrt(new_state[3]**2 + new_state[4]**2 + new_state[5]**2) / 1.68781
            hdg = np.rad2deg(new_state[8]) % 360
            self._log(
                f"Phase: {self._last_phase or 'START'} -> {phase}  "
                f"alt={alt_ft:.0f}ft  spd={speed_kts:.0f}kts  hdg={hdg:.1f}deg  "
                f"t={self._sim_time:.0f}s"
            )
            self._last_phase = phase

        # Periodic telemetry
        if self._sim_time % 10.0 < dt:
            alt_ft = new_state[2]
            speed_kts = np.sqrt(new_state[3]**2 + new_state[4]**2 + new_state[5]**2) / 1.68781
            self._log(f"t={self._sim_time:.0f}s  {phase}  alt={alt_ft:.0f}ft  spd={speed_kts:.0f}kts")

        # Update HUD overlay
        if self._hud:
            dest = AIRPORTS.get(self._dest_icao)
            self._hud.update(new_state, phase, self._sim_time,
                             dest.x_ft if dest else 0.0,
                             dest.y_ft if dest else 0.0,
                             self._origin_icao, self._dest_icao)

    def _update_aircraft(self, state):
        """Write flight state to USD prim.

        Uses the SAME transform math as bake_flight_usd.py:
        - Position: sim (x=east, y=north, z=up) -> USD Y-up (x=east, y=up, z=-north)
        - Orientation: heading psi converted from NED to ENU before quaternion build
        """
        x_ft = float(state[0])
        y_ft = float(state[1])
        z_ft = float(state[2])
        phi = float(state[6])    # Roll
        theta = float(state[7])  # Pitch
        psi = float(state[8])    # Heading (from north, CW)

        # Position: sim -> USD Y-up
        self._translate_op.Set(Gf.Vec3d(x_ft, z_ft, -y_ft))

        # Orientation: convert heading from NED (north, CW) to ENU (east, CCW)
        # This matches bake_flight_usd.py exactly
        psi_enu = math.pi / 2 - psi
        cy, sy = math.cos(psi_enu / 2), math.sin(psi_enu / 2)
        cp, sp = math.cos(theta / 2), math.sin(theta / 2)
        cr, sr = math.cos(phi / 2), math.sin(phi / 2)

        # ZYX Euler to quaternion
        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy

        # Remap to Y-up: swap Y and Z
        self._orient_op.Set(Gf.Quatf(qw, qx, qz, -qy))

    def _update_propeller(self, throttle, dt):
        """Spin the propeller based on throttle setting."""
        if not self._propeller_prim:
            return

        rpm = PROP_RPM_IDLE + throttle * PROP_RPM_RANGE
        deg_per_sec = rpm * 360.0 / 60.0
        self._prop_angle += deg_per_sec * dt
        self._prop_angle = self._prop_angle % 360.0
        self._prop_rotate_op.Set(float(self._prop_angle))

    def _update_chase_camera(self, state):
        """Position chase camera behind and above the aircraft.

        Uses the SAME math as bake_flight_usd.py _write_keyframe().
        """
        if not self._camera_prim:
            return

        x_ft = float(state[0])
        y_ft = float(state[1])
        z_ft = float(state[2])
        psi = float(state[8])

        cos_psi = math.cos(psi)
        sin_psi = math.sin(psi)

        cam_east = x_ft - CAM_BACK * sin_psi
        cam_north = y_ft - CAM_BACK * cos_psi
        cam_alt = z_ft + CAM_UP

        # USD Y-up: (east, up, -north)
        self._cam_translate_op.Set(Gf.Vec3d(cam_east, cam_alt, -cam_north))

        hdg_deg = math.degrees(psi)
        self._cam_orient_op.Set(Gf.Vec3f(CAM_PITCH, -hdg_deg, 0.0))
