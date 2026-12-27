"""
AIDA Flight HUD — omni.ui overlay for Omniverse Kit.

Displays flight telemetry (altitude, speed, heading, phase, vertical speed,
distance to destination, sim time) and provides speed controls (1x, 2x, 3x).

Styled to match the Udaan/AIDA web viewer aesthetic.
"""

import math

try:
    import omni.ui as ui
    HAS_UI = True
except ImportError:
    HAS_UI = False


# Color palette (matching AIDA viewer)
_BG = ui.color(0, 0, 0, 140) if HAS_UI else None          # Panel bg
_TEXT = ui.color(230, 237, 243) if HAS_UI else None         # Primary text
_MUTED = ui.color(157, 165, 180) if HAS_UI else None       # Labels
_ACCENT = ui.color(125, 211, 252) if HAS_UI else None      # Cyan accent
_WARN = ui.color(251, 191, 36) if HAS_UI else None         # Phase text
_OK = ui.color(52, 211, 153) if HAS_UI else None           # Green
_SPEED_ACTIVE = ui.color(45, 74, 45) if HAS_UI else None   # Active btn bg
_SPEED_IDLE = ui.color(31, 42, 61) if HAS_UI else None     # Idle btn bg
_BORDER = ui.color(40, 54, 76) if HAS_UI else None         # Border


class FlightHUD:
    """Flight information HUD overlay for Omniverse viewport."""

    def __init__(self, on_speed_change=None):
        self._on_speed_change = on_speed_change
        self._window = None
        self._speed = 1.0

        # Telemetry labels (updated each frame)
        self._alt_label = None
        self._spd_label = None
        self._hdg_label = None
        self._vs_label = None
        self._phase_label = None
        self._time_label = None
        self._dist_label = None
        self._route_label = None
        self._speed_labels = {}

        # VS tracking
        self._prev_alt = 0.0
        self._prev_time = 0.0

        if HAS_UI:
            self._build_ui()

    def _build_ui(self):
        """Construct the HUD window with omni.ui."""
        self._window = ui.Window(
            "AIDA Flight", width=320, height=460,
            flags=(ui.WINDOW_FLAGS_NO_SCROLLBAR),
        )
        self._window.frame.set_style({
            "Window": {"background_color": _BG, "border_radius": 10},
            "Label": {"color": _TEXT, "font_size": 14},
            "Button": {"border_radius": 6, "margin": 2},
        })

        with self._window.frame:
            with ui.VStack(spacing=6):
                # Title bar
                with ui.HStack(height=28):
                    ui.Label("AIDA FLIGHT", style={"color": _ACCENT, "font_size": 16})
                    ui.Spacer()
                    self._route_label = ui.Label("SN65 > KHUT",
                        style={"color": _MUTED, "font_size": 12}, alignment=ui.Alignment.RIGHT)

                ui.Line(style={"color": _BORDER}, height=1)

                # Compass heading (big number)
                with ui.HStack(height=50):
                    ui.Spacer()
                    with ui.VStack(width=0):
                        self._hdg_label = ui.Label("004",
                            style={"color": _ACCENT, "font_size": 36},
                            alignment=ui.Alignment.CENTER)
                        ui.Label("HDG", style={"color": _MUTED, "font_size": 10},
                                 alignment=ui.Alignment.CENTER)
                    ui.Spacer()

                ui.Spacer(height=2)

                # Primary flight params — ALT / SPD / VS
                with ui.HStack(height=60, spacing=8):
                    self._build_param_box("ALT", "0", "ft", "_alt_label")
                    self._build_param_box("SPD", "0", "kts", "_spd_label")
                    self._build_param_box("VS", "0", "fpm", "_vs_label")

                ui.Spacer(height=2)
                ui.Line(style={"color": _BORDER}, height=1)

                # Phase display
                with ui.HStack(height=24):
                    ui.Label("PHASE", style={"color": _MUTED, "font_size": 11})
                    ui.Spacer()
                    self._phase_label = ui.Label("INITIALIZING",
                        style={"color": _WARN, "font_size": 13},
                        alignment=ui.Alignment.RIGHT)

                # Telemetry grid
                with ui.VStack(spacing=4):
                    self._build_grid_row("Sim Time", "0:00", "_time_label")
                    self._build_grid_row("Dist to Dest", "0.0 nm", "_dist_label")

                ui.Spacer(height=4)
                ui.Line(style={"color": _BORDER}, height=1)

                # Speed controls
                ui.Label("SIM SPEED", style={"color": _MUTED, "font_size": 11})
                with ui.HStack(height=32, spacing=4):
                    for spd in [1, 2, 3, 4, 8]:
                        self._build_speed_btn(spd)

    def _build_param_box(self, label, default, unit, attr_name):
        """Build a single flight parameter display box."""
        with ui.ZStack():
            ui.Rectangle(style={"background_color": ui.color(0, 0, 0, 80),
                                "border_radius": 8})
            with ui.VStack(spacing=0):
                ui.Spacer(height=4)
                ui.Label(label, style={"color": _MUTED, "font_size": 10},
                         alignment=ui.Alignment.CENTER)
                lbl = ui.Label(default,
                    style={"color": _TEXT, "font_size": 22},
                    alignment=ui.Alignment.CENTER)
                setattr(self, attr_name, lbl)
                ui.Label(unit, style={"color": _MUTED, "font_size": 10},
                         alignment=ui.Alignment.CENTER)
                ui.Spacer(height=4)

    def _build_grid_row(self, label_text, default_value, attr_name):
        """Build a label: value row."""
        with ui.HStack(height=20):
            ui.Label(label_text, style={"color": _MUTED, "font_size": 12}, width=120)
            lbl = ui.Label(default_value,
                style={"color": _TEXT, "font_size": 13},
                alignment=ui.Alignment.RIGHT)
            setattr(self, attr_name, lbl)

    def _build_speed_btn(self, speed_val):
        """Build a speed control button."""
        label = f"{speed_val}x"
        is_active = (speed_val == 1)
        bg = _SPEED_ACTIVE if is_active else _SPEED_IDLE

        btn = ui.Button(label, width=50, height=28,
            style={"background_color": bg, "color": _TEXT,
                    "border_color": _BORDER, "font_size": 13},
            clicked_fn=lambda s=speed_val: self._set_speed(s))
        self._speed_labels[speed_val] = btn

    def _set_speed(self, speed_val):
        """Handle speed button click."""
        self._speed = float(speed_val)
        # Update button styles
        for spd, btn in self._speed_labels.items():
            bg = _SPEED_ACTIVE if spd == speed_val else _SPEED_IDLE
            btn.set_style({"background_color": bg})
        if self._on_speed_change:
            self._on_speed_change(self._speed)

    def get_speed(self):
        return self._speed

    def update(self, state, phase, sim_time, dest_x=0.0, dest_y=0.0,
               origin_icao="SN65", dest_icao="KHUT"):
        """Update HUD with current flight state.

        Args:
            state: 12-element state vector [x,y,z,u,v,w,phi,theta,psi,p,q,r]
            phase: Flight phase name string
            sim_time: Current simulation time in seconds
            dest_x, dest_y: Destination position in feet (sim frame)
        """
        if not HAS_UI or self._window is None:
            return

        import numpy as np

        x, y, z = state[0], state[1], state[2]
        u, v, w = state[3], state[4], state[5]
        psi = state[8]

        # Airspeed (kts)
        speed_fps = math.sqrt(u**2 + v**2 + w**2)
        speed_kts = speed_fps / 1.68781

        # Heading (deg)
        hdg_deg = math.degrees(psi) % 360

        # Altitude (ft)
        alt_ft = z

        # Vertical speed (fpm)
        dt = sim_time - self._prev_time
        if dt > 0.1:
            vs_fpm = (alt_ft - self._prev_alt) / dt * 60.0
            self._prev_alt = alt_ft
            self._prev_time = sim_time
        else:
            vs_fpm = 0.0

        # Distance to destination (nm)
        dist_ft = math.sqrt((x - dest_x)**2 + (y - dest_y)**2)
        dist_nm = dist_ft / 6076.12

        # Format sim time as M:SS
        minutes = int(sim_time) // 60
        seconds = int(sim_time) % 60
        time_str = f"{minutes}:{seconds:02d}"

        # Update labels
        if self._alt_label:
            self._alt_label.text = f"{alt_ft:.0f}"
        if self._spd_label:
            self._spd_label.text = f"{speed_kts:.0f}"
        if self._hdg_label:
            self._hdg_label.text = f"{hdg_deg:03.0f}"
        if self._vs_label:
            self._vs_label.text = f"{vs_fpm:+.0f}"
        if self._phase_label:
            self._phase_label.text = phase
        if self._time_label:
            self._time_label.text = time_str
        if self._dist_label:
            self._dist_label.text = f"{dist_nm:.1f} nm"
        if self._route_label:
            self._route_label.text = f"{origin_icao} > {dest_icao}"

    def destroy(self):
        if self._window:
            self._window.destroy()
            self._window = None
