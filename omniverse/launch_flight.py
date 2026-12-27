#!/usr/bin/env python3
"""
Launch AIDA flight simulation in Omniverse Kit.

Starts Kit with the aida.flight extension enabled, opens the flight scene,
and runs the simulation. Press play in the viewport to start flying.

Usage:
    python launch_flight.py
    python launch_flight.py --autoplay        # Start simulation immediately
    python launch_flight.py --sim-speed 4.0   # 4x speed
    python launch_flight.py --headless         # No viewport (batch render)
"""

import sys
import argparse
from pathlib import Path

# Paths
OMNIVERSE_ROOT = Path(__file__).resolve().parent
EXTENSION_DIR = OMNIVERSE_ROOT / 'extensions' / 'aida.flight'
SCENE_USD = OMNIVERSE_ROOT / 'assets' / 'environments' / 'flight_scene.usd'

# Kit must be the first Omniverse import
from omni.kit_app import KitApp


def build_kit_args(args):
    """Build Kit command-line arguments."""
    kit_args = [
        # Enable our extension
        '--ext-folder', str(OMNIVERSE_ROOT / 'extensions'),
        '--enable', 'aida.flight',

        # Core extensions needed for rendering + viewport
        '--enable', 'omni.kit.window.viewport',
        '--enable', 'omni.kit.renderer.core',
        '--enable', 'omni.hydra.rtx',
        '--enable', 'omni.kit.usd',
        '--enable', 'omni.timeline',
        '--enable', 'omni.physx',

        # Open the scene on startup
        '--open', str(SCENE_USD),

        # Settings for our extension
        f'--/exts/aida.flight/sim_speed={args.sim_speed}',
        f'--/exts/aida.flight/cruise_altitude_ft={args.cruise_alt}',
        f'--/exts/aida.flight/origin={args.origin}',
        f'--/exts/aida.flight/destination={args.dest}',
    ]

    if args.headless:
        kit_args.append('--no-window')

    return kit_args


def main():
    parser = argparse.ArgumentParser(description='AIDA Flight Simulation in Omniverse')
    parser.add_argument('--autoplay', action='store_true',
                        help='Start simulation automatically')
    parser.add_argument('--sim-speed', type=float, default=1.0,
                        help='Simulation speed multiplier (default: 1.0)')
    parser.add_argument('--cruise-alt', type=float, default=5500.0,
                        help='Cruise altitude in feet (default: 5500)')
    parser.add_argument('--origin', default='SN65',
                        help='Origin airport ICAO (default: SN65)')
    parser.add_argument('--dest', default='KHUT',
                        help='Destination airport ICAO (default: KHUT)')
    parser.add_argument('--headless', action='store_true',
                        help='Run without viewport (batch mode)')
    args = parser.parse_args()

    print("=" * 60)
    print("AIDA Flight Simulation — Omniverse Kit")
    print("=" * 60)
    print(f"  Route:     {args.origin} → {args.dest}")
    print(f"  Cruise:    {args.cruise_alt:.0f} ft")
    print(f"  Sim Speed: {args.sim_speed}x")
    print(f"  Scene:     {SCENE_USD}")
    print(f"  Extension: {EXTENSION_DIR}")
    print("=" * 60)
    print()

    kit_args = build_kit_args(args)
    print(f"Starting Kit with args: {' '.join(kit_args[:6])}...")

    # Create and start Kit application
    kit = KitApp()
    kit.startup(kit_args)

    # If autoplay, start the timeline after Kit finishes loading
    if args.autoplay:
        import omni.timeline
        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        print("[AIDA] Autoplay started — simulation running")

    # Main update loop
    try:
        while kit.is_running():
            kit.update()
    except KeyboardInterrupt:
        print("\n[AIDA] Interrupted — shutting down")

    kit.shutdown()
    print("[AIDA] Kit shut down cleanly")


if __name__ == '__main__':
    main()
