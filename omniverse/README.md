# AIDA Omniverse flight viewer

An NVIDIA Omniverse Kit extension, `aida.flight`, that flies a Cessna 172 on the cross-country route from SN65 (Lake Waltanna) to KHUT (Hutchinson Regional). The extension runs its own 6-DOF flight dynamics and cross-country controller inside Kit, moves the aircraft and chase camera, spins the propeller, and draws a flight HUD. Supporting scripts build the USD scene, bake the flight into USD time samples, and export that flight for a browser viewer.

This folder comes from a February 2026 working copy. It is newer than the local `omniverse-integration` branch of the AIDA repository and adds the HUD, the Cesium terrain proxy, terrain texture generation, and the Windows launcher.

## Contents

| Path | What it is |
|------|------------|
| `extensions/aida.flight/` | Kit extension: `extension.py`, `dynamics.py`, `controller.py`, `hud.py`, `config/extension.toml`, and `test_headless.py` (runs the dynamics and controller without Kit) |
| `assets/environments/create_flight_scene.py` | Builds `flight_scene.usd`: runways at SN65 and KHUT, ground, lighting, optional HDRI sky, and Cesium World Terrain prims |
| `assets/environments/generate_terrain_texture.py` | Procedurally generates the Kansas farmland ground texture |
| `assets/aircraft/convert_gltf_to_usd.py` | Converts a Cessna 172 glTF into `Cessna172.usd` |
| `bake_flight_usd.py` | Simulates the flight and bakes aircraft, propeller, and camera animation into `flight_animated.usd` |
| `export_flight_json.py` | Exports the baked animation to `assets/environments/flight_data.json` for the web viewer |
| `viewer/flight_viewer.html` | Browser playback of the exported flight (three.js from a CDN) |
| `cesium_proxy.py` | Local HTTPS CONNECT proxy on `127.0.0.1:8899` that works around a libcurl DNS failure in Cesium for Omniverse |
| `run.bat` | Windows launcher: starts the proxy and opens the scene in Kit with `aida.flight` and `cesium.omniverse` |
| `launch_flight.py` | Launches Kit from Python, with `--autoplay`, `--sim-speed`, and `--headless` |
| `check_orientation.py`, `fix_quaternions.py`, `inspect_gltf.py`, `verify_animation.py` | Small inspection and repair helpers used while building the viewer |
| `assets/environments/flight_data.json` | Exported SN65 to KHUT flight used by the web viewer |
| `omnicessna.png` | Screenshot of the aircraft in the Omniverse viewport |

## Aircraft model

The Cessna 172 model (`Cessna172.gltf` + `Cessna172.bin`, and the `Cessna172.usd` converted from it) is **not included**. It is a CAD export (glTF generator: Open CASCADE Technology) and its license is not recorded, so it is left out rather than redistributed.

To use your own model, place a Cessna 172 glTF at:

```
omniverse/assets/aircraft/Cessna172.gltf
omniverse/assets/aircraft/Cessna172.bin    (if the glTF references an external buffer)
```

Then convert it, from a Python environment that has `usd-core` (`pxr`):

```
python assets/aircraft/convert_gltf_to_usd.py
```

The extension looks for the propeller at `ModelOffset/Center/Propeller` under the aircraft prim, so a model with that node path animates the propeller. The web viewer loads `assets/aircraft/Cessna172.gltf` directly.

The HDRI sky (`partly_cloudy.hdr`) is also not included because its source is unknown. The scene builder skips the HDRI texture when the file is absent. The ground texture is not included either; regenerate it with `python assets/environments/generate_terrain_texture.py`.

## Prerequisites

- NVIDIA Omniverse Kit. `run.bat` expects Kit 107.3 when using Cesium for Omniverse v0.27.0. Set the `KIT_DIR` environment variable to your Kit folder.
- Python with `usd-core` for the scene, conversion, and bake scripts (Kit's own Python also provides `pxr`). `generate_terrain_texture.py` also needs `numpy` and `Pillow`.
- Optional: Cesium for Omniverse, installed separately from the CesiumGS releases, plus a Cesium ion access token in the `CESIUM_ION_TOKEN` environment variable. Without a token the scene still builds, and the token can be entered in the Cesium UI.
- A local web server for the browser viewer, because it fetches JSON and glTF files.

## Run

Build the scene and launch Kit on Windows:

```
set KIT_DIR=C:\path\to\kit-kernel\107.3...
set CESIUM_ION_TOKEN=your-token
python assets\environments\generate_terrain_texture.py
python assets\aircraft\convert_gltf_to_usd.py
python assets\environments\create_flight_scene.py
run.bat
```

Press Play in the viewport to start the flight.

Headless dynamics check, no Kit required:

```
python extensions/aida.flight/test_headless.py
```

Bake and view in the browser:

```
python bake_flight_usd.py
python export_flight_json.py
python -m http.server 8000
```

Then open `http://localhost:8000/viewer/flight_viewer.html`. The included `flight_data.json` lets the viewer play the recorded flight without rebaking.

All paths in the scripts are relative to this folder.

