"""Export baked USD flight animation to JSON for web viewer."""
import json
from pathlib import Path
from pxr import Usd, UsdGeom, Gf

stage = Usd.Stage.Open(str(Path(__file__).resolve().parent / 'assets' / 'environments' / 'flight_animated.usd'))
start = int(stage.GetStartTimeCode())
end = int(stage.GetEndTimeCode())
fps = stage.GetTimeCodesPerSecond()

ac = UsdGeom.Xformable(stage.GetPrimAtPath('/World/Cessna172'))
ops = ac.GetOrderedXformOps()
translate_op = ops[0]
orient_op = ops[1]

cam = UsdGeom.Xformable(stage.GetPrimAtPath('/World/Camera/FlightCam'))
cops = cam.GetOrderedXformOps()
cam_translate_op = cops[0]
cam_rotate_op = cops[1]

# Sample every N frames to keep JSON size manageable
# At 10fps over 17952 frames, sample every 5 frames = ~3590 keyframes
step = 5
frames = []

for f in range(start, end + 1, step):
    pos = translate_op.Get(f)
    orient = orient_op.Get(f)
    cpos = cam_translate_op.Get(f)
    crot = cam_rotate_op.Get(f)

    if pos is None:
        continue

    imag = orient.GetImaginary()
    entry = {
        "t": f / fps,
        "px": round(pos[0] * 0.3048, 1),  # ft to meters
        "py": round(pos[1] * 0.3048, 1),
        "pz": round(pos[2] * 0.3048, 1),
        "qw": round(orient.GetReal(), 5),
        "qx": round(imag[0], 5),
        "qy": round(imag[1], 5),
        "qz": round(imag[2], 5),
    }
    if cpos:
        entry["cx"] = round(cpos[0] * 0.3048, 1)
        entry["cy"] = round(cpos[1] * 0.3048, 1)
        entry["cz"] = round(cpos[2] * 0.3048, 1)
    if crot:
        entry["crx"] = round(crot[0], 2)
        entry["cry"] = round(crot[1], 2)
        entry["crz"] = round(crot[2], 2)

    frames.append(entry)

data = {
    "fps": fps / step,
    "duration": (end - start) / fps,
    "frame_count": len(frames),
    "units": "meters",
    "coordinate_system": "Y-up (USD)",
    "route": "SN65 -> KHUT",
    "frames": frames,
}

out = Path(__file__).resolve().parent / 'assets' / 'environments' / 'flight_data.json'
with open(out, 'w') as f:
    json.dump(data, f)

print(f"Exported {len(frames)} keyframes to {out}")
print(f"File size: {len(json.dumps(data)) / 1024:.0f} KB")
