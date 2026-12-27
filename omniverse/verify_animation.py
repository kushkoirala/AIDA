"""Verify the baked flight animation USD."""
from pathlib import Path
from pxr import Usd, UsdGeom, Gf

stage = Usd.Stage.Open(str(Path(__file__).resolve().parent / 'assets' / 'environments' / 'flight_animated.usd'))
print(f"Time range: {stage.GetStartTimeCode()} - {stage.GetEndTimeCode()}")
print(f"FPS: {stage.GetTimeCodesPerSecond()}")
dur = (stage.GetEndTimeCode() - stage.GetStartTimeCode()) / stage.GetTimeCodesPerSecond()
print(f"Duration: {dur:.1f}s")

ac = stage.GetPrimAtPath('/World/Cessna172')
print(f"\nAircraft prim valid: {ac.IsValid()}")
xf = UsdGeom.Xformable(ac)
ops = xf.GetOrderedXformOps()
print(f"Xform ops: {[str(op.GetOpName()) for op in ops]}")

for f in [0, 1000, 5000, 10000, 15000, 17951]:
    pos = ops[0].Get(f)
    orient = ops[1].Get(f)
    if pos and orient:
        print(f"  Frame {f:6d}: pos=({pos[0]:10.1f}, {pos[1]:10.1f}, {pos[2]:10.1f})")

cam = stage.GetPrimAtPath('/World/Camera/FlightCam')
print(f"\nCamera prim valid: {cam.IsValid()}")
if cam.IsValid():
    cxf = UsdGeom.Xformable(cam)
    cops = cxf.GetOrderedXformOps()
    print(f"Camera xform ops: {[str(op.GetOpName()) for op in cops]}")

# Check other prims
for path in ['/World', '/World/Ground', '/World/Lights/Sun', '/World/Lights/Sky']:
    p = stage.GetPrimAtPath(path)
    print(f"  {path}: valid={p.IsValid()}")

print("\nAnimation verification complete.")
