"""Check what direction the baked quaternion points the aircraft."""
import json, math
from pathlib import Path

with open(Path(__file__).resolve().parent / 'assets' / 'environments' / 'flight_data.json') as f:
    data = json.load(f)

# Check a few frames
for i in [0, 100, 500, 1000, 2000]:
    f = data['frames'][i]
    qw, qx, qy, qz = f['qw'], f['qx'], f['qy'], f['qz']

    # Apply quaternion to +X unit vector (what three.js would treat as "right" for the model)
    # q * v * q^-1 where v = (1,0,0)
    # Also try +Y (model's nose in GLTF) and +Z

    def rotate_vec(qw, qx, qy, qz, vx, vy, vz):
        """Rotate vector by quaternion."""
        # q * v * q^-1
        t0 = -qx*vx - qy*vy - qz*vz
        t1 =  qw*vx + qy*vz - qz*vy
        t2 =  qw*vy + qz*vx - qx*vz
        t3 =  qw*vz + qx*vy - qy*vx
        rx = -t0*qx + t1*qw - t2*qz + t3*qy
        ry = -t0*qy + t2*qw - t3*qx + t1*qz
        rz = -t0*qz + t3*qw - t1*qy + t2*qx
        return rx, ry, rz

    # Where does +X go? (three.js default "forward" for some conventions)
    fx, fy, fz = rotate_vec(qw, qx, qy, qz, 1, 0, 0)
    # Where does +Y go? (GLTF model nose direction)
    nx, ny, nz = rotate_vec(qw, qx, qy, qz, 0, 1, 0)
    # Where does -Z go? (USD "north" / three.js "forward" convention)
    zx, zy, zz = rotate_vec(qw, qx, qy, qz, 0, 0, -1)

    print(f"Frame {i:4d} t={f['t']:.0f}s  pos=({f['px']:.0f}, {f['py']:.0f}, {f['pz']:.0f})")
    print(f"  q=({qw:.4f}, {qx:.4f}, {qy:.4f}, {qz:.4f})")
    print(f"  +X -> ({fx:.3f}, {fy:.3f}, {fz:.3f})  hdg_from_X = {math.degrees(math.atan2(fx, -fz)):.1f}")
    print(f"  +Y -> ({nx:.3f}, {ny:.3f}, {nz:.3f})")
    print(f"  -Z -> ({zx:.3f}, {zy:.3f}, {zz:.3f})  hdg_from_-Z = {math.degrees(math.atan2(zx, -zz)):.1f}")
    print()
