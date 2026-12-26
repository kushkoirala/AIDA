"""
Fix the heading bug in baked flight_data.json quaternions.

The bake script used psi (heading from North, CW) directly in a ZYX Euler
formula that expects a math angle (from East, CCW).  After the Y-up remap
the quaternion has YZX Euler structure:

    R_yup = Ry(psi) * Rz(-theta) * Rx(phi)

The fix: decompose each quaternion with YZX order, replace the Y component
with pi/2 - y, and recompose.  This corrects heading while preserving
pitch and roll exactly.
"""
import json
import math
from pathlib import Path


def quat_to_euler_yzx(qw, qx, qy, qz):
    """Decompose quaternion into YZX intrinsic Euler angles.

    Returns (y, z, x) where the rotation is Ry(y) * Rz(z) * Rx(x).
    Uses the standard extraction formulas.
    """
    # YZX intrinsic = XZY extrinsic
    # The "middle" axis test for YZX: sin(z) = 2(qw*qz + qx*qy)...
    # Actually let me use the rotation matrix approach.

    # Rotation matrix from quaternion
    r00 = 1 - 2*(qy*qy + qz*qz)
    r01 = 2*(qx*qy - qw*qz)
    r02 = 2*(qx*qz + qw*qy)
    r10 = 2*(qx*qy + qw*qz)
    r11 = 1 - 2*(qx*qx + qz*qz)
    r12 = 2*(qy*qz - qw*qx)
    r20 = 2*(qx*qz - qw*qy)
    r21 = 2*(qy*qz + qw*qx)
    r22 = 1 - 2*(qx*qx + qy*qy)

    # For YZX intrinsic (Ry * Rz * Rx):
    # R = Ry(y) * Rz(z) * Rx(x)
    #
    # Working out the matrix product:
    # [cy  0  sy] [cz -sz 0] [1   0   0 ]
    # [ 0  1   0] [sz  cz 0] [0  cx -sx ]
    # [-sy 0  cy] [ 0   0 1] [0  sx  cx ]
    #
    # Step 1: Rz * Rx:
    # [cz  -sz*cx  sz*sx]
    # [sz   cz*cx -cz*sx]
    # [ 0    sx     cx  ]
    #
    # Step 2: Ry * (Rz * Rx):
    # [cy*cz   -cy*sz*cx+sy*sx   cy*sz*sx+sy*cx]
    # [  sz          cz*cx            -cz*sx    ]
    # [-sy*cz   sy*sz*cx+cy*sx  -sy*sz*sx+cy*cx]
    #
    # So:
    # r10 = sin(z)
    # r11 = cos(z)*cos(x)
    # r12 = -cos(z)*sin(x)
    # r00 = cos(y)*cos(z)
    # r20 = -sin(y)*cos(z)

    # Extract z (middle angle)
    sz = max(-1.0, min(1.0, r10))
    z = math.asin(sz)

    cz = math.cos(z)
    if abs(cz) > 1e-6:
        # Normal case
        x = math.atan2(-r12, r11)
        y = math.atan2(-r20, r00)
    else:
        # Gimbal lock (z = ±90°)
        x = 0.0
        y = math.atan2(r02, r22)

    return y, z, x


def euler_yzx_to_quat(y, z, x):
    """Compose quaternion from YZX intrinsic Euler angles.

    Rotation = Ry(y) * Rz(z) * Rx(x).
    """
    cy, sy = math.cos(y/2), math.sin(y/2)
    cz, sz = math.cos(z/2), math.sin(z/2)
    cx, sx = math.cos(x/2), math.sin(x/2)

    # Ry * Rz * Rx quaternion multiplication
    # q_y = (cy, 0, sy, 0)  (w, x, y, z)
    # q_z = (cz, 0, 0, sz)
    # q_x = (cx, sx, 0, 0)
    #
    # q_yz = q_y * q_z:
    # w = cy*cz
    # x = -sy*sz  (from y1*z2 cross term... let me just multiply)
    # Actually let me just do full multiplication

    # q_y * q_z
    yw, yx, yy, yz_comp = cy, 0, sy, 0
    zw, zx, zy, zz = cz, 0, 0, sz

    # Hamilton product (w1,x1,y1,z1)*(w2,x2,y2,z2)
    yzw = yw*zw - yx*zx - yy*zy - yz_comp*zz
    yzx = yw*zx + yx*zw + yy*zz - yz_comp*zy
    yzy = yw*zy - yx*zz + yy*zw + yz_comp*zx
    yzz = yw*zz + yx*zy - yy*zx + yz_comp*zw

    # (q_y * q_z) * q_x
    xw, xx, xy, xz = cx, sx, 0, 0

    qw = yzw*xw - yzx*xx - yzy*xy - yzz*xz
    qx = yzw*xx + yzx*xw + yzy*xz - yzz*xy
    qy = yzw*xy - yzx*xz + yzy*xw + yzz*xx
    qz = yzw*xz + yzx*xy - yzy*xx + yzz*xw

    # Normalize
    n = math.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)
    return qw/n, qx/n, qy/n, qz/n


def fix_quaternion(qw, qx, qy, qz):
    """Fix the heading bug in a single Y-up quaternion."""
    y, z, x = quat_to_euler_yzx(qw, qx, qy, qz)
    y_fixed = math.pi/2 - y  # heading fix
    return euler_yzx_to_quat(y_fixed, z, x)


def main():
    path = Path(__file__).resolve().parent / 'assets' / 'environments' / 'flight_data.json'

    with open(path) as f:
        data = json.load(f)

    frames = data['frames']
    print(f"Fixing {len(frames)} frames...")

    # Show a few examples
    for i in [0, 100, 500, 1000, 2000, 3000]:
        if i >= len(frames):
            break
        fr = frames[i]
        qw, qx, qy, qz = fr['qw'], fr['qx'], fr['qy'], fr['qz']
        y_old, z_old, x_old = quat_to_euler_yzx(qw, qx, qy, qz)

        nw, nx, ny, nz = fix_quaternion(qw, qx, qy, qz)
        y_new, z_new, x_new = quat_to_euler_yzx(nw, nx, ny, nz)

        print(f"  Frame {i:4d} t={fr['t']:.0f}s:")
        print(f"    Old: q=({qw:.4f},{qx:.4f},{qy:.4f},{qz:.4f})  "
              f"euler_yzx=({math.degrees(y_old):.1f}, {math.degrees(z_old):.1f}, {math.degrees(x_old):.1f})")
        print(f"    New: q=({nw:.4f},{nx:.4f},{ny:.4f},{nz:.4f})  "
              f"euler_yzx=({math.degrees(y_new):.1f}, {math.degrees(z_new):.1f}, {math.degrees(x_new):.1f})")

    # Fix all frames
    for fr in frames:
        nw, nx, ny, nz = fix_quaternion(fr['qw'], fr['qx'], fr['qy'], fr['qz'])
        fr['qw'] = round(nw, 5)
        fr['qx'] = round(nx, 5)
        fr['qy'] = round(ny, 5)
        fr['qz'] = round(nz, 5)

    with open(path, 'w') as f:
        json.dump(data, f)

    print(f"\nFixed quaternions written to {path}")
    print(f"File size: {len(json.dumps(data)) / 1024:.0f} KB")


if __name__ == '__main__':
    main()
