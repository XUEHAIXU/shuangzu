"""
Forward kinematics for A1-legs sit pose: compute base-to-foot horizontal offset.
Pure Python, no isaacgym dependency.
"""
import numpy as np

def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])

def fk_right(hip_pitch, knee, ankle_pitch):
    """Return foot center position in base frame, assuming roll/yaw = 0.

    Joint chain (from URDF):
    - base -> link_R0 via joint_R0 (fixed): translation (0, -0.021, -0.055)
    - link_R0 -> Link_R1 via joint_R1 (rev y, hip pitch): translation (0, -0.04125, 0)
    - Link_R1 -> Link_R2 via joint_R2 (rev x, hip roll = 0): translation (0, -0.0987, 0)
    - Link_R2 -> Link_R3 via joint_R3 (rev z, hip yaw = 0): translation (0, 0, -0.1215)
    - Link_R3 -> Link_R4 via joint_R4 (rev y, knee): translation (0, 0, -0.112)
    - Link_R4 -> Link_R5 via joint_R5 (rev y, ankle pitch): translation (0, 0, -0.221)
    - Link_R5 -> Link_R6 via joint_R6 (rev x, ankle roll = 0): translation (0, 0, -0.05)
    - Foot collision center (in Link_R6): (0.05, 0, -0.0035 - 0.01)  # box half-height = 0.01
    """
    p = np.array([0., -0.021, -0.055])              # base -> link_R0
    p = p + np.array([0., -0.04125, 0.])            # to joint_R1 origin
    R = np.eye(3)

    # joint_R1 (hip pitch)
    R = R @ Ry(hip_pitch)
    p = p + R @ np.array([0., -0.0987, 0.])         # joint_R2 origin in Link_R1

    # joint_R2 (roll = 0), R unchanged
    p = p + R @ np.array([0., 0., -0.1215])         # joint_R3 origin in Link_R2

    # joint_R3 (yaw = 0)
    p = p + R @ np.array([0., 0., -0.112])          # joint_R4 origin in Link_R3

    # joint_R4 (knee)
    R = R @ Ry(knee)
    p = p + R @ np.array([0., 0., -0.221])          # joint_R5 origin in Link_R4

    # joint_R5 (ankle pitch)
    R = R @ Ry(ankle_pitch)
    p = p + R @ np.array([0., 0., -0.05])           # joint_R6 origin in Link_R5

    # joint_R6 (ankle roll = 0)
    foot_center = p + R @ np.array([0.05, 0., -0.0135])
    foot_bottom_z = foot_center[2] - 0.01           # box bottom

    return foot_center, foot_bottom_z, R

def show(label, hp, kn, an):
    fc, bz, R = fk_right(hp, kn, an)
    sit_h = -bz   # base z = 0, ground at foot_bottom_z (which is negative)
    foot_x = fc[0]
    base_x = 0.0
    base_rel_foot_x = base_x - foot_x   # negative = base behind foot
    foot_planar_check = R @ np.array([0,0,-1])  # foot z direction in world
    print(f"{label}")
    print(f"  hip_pitch={hp:5.2f}, knee={kn:5.2f}, ankle_pitch={an:5.2f}, sum={hp+kn+an:+.3f}")
    print(f"  foot_center (base frame): ({fc[0]:+.3f}, {fc[1]:+.3f}, {fc[2]:+.3f})")
    print(f"  sit_height (base above ground): {sit_h:.3f} m")
    print(f"  foot_x relative to base:        {foot_x*100:+.1f} cm  (positive = foot in front of base)")
    print(f"  base_x relative to foot:        {base_rel_foot_x*100:+.1f} cm  (negative = base behind foot)")
    print(f"  foot z-axis in world: ({foot_planar_check[0]:+.3f}, {foot_planar_check[1]:+.3f}, {foot_planar_check[2]:+.3f})")
    print()

print("=" * 70)
show("CURRENT (yaml)        ", 0.70, -1.40, 0.70)
show("PROPOSAL A (mild)     ", 0.85, -1.40, 0.55)
show("PROPOSAL B (moderate) ", 1.00, -1.40, 0.40)
show("PROPOSAL C (deep+back)", 1.00, -1.55, 0.55)
