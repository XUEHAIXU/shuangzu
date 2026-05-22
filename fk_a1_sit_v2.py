"""Test user's proposal: knee=-1.70, ankle=1.00."""
import numpy as np

def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])

def fk_right(hip, knee, ankle):
    p = np.array([0., -0.021, -0.055])
    p = p + np.array([0., -0.04125, 0.])
    R = np.eye(3)
    R = R @ Ry(hip)
    p = p + R @ np.array([0., -0.0987, 0.])
    p = p + R @ np.array([0., 0., -0.1215])
    p = p + R @ np.array([0., 0., -0.112])
    R = R @ Ry(knee)
    p = p + R @ np.array([0., 0., -0.221])
    R = R @ Ry(ankle)
    p = p + R @ np.array([0., 0., -0.05])
    foot = p + R @ np.array([0.05, 0., -0.0135])
    return foot, R

def show(label, hp, kn, an):
    f, R = fk_right(hp, kn, an)
    sit_h = -(f[2] - 0.01)
    foot_z_world = R @ np.array([0., 0., -1.])
    pitch_misalign = np.degrees(np.arctan2(foot_z_world[0], -foot_z_world[2]))
    print(f"{label:30s} hip={hp:5.2f} knee={kn:5.2f} ankle={an:5.2f}")
    print(f"   sum (= foot pitch in base frame) = {hp+kn+an:+.3f} rad ({np.degrees(hp+kn+an):+.1f}°)")
    print(f"   foot center: ({f[0]:+.3f}, {f[1]:+.3f}, {f[2]:+.3f}) [base frame]")
    print(f"   foot_x relative to base: {f[0]*100:+5.1f} cm  ({'foot in FRONT of base' if f[0]>0 else 'foot BEHIND base'})")
    print(f"   sit_height (base above ground if foot bottom @ z=ground): {sit_h:.3f} m")
    if abs(hp+kn+an) > 0.01:
        print(f"   ! foot is NOT flat: pitched {np.degrees(hp+kn+an):+.1f}° "
              f"({'toes up' if hp+kn+an > 0 else 'toes down'})")
    print()

print("Goal: more 'foot in front of base' (= base more behind foot, good for backflip)\n")
show("ORIGINAL                   ", 0.70, -1.40, 0.70)
show("USER'S PROPOSAL            ", 0.70, -1.70, 1.00)
print("---  Variants ---\n")
show("hip=0.70, ankle=1.00 (max)  ", 0.70, -1.70, 1.00)
show("Same but no flat-foot constr", 0.70, -1.70, 1.00)
print("Joint limits: hip [-1.04, 1.04], knee [-1.92, 0], ankle [-0.52, 1.00]\n")
