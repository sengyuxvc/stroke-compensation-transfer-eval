"""Unified 3D skeletal topology and clinical rehabilitation joint groupings.

Both KIMORE and IntelliRehabDS (IRDS) record 25-joint Kinect v2 3D skeletons.
UI-PRMD Kinect recordings provide 22 joints (omitting HandTip/Thumb joints) which
map cleanly onto the first 22 canonical indices of the Kinect v2 skeleton.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

# Canonical Kinect v2 25-joint ordering
KINECT_V2_JOINTS: List[str] = [
    "SpineBase",      # 0  (Pelvis root)
    "SpineMid",       # 1
    "Neck",           # 2
    "Head",           # 3
    "ShoulderLeft",   # 4
    "ElbowLeft",      # 5
    "WristLeft",      # 6
    "HandLeft",       # 7
    "ShoulderRight",  # 8
    "ElbowRight",     # 9
    "WristRight",     # 10
    "HandRight",      # 11
    "HipLeft",        # 12
    "KneeLeft",       # 13
    "AnkleLeft",      # 14
    "FootLeft",       # 15
    "HipRight",       # 16
    "KneeRight",      # 17
    "AnkleRight",     # 18
    "FootRight",      # 19
    "SpineShoulder",  # 20
    "HandTipLeft",    # 21
    "ThumbLeft",      # 22
    "HandTipRight",   # 23
    "ThumbRight",     # 24
]

JOINT_INDEX: Dict[str, int] = {name: i for i, name in enumerate(KINECT_V2_JOINTS)}

# Core 21 joints shared reliably across KIMORE, IRDS, and UI-PRMD Kinect data
CORE_JOINT_INDICES: List[int] = list(range(21))

# Anatomical bone edges on the 21 core joints (for ST-GCN adjacency construction)
CORE_SKELETON_EDGES: List[Tuple[int, int]] = [
    (0, 1), (1, 20), (20, 2), (2, 3),            # Trunk & head
    (20, 4), (4, 5), (5, 6), (6, 7),             # Left upper limb
    (20, 8), (8, 9), (9, 10), (10, 11),          # Right upper limb
    (0, 12), (12, 13), (13, 14), (14, 15),       # Left lower limb
    (0, 16), (16, 17), (17, 18), (18, 19),       # Right lower limb
]

# Bilateral symmetric joint pairs (Left, Right) for asymmetry / compensation metrics
BILATERAL_PAIRS: List[Tuple[str, str]] = [
    ("ShoulderLeft", "ShoulderRight"),
    ("ElbowLeft", "ElbowRight"),
    ("WristLeft", "WristRight"),
    ("HipLeft", "HipRight"),
    ("KneeLeft", "KneeRight"),
    ("AnkleLeft", "AnkleRight"),
]

# Clinical joint triplets (proximal, vertex, distal) for anatomical angle computation
CLINICAL_ANGLE_TRIPLETS: Dict[str, Tuple[int, int, int]] = {
    "shoulder_left_elev": (JOINT_INDEX["SpineMid"], JOINT_INDEX["ShoulderLeft"], JOINT_INDEX["ElbowLeft"]),
    "shoulder_right_elev": (JOINT_INDEX["SpineMid"], JOINT_INDEX["ShoulderRight"], JOINT_INDEX["ElbowRight"]),
    "elbow_left_flex": (JOINT_INDEX["ShoulderLeft"], JOINT_INDEX["ElbowLeft"], JOINT_INDEX["WristLeft"]),
    "elbow_right_flex": (JOINT_INDEX["ShoulderRight"], JOINT_INDEX["ElbowRight"], JOINT_INDEX["WristRight"]),
    "hip_left_flex": (JOINT_INDEX["SpineMid"], JOINT_INDEX["HipLeft"], JOINT_INDEX["KneeLeft"]),
    "hip_right_flex": (JOINT_INDEX["SpineMid"], JOINT_INDEX["HipRight"], JOINT_INDEX["KneeRight"]),
    "knee_left_flex": (JOINT_INDEX["HipLeft"], JOINT_INDEX["KneeLeft"], JOINT_INDEX["AnkleLeft"]),
    "knee_right_flex": (JOINT_INDEX["HipRight"], JOINT_INDEX["KneeRight"], JOINT_INDEX["AnkleRight"]),
}

# Anatomical functional zones for disentangling Primary Movement vs Proximal Compensation
ANATOMICAL_ZONES: Dict[str, List[int]] = {
    "trunk_pelvis": [0, 1, 20, 2, 3],
    "upper_left": [4, 5, 6, 7],
    "upper_right": [8, 9, 10, 11],
    "lower_left": [12, 13, 14, 15],
    "lower_right": [16, 17, 18, 19],
}


def build_normalized_adjacency(num_joints: int = 21) -> np.ndarray:
    """Build symmetric normalized graph adjacency matrix D^(-1/2) (A + I) D^(-1/2)."""
    adj = np.eye(num_joints, dtype=np.float32)
    for i, j in CORE_SKELETON_EDGES:
        if i < num_joints and j < num_joints:
            adj[i, j] = 1.0
            adj[j, i] = 1.0
    deg = adj.sum(axis=1)
    deg_inv_sqrt = np.power(np.maximum(deg, 1e-8), -0.5)
    return (deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]).astype(np.float32)
