"""Bones and colours of the Kinect v2 skeleton, shared by the 2D and 3D views."""
from __future__ import annotations

# Kinect v2 bone pairs (parent, child) in JointType order
KINECT_BONES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 20), (20, 2), (2, 3),                       # spine, neck, head
    (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (6, 22),      # left arm, hand tip, thumb
    (20, 8), (8, 9), (9, 10), (10, 11), (11, 23), (10, 24),  # right arm, hand tip, thumb
    (0, 12), (12, 13), (13, 14), (14, 15),                  # left leg
    (0, 16), (16, 17), (17, 18), (18, 19),                  # right leg
)

# Kinect Studio look (BGR)
BONE_TRACKED_BGR = (96, 165, 20)     # green: both ends seen
BONE_INFERRED_BGR = (20, 150, 245)   # orange: at least one end guessed
JOINT_TRACKED_BGR = (255, 255, 255)
