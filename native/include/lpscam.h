/*
 * LPSCam SDK — Public Native C API (PSCamera10.dll / PSCamera10.lib)
 *
 * Official native runtime interface for the PlayStation 4 Camera on Windows
 * (CUH-ZEY1 / CUH-ZEY2 — OV580 + Dual OV9713).
 *
 * PSCamera10.dll is a sensor DLL of its own that sits ALONGSIDE Kinect10.dll / Kinect20.dll in a game:
 * a third sensor option. It does not replace, wrap or emulate the Kinect DLLs or their COM interfaces
 * (the name only follows their style). LPSCam is the SDK name: functions keep the LPSCam_ prefix and
 * this header stays lpscam.h.
 *
 * API v1: Stereo YUY2 / BGR24 video capture, LED & mode control
 * API v2: On-demand ONNX Runtime Body Tracking (33 landmarks + 320x240 silhouette)
 * API v3: LPSCam_ReadKinectBodies (bodies already in Kinect v2 format: 25 JointType joints in camera
 *         space metres + per-joint TrackingState). Additive: every v1/v2 function, struct and layout is
 *         unchanged, so a caller written for v2 works unmodified (check LPSCam_GetApiVersion() >= 2 for
 *         body tracking, >= 3 or GetProcAddress for the Kinect export).
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef LPSCAM_H
#define LPSCAM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #if defined(LPSCAM_BUILDING_DLL)
    #define LPSCAM_API __declspec(dllexport)
  #else
    #define LPSCAM_API __declspec(dllimport)
  #endif
  #define LPSCAM_CALL __cdecl
#else
  #define LPSCAM_API
  #define LPSCAM_CALL
#endif

#define LPSCAM_API_VERSION 3u

#define LPSCAM_MAX_WIDTH          1280u
#define LPSCAM_MAX_HEIGHT         800u
#define LPSCAM_MAX_EYE_YUY2_BYTES (LPSCAM_MAX_WIDTH * LPSCAM_MAX_HEIGHT * 2u)

#define LPSCAM_MAX_BODIES         4u
#define LPSCAM_LANDMARK_COUNT     33u
#define LPSCAM_MASK_WIDTH         320u
#define LPSCAM_MASK_HEIGHT        240u
#define LPSCAM_MASK_BYTES         (LPSCAM_MASK_WIDTH * LPSCAM_MASK_HEIGHT)

typedef struct LPSCamClientOpaque* LPSCamHandle;

typedef enum LPSCamStatus {
    LPSCAM_OK              =  0,
    LPSCAM_ERR_INVALID_ARG = -1,
    LPSCAM_ERR_NO_SERVICE  = -2,
    LPSCAM_ERR_NO_DEVICE   = -3,
    LPSCAM_ERR_NO_FRAME    = -4,
    LPSCAM_ERR_BUSY        = -5,
    LPSCAM_ERR_UNSUPPORTED = -6,
    LPSCAM_ERR_INTERNAL    = -7
} LPSCamStatus;

typedef enum LPSCamDeviceState {
    LPSCAM_STATE_DISCONNECTED   = 0,
    LPSCAM_STATE_DRIVER_MISSING = 1,
    LPSCAM_STATE_BOOTLOADER     = 2,
    LPSCAM_STATE_READY          = 3,
    LPSCAM_STATE_STREAMING      = 4
} LPSCamDeviceState;

/*
 * Eye names follow the PS4 Camera labels, not stereo-geometry convention. For stereo the
 * RIGHT plane is the geometric LEFT camera of the pair (the scene appears ~d px further right
 * in it). Disparity d = u_right - u_left >= 0; depth Z = f * B / d.
 */
typedef enum LPSCamEye {
    LPSCAM_EYE_RIGHT    = 0,
    LPSCAM_EYE_LEFT     = 1,
    LPSCAM_EYE_BOTH_SBS = 2
} LPSCamEye;

typedef enum LPSCamBodyProvider {
    LPSCAM_PROVIDER_NONE      = 0,
    LPSCAM_PROVIDER_CPU       = 1,
    LPSCAM_PROVIDER_DIRECTML  = 2,
    LPSCAM_PROVIDER_SYNTHETIC = 3
} LPSCamBodyProvider;

typedef enum LPSCamDepthSource {
    LPSCAM_DEPTH_NONE      = 0,
    LPSCAM_DEPTH_MONOCULAR = 1,
    LPSCAM_DEPTH_STEREO    = 2
} LPSCamDepthSource;

typedef struct LPSCamOpenConfig {
    uint32_t struct_size; /* Must be sizeof(LPSCamOpenConfig) */
    uint32_t width;       /* 1280, 640, or 320 (0 = default 1280) */
    uint32_t height;      /* 800, 400, or 192  (0 = default 800)  */
    uint32_t fps;         /* 60, 30, 120, etc. (0 = default 60)   */
    uint32_t flags;       /* Reserved (must be 0)                 */
} LPSCamOpenConfig;

typedef struct LPSCamDeviceStatus {
    uint32_t struct_size;      /* Must be sizeof(LPSCamDeviceStatus) */
    uint32_t service_running;  /* 1 if LPSCamService is reachable    */
    uint32_t device_connected; /* 1 if PS4 Camera hardware present   */
    uint32_t device_state;     /* LPSCamDeviceState                  */
    uint32_t active_clients;   /* Connected streaming clients        */
    uint32_t width;            /* Active eye width                   */
    uint32_t height;           /* Active eye height                  */
    uint32_t fps;              /* Active target FPS                  */
    uint32_t led_on;           /* 1 if front camera LED is lit       */
    uint64_t frame_seq;        /* Latest published video sequence    */
} LPSCamDeviceStatus;

typedef struct LPSCamFrameMeta {
    uint32_t struct_size;  /* Must be sizeof(LPSCamFrameMeta) */
    uint32_t width;        /* Width of the returned image     */
    uint32_t height;       /* Height of the returned image    */
    uint32_t stride_bytes; /* Row stride in bytes             */
    uint32_t fps;          /* Stream FPS                      */
    uint32_t uvc_pts;      /* OV580 hardware UVC PTS          */
    uint32_t flags;        /* Frame flags                     */
    uint64_t seq;          /* Monotonic frame sequence number */
    uint64_t timestamp_us; /* Frame time, camera-paced (QPC us) */
} LPSCamFrameMeta;

#pragma pack(push, 1)

typedef struct LPSCamLandmark {
    float x;          /* Normalized image X [0.0..1.0] in source camera eye */
    float y;          /* Normalized image Y [0.0..1.0] in source camera eye */
    float z;          /* Relative depth (negative = closer to camera)       */
    float visibility; /* [0.0..1.0]                                         */
    float presence;   /* [0.0..1.0]                                         */
} LPSCamLandmark;     /* 20 bytes */

typedef struct LPSCamWorldPoint {
    float x; /* World X (meters, hip-centered, size normalized to a 1.75 m dancer) */
    float y; /* Metric world Y (meters, +Y up)        */
    float z; /* Metric world Z (meters, +Z away)      */
} LPSCamWorldPoint; /* 12 bytes */

typedef struct LPSCamBodySlot {
    uint32_t         tracked;         /* 1 if slot holds a tracked body   */
    uint32_t         body_id;         /* Tracking ID, +1 per acquisition  */
    uint32_t         depth_source;    /* LPSCamDepthSource                */
    uint32_t         reserved0;
    float            presence_score;  /* Overall pose confidence [0..1]   */
    float            center_x_m;      /* Estimated horizontal pos (m)     */
    float            center_y_m;      /* Estimated vertical pos (m)       */
    float            depth_m;         /* Estimated distance to camera (m) */
    float            bbox[4];         /* [x_min, y_min, x_max, y_max]     */
    float            energy_raw;      /* Raw per-frame body motion energy */
    float            energy_norm;     /* Normalized motion energy [0..1]  */
    LPSCamLandmark   landmarks[LPSCAM_LANDMARK_COUNT];
    LPSCamWorldPoint world_landmarks[LPSCAM_LANDMARK_COUNT];
} LPSCamBodySlot; /* 1112 bytes */

#pragma pack(pop)

/*
 * Multi-body semantics (LPSCamService, no layout change, API v2):
 *   - bodies[i] is slot i, player i + 1. LPSCamService tracks up to LPSCAM_MAX_BODIES bodies at once (without
 *     the person detector model one, in slot 0).
 *   - bodies[] holds who plays: the first person in view at once, everybody else once they have danced for
 *     about 2 s. Who only watches is left out, also of the mask; bits 8-10 of `flags` say how many they are.
 *     LPSCAM_PLAYER_GATE=0 in the service's environment publishes everybody in view.
 *   - Slots are stable: a body keeps its slot until it is lost (coasting expired), released as a duplicate or
 *     stands still for 15 s while somebody else dances (only the time in which somebody dances counts). Whoever
 *     has not moved since they were first seen, 3 s ago or more, gives the slot up as soon as somebody else has
 *     danced enough to join, or the player whose slot it was is back. A body that returns within 3 s near where
 *     it was lost, or within 15 s and matches its torso signature, gets its old slot back if it is free,
 *     otherwise it takes the lowest free slot. Untracked slots are all zeroes.
 *   - body_id is a tracking id, not a slot index: it increases by 1 on every acquisition (also when one
 *     body is lost and re-acquired), so it can exceed 4.
 *   - tracked_mask bit i == bodies[i].tracked.
 *   - Bodies are published at 30 Hz like a Kinect v2 (timestamp_us at least 29 ms apart), whatever the video
 *     rate. A body blended to that rate carries the time of its 1/30 s step, not of source_video_seq.
 *   - inference_ms is the sum of the landmark runs of that frame: one per body with one or two bodies, as many as
 *     fit into a frame with three or four, one on every 4th frame for who only watches, plus the runs that check
 *     new candidates. The person detector runs in the background and is not in it. It is not a per-body time.
 *   - The silhouette mask uses value i + 1 for slot i (0 = background); where bodies overlap the nearer one
 *     (smaller depth_m) wins.
 *   - LPSCam_ReadBodyFrame and LPSCam_ReadSilhouetteMask keep separate "already read" cursors per handle,
 *     so reading one does not consume the other. Both carry the same seq for the same published frame.
 *
 * Read semantics of every LPSCam_Read* function (PSCamera10.dll):
 *   - timeout_ms = 0 checks once and returns LPSCAM_ERR_NO_FRAME when no new frame is published.
 *     timeout_ms > 0 blocks on the service's frame tick event (no sleep polling) and returns as soon as a
 *     new frame is published, or LPSCAM_ERR_NO_FRAME at the timeout. LPSCam_Close wakes a blocked read.
 *   - All-or-nothing: a frame is copied into an internal staging buffer, checked against the seqlock and
 *     only then copied to the caller. On any status other than LPSCAM_OK the caller's buffers and structs
 *     are left exactly as they were.
 *   - Reads on the same handle from several threads are serialized per channel (video / body); a blocked
 *     read does not hold the lock while it waits.
 */
typedef struct LPSCamBodyFrame {
    uint32_t       struct_size;         /* Must be sizeof(LPSCamBodyFrame)  */
    uint32_t       flags;               /* Body frame flags                 */
    uint64_t       seq;                 /* Monotonic body sequence number   */
    uint64_t       timestamp_us;        /* Time of the video frame (QPC us) */
    uint64_t       source_video_seq;    /* Source video frame seq           */
    uint32_t       tracked_mask;        /* Bitmask (bits 0..3 for slots)    */
    uint32_t       active_body_clients; /* Active body tracking clients     */
    uint32_t       provider_id;         /* LPSCamBodyProvider               */
    float          inference_ms;        /* Sum of this frame's ONNX runs    */
    LPSCamBodySlot bodies[LPSCAM_MAX_BODIES];
} LPSCamBodyFrame;

typedef struct LPSCamMaskMeta {
    uint32_t struct_size;      /* Must be sizeof(LPSCamMaskMeta)     */
    uint32_t width;            /* 320                                */
    uint32_t height;           /* 240                                */
    uint32_t tracked_mask;     /* Bitmask of players in mask         */
    uint32_t provider_id;      /* LPSCamBodyProvider                 */
    uint32_t flags;            /* Body frame flags                   */
    uint64_t seq;              /* Monotonic body sequence number     */
    uint64_t timestamp_us;     /* Time of the video frame (QPC us)   */
    uint64_t source_video_seq; /* Source video frame seq             */
} LPSCamMaskMeta;

/*
 * ============================================================================
 * API v3: bodies in Kinect v2 format (LPSCam_ReadKinectBodies)
 * ============================================================================
 * The DLL converts the 33 BlazePose landmarks of every tracked slot into the 25 Kinect v2 joints, so the
 * game does not implement the mapping or pick TrackingState thresholds itself.
 *
 * Coordinates: Kinect camera space in metres: +X towards the sensor's left (= the left of the unmirrored
 * image), +Y up, +Z away from the camera. "Left" joints are the player's anatomical left (BlazePose LEFT_*).
 * The skeleton is anchored at the slot's torso centre (center_x_m / center_y_m / depth_m).
 *
 * TrackingState per joint, from the published confidence (the service's held BlazePose visibility, which
 * rises at once and holds 0.25 s through short dips, so a fast swing does not drop a joint to Inferred;
 * the game zeroes a joint's energy while it is Inferred):
 *     confidence >= LPSCAM_KINECT_TRACKED_MIN_CONF  (0.30) -> LPSCAM_TRACKING_STATE_TRACKED
 *     confidence >= LPSCAM_KINECT_INFERRED_MIN_CONF (0.10) -> LPSCAM_TRACKING_STATE_INFERRED
 *     otherwise (or non-finite position)                    -> LPSCAM_TRACKING_STATE_NOT_TRACKED
 * The thresholds are tunable in the SDK (this header is the one place they are defined; a new DLL may
 * retune them). Read tracking_state instead of re-thresholding confidence in the game.
 *
 * Joint orientations: orientations[j] is the rotation of the bone that ends in joint j (parent -> j) in the same
 * camera space: local +Y runs along the bone, local +Z stays close to the torso forward vector (wrist, hand and
 * hand tip: the palm normal), local +X = Y x Z. SpineBase uses SpineBase -> SpineMid. Port of the Legacy PSCam
 * Sensor rule; a person who faces the camera reads close to identity. Not compared with a real Kinect v2.
 *   - Always a finite unit quaternion on a tracked body. A joint's TrackingState does not change its orientation (it follows the
 *     published positions), so check tracking_state of both ends of the bone. Identity (0, 0, 0, 1) when the
 *     bone has no length (a filtered joint eases towards it) or one of its ends has no finite position.
 *   - Wrist, Hand and HandTip (both sides) are low-pass filtered over time (18..55 ms, from the frame
 *     timestamps). The filter is kept per handle and slot and starts over when the tracking_id changes, the slot
 *     is lost or no frame was read for 1 s. The other joints are computed from the current frame only.
 *   - q and -q are the same rotation; the sign may change from one frame to the next.
 *
 * Floor: floor_clip_plane (x, y, z, w) means x*X + y*Y + z*Z + w = 0. The service does not measure the floor, so
 * every frame reports a default level floor LPSCAM_KINECT_ASSUMED_FLOOR_DISTANCE_M below the camera,
 * (0, 1, 0, 1.05), with LPSCAM_KINECT_FRAME_FLAG_FLOOR_ASSUMED set and LPSCAM_KINECT_FRAME_FLAG_FLOOR_VALID
 * clear. The camera height is not measured either, so the feet do not necessarily lie on this plane. The pose
 * itself is levelled (an estimated camera tilt is removed from the joints around the body centre); the body centre
 * is not.
 *
 * Size: the skeleton is normalized to a dancer about 1.75 m tall, so bone lengths are not a body measurement. The
 * proportions of the hips, spine, neck and head are those of a Kinect v2 (measured on one dancer), so HipLeft and
 * HipRight sit closer together than the hip landmarks of LPSCamBodySlot. The body centre (center_x_m / center_y_m /
 * depth_m) is in real metres. The pose is predicted up to 60 ms ahead to make up for the latency. Hips and legs the
 * camera does not see are completed from the learned body and read Inferred.
 */
#define LPSCAM_KINECT_JOINT_COUNT        25u
#define LPSCAM_KINECT_BODY_COUNT         6u     /* Kinect BODY_COUNT; only slots < LPSCAM_MAX_BODIES are filled */
#define LPSCAM_KINECT_TRACKED_MIN_CONF   0.30f  /* Tracked at or above (native PS4CAM uses 0.3 too) */
#define LPSCAM_KINECT_INFERRED_MIN_CONF  0.10f  /* Inferred at or above, below Tracked */

/* Kinect v2 JointType order (Kinect for Windows SDK 2.0). */
typedef enum LPSCamKinectJointType {
    LPSCAM_KJ_SPINE_BASE     = 0,
    LPSCAM_KJ_SPINE_MID      = 1,
    LPSCAM_KJ_NECK           = 2,
    LPSCAM_KJ_HEAD           = 3,
    LPSCAM_KJ_SHOULDER_LEFT  = 4,
    LPSCAM_KJ_ELBOW_LEFT     = 5,
    LPSCAM_KJ_WRIST_LEFT     = 6,
    LPSCAM_KJ_HAND_LEFT      = 7,
    LPSCAM_KJ_SHOULDER_RIGHT = 8,
    LPSCAM_KJ_ELBOW_RIGHT    = 9,
    LPSCAM_KJ_WRIST_RIGHT    = 10,
    LPSCAM_KJ_HAND_RIGHT     = 11,
    LPSCAM_KJ_HIP_LEFT       = 12,
    LPSCAM_KJ_KNEE_LEFT      = 13,
    LPSCAM_KJ_ANKLE_LEFT     = 14,
    LPSCAM_KJ_FOOT_LEFT      = 15,
    LPSCAM_KJ_HIP_RIGHT      = 16,
    LPSCAM_KJ_KNEE_RIGHT     = 17,
    LPSCAM_KJ_ANKLE_RIGHT    = 18,
    LPSCAM_KJ_FOOT_RIGHT     = 19,
    LPSCAM_KJ_SPINE_SHOULDER = 20,
    LPSCAM_KJ_HAND_TIP_LEFT  = 21,
    LPSCAM_KJ_THUMB_LEFT     = 22,
    LPSCAM_KJ_HAND_TIP_RIGHT = 23,
    LPSCAM_KJ_THUMB_RIGHT    = 24
} LPSCamKinectJointType;

/* Kinect v2 TrackingState values. */
typedef enum LPSCamTrackingState {
    LPSCAM_TRACKING_STATE_NOT_TRACKED = 0,
    LPSCAM_TRACKING_STATE_INFERRED    = 1,
    LPSCAM_TRACKING_STATE_TRACKED     = 2
} LPSCamTrackingState;

/* Kinect v2 HandState values. The service does not classify hands yet: a tracked body reports
 * LPSCAM_HAND_STATE_UNKNOWN while its Hand joint is Tracked or Inferred and LPSCAM_HAND_STATE_NOT_TRACKED
 * when it is NotTracked, always with LPSCAM_TRACKING_CONFIDENCE_LOW (BlazePose Full has only three hand
 * points per side, which cannot tell an open hand from a fist reliably). Open / Closed / Lasso are never
 * reported yet. */
typedef enum LPSCamHandState {
    LPSCAM_HAND_STATE_UNKNOWN     = 0,
    LPSCAM_HAND_STATE_NOT_TRACKED = 1,
    LPSCAM_HAND_STATE_OPEN        = 2,
    LPSCAM_HAND_STATE_CLOSED      = 3,
    LPSCAM_HAND_STATE_LASSO       = 4
} LPSCamHandState;

/* Kinect v2 TrackingConfidence values (hand state confidence). */
typedef enum LPSCamTrackingConfidence {
    LPSCAM_TRACKING_CONFIDENCE_LOW  = 0,
    LPSCAM_TRACKING_CONFIDENCE_HIGH = 1
} LPSCamTrackingConfidence;

#define LPSCAM_KINECT_FRAME_FLAG_FLOOR_VALID   0x00000001u /* floor_clip_plane was measured (never set yet) */
#define LPSCAM_KINECT_FRAME_FLAG_FLOOR_ASSUMED 0x00000002u /* floor_clip_plane is the default level floor */

#define LPSCAM_KINECT_ASSUMED_FLOOR_DISTANCE_M 1.05f /* camera height of the default floor (m) */

#pragma pack(push, 1)

typedef struct LPSCamKinectJoint {
    float    x;              /* CameraSpacePoint X (m, +X = sensor's left)                    */
    float    y;              /* CameraSpacePoint Y (m, +Y = up)                               */
    float    z;              /* CameraSpacePoint Z (m, distance from the camera)              */
    uint32_t tracking_state; /* LPSCamTrackingState                                           */
    float    confidence;     /* [0..1] the state was computed from (held visibility)          */
    float    u;              /* normalized image X [0..1] in the RIGHT eye (unmirrored)       */
    float    v;              /* normalized image Y [0..1] in the RIGHT eye                    */
    uint32_t reserved;       /* 0                                                             */
} LPSCamKinectJoint;         /* 32 bytes */

typedef struct LPSCamKinectOrientation {
    float x, y, z, w;        /* Kinect JointOrientation: unit quaternion of the bone parent -> joint */
} LPSCamKinectOrientation;   /* 16 bytes */

typedef struct LPSCamKinectBody {
    uint32_t                is_tracked;            /* 1 = tracked body; 0 = every field 0 except slot */
    uint32_t                slot;                  /* LPSCam body slot = index in bodies[]            */
    uint64_t                tracking_id;           /* Kinect TrackingId = LPSCamBodySlot.body_id      */
    uint32_t                hand_left_state;       /* LPSCamHandState                                 */
    uint32_t                hand_left_confidence;  /* LPSCamTrackingConfidence                        */
    uint32_t                hand_right_state;      /* LPSCamHandState                                 */
    uint32_t                hand_right_confidence; /* LPSCamTrackingConfidence                        */
    uint32_t                depth_source;          /* LPSCamDepthSource                               */
    float                   presence_score;        /* Overall pose confidence [0..1]                  */
    float                   energy_raw;            /* Same as LPSCamBodySlot.energy_raw               */
    float                   energy_norm;           /* Same as LPSCamBodySlot.energy_norm              */
    uint32_t                reserved[4];           /* 0                                               */
    LPSCamKinectJoint       joints[LPSCAM_KINECT_JOINT_COUNT];       /* LPSCamKinectJointType order */
    LPSCamKinectOrientation orientations[LPSCAM_KINECT_JOINT_COUNT]; /* LPSCamKinectJointType order */
} LPSCamKinectBody;          /* 1264 bytes */

typedef struct LPSCamKinectFrame {
    uint32_t         struct_size;         /* Must be >= sizeof(LPSCamKinectFrame)                  */
    uint32_t         flags;               /* LPSCAM_KINECT_FRAME_FLAG_*                            */
    uint64_t         seq;                 /* Body sequence number (same as LPSCamBodyFrame.seq)     */
    uint64_t         timestamp_us;        /* Time of the source video frame (QPC, microseconds)     */
    uint64_t         source_video_seq;    /* Source video frame seq                                 */
    uint32_t         tracked_mask;        /* Bit i == bodies[i].is_tracked                          */
    uint32_t         body_count;          /* LPSCAM_KINECT_BODY_COUNT (entries in bodies[])         */
    uint32_t         provider_id;         /* LPSCamBodyProvider                                     */
    float            inference_ms;        /* Sum of this frame's ONNX runs                          */
    float            floor_clip_plane[4]; /* Kinect FloorClipPlane (x, y, z, w): measured when FLOOR_VALID,
                                             the default (0, 1, 0, 1.05) when FLOOR_ASSUMED                */
    uint32_t         body_frame_flags;    /* LPSCamBodyFrame.flags of the source frame              */
    uint32_t         reserved[3];         /* 0                                                      */
    LPSCamKinectBody bodies[LPSCAM_KINECT_BODY_COUNT];
} LPSCamKinectFrame;         /* 7664 bytes */

#pragma pack(pop)

/* Returns LPSCAM_API_VERSION (3). */
LPSCAM_API uint32_t LPSCAM_CALL LPSCam_GetApiVersion(void);

/* Queries LPSCamService & camera status without starting a USB stream. */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_GetStatus(LPSCamDeviceStatus* out_status);

/* Opens a shared client session to LPSCamService (starts USB capture if first client). */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_Open(
    LPSCamHandle* out_handle,
    const LPSCamOpenConfig* cfg /* May be NULL for defaults (1280x800 @ 60 FPS) */
);

/* Closes a client session (releases USB stream & ONNX body tracking when last client closes). */
LPSCAM_API void LPSCAM_CALL LPSCam_Close(LPSCamHandle handle);

/*
 * Copies the latest stereo YUY2 planes (left and/or right) from shared memory.
 * Either left_yuy2 or right_yuy2 may be NULL if that eye is not needed.
 * Waits up to timeout_ms for a new frame (0 = non-blocking check for new frame).
 * Eye names follow the PS4 Camera labels: for stereo the RIGHT plane is the geometric LEFT
 * camera of the pair (scene appears ~d px further right in it); disparity
 * d = u_right - u_left >= 0; Z = f * B / d.
 */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadStereoYuy2(
    LPSCamHandle handle,
    uint8_t* left_yuy2,
    uint32_t left_bytes,
    uint8_t* right_yuy2,
    uint32_t right_bytes,
    LPSCamFrameMeta* out_meta,
    uint32_t timeout_ms
);

/*
 * Reads the latest frame and converts the selected eye (Right, Left, or Side-by-Side)
 * into BGR24 in dst_bgr. For LPSCAM_EYE_BOTH_SBS, output width is 2 * eye_width.
 */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadColorBgr(
    LPSCamHandle handle,
    LPSCamEye eye,
    uint8_t* dst_bgr,
    uint32_t dst_bytes,
    LPSCamFrameMeta* out_meta,
    uint32_t timeout_ms
);

/* Turns the front PlayStation 4 Camera LED on (1) or off (0). */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_SetLed(LPSCamHandle handle, uint32_t enabled);

/* Requests a new ISP resolution/FPS mode (e.g. 1280x800@60, 640x400@60). */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_SetVideoMode(
    LPSCamHandle handle,
    uint32_t width,
    uint32_t height,
    uint32_t fps
);

/*
 * Enables (1) or disables (0) on-demand ONNX Runtime body tracking for this client session. The first enable loads the
 * models and may block (usually under 1 s, up to ~11 s on a very busy PC): do not call it on a render thread.
 */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_EnableBodyTracking(
    LPSCamHandle handle,
    uint32_t enabled
);

/* Copies the latest body tracking snapshot (up to 4 bodies x 33 landmarks) from Global\LPSCamBody. */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadBodyFrame(
    LPSCamHandle handle,
    LPSCamBodyFrame* out_body,
    uint32_t timeout_ms
);

/* Copies the latest 320x240 indexed silhouette mask (0=bg, 1..4=player slot) from Global\LPSCamBody. */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadSilhouetteMask(
    LPSCamHandle handle,
    uint8_t* dst_mask,
    uint32_t dst_bytes,
    LPSCamMaskMeta* out_meta,
    uint32_t timeout_ms
);

/*
 * API v3. Reads the latest body frame converted to Kinect v2 format (see the API v3 block above):
 * bodies[i] is LPSCam slot i (i < LPSCAM_MAX_BODIES; entries 4 and 5 are always untracked zeroes).
 * Same session, waits and cursors as LPSCam_ReadBodyFrame, with a cursor of its own (reading this does
 * not consume LPSCam_ReadBodyFrame / LPSCam_ReadSilhouetteMask frames, and seq matches theirs for the
 * same published frame). Body tracking must be enabled (LPSCam_EnableBodyTracking).
 */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadKinectBodies(
    LPSCamHandle handle,
    LPSCamKinectFrame* out_frame,
    uint32_t timeout_ms
);

#ifdef __cplusplus
}
#endif

#endif /* LPSCAM_H */
