# Spike B model sources (official artifacts only, design §5-B ruling)

The design's first candidate was MoveNet MultiPose Thunder TFLite. An earlier
session concluded the tfhub.dev downloads were gone, but that was wrong: the
probed URL pattern used the slug `movenet_multipose` and HEAD requests, and
tfhub answers both with 404/HTML. The working pattern is
`lite-model/movenet/multipose/lightning/...` with GET. Re-checked 2026-11-21:

| file | URL | SHA256 | size |
|---|---|---|---|
| `weights/movenet_multipose_lightning_fp16.tflite` | <https://tfhub.dev/google/lite-model/movenet/multipose/lightning/tflite/float16/1?lite-format=tflite> | `d4489f89e6bd6777a8b9a1a16189832131f84ff90d82fae729e670b84d7948dd` | 9585276 B |

MultiPose **Thunder** remains genuinely unavailable (no `thunder` lite-model
slug answers; only SavedModel variants ever existed), so the rescue probe
used Lightning fp16 (input 192 native, dynamic-shaped; output `[1, 6, 56]`
= 17 keypoints (y, x, score) + box y_min,x_min,y_max,x_max normalized +
person score; NMS bundled, torch-free).

Still substituted within the same design intent (multi-person boxes +
17-keypoint body, torch-free runtime, Apache-2.0, Google-official download):
MediaPipe's pose models — MoveNet-based landmarker (`heavy` = Thunder-class
body model, first 17 of its 33 landmarks are exactly COCO-17) plus the
BlazePose person detector. Pre/post-processing (anchor decode, NMS, crop
geometry) is ours, exactly the cost §5-B predicted.

Downloaded 2026-11-20 from the official `storage.googleapis.com/mediapipe-assets`
bucket, verified against the SHA256 below (re-downloadable from the URLs):

| file | URL | SHA256 | size |
|---|---|---|---|
| `weights/pose_detection.tflite` | <https://storage.googleapis.com/mediapipe-assets/pose_detection.tflite> | `9ba9dd3d42efaaba86b4ff0122b06f29c4122e756b329d89dca1e297fd8f866c` | 2959046 B |
| `weights/pose_landmark_heavy.tflite` | <https://storage.googleapis.com/mediapipe-assets/pose_landmark_heavy.tflite> | `59e42d71bcd44cbdbabc419f0ff76686595fd265419566bd4009ef703ea8e1fe` | 27709200 B |

## Measured deviations from the legacy MediaPipe graphs

The decoder is ported from the official `pose_detection_cpu.pbtxt` and the
`SsdAnchorsCalculator` / `TensorsToDetectionsCalculator` / weighted-NMS /
`AlignmentPointsRectsCalculator` / `RectTransformationCalculator` sources,
but four choices had to be made from measurements on a real frame
(`sample1` t=150 s, 1920x1080). They belong in the comparison table:

1. **Detector input is RGB floats in [0,1]**, not the legacy CPU graph's
   [-1,1]. The `mediapipe-assets` file is the Tasks variant: at [-1,1] the
   highest sigmoid score was 0.445 and no box passed 0.5; at [0,1] four
   boxes passed with scores 0.52-0.61.
2. **Weighted NMS keeps the head anchor's keypoints** for the landmark ROI.
   The official implementation averages overlapping keypoints, but the same
   person's anchors are up to 300 px apart in y here; averaging produced a
   crop where both ankles scored below 0.1.
3. **The pose-presence gate is 0.05, not the official 0.5.** On this frame
   the only crop with visible ankles (0.97 / 0.89) had a presence flag of
   0.27, while the crop with the highest flag (0.92) had both ankles below
   0.1. The relaxed gate keeps contact measurements real instead of missing.
4. **The bbox/contact bottom comes from the landmarks, not the detector
   box.** The pose detector's box is documented as a *face* box; using its
   bottom would put the contact point hundreds of pixels above the feet.
   The full-body box is the 33-landmark extent and the sole is 4 % of body
   height below the lowest landmark.

The torchfree backend therefore deviates from a stock PoseLandmarker by
these four measured choices; all are visible in `torchfree_backend.py`.
