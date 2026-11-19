# Status

## Current stage

S1 court calibration. Implemented on branch `s1-court-calibration`; measured
on real footage. Not yet accepted: the criteria that need hand-marked frames
cannot be measured until those frames exist.

## Done

- Private repository `ryui1001/tennis-analytics`, layout as in `README.md`.
- Two sample videos under `datasets/samples/`:
  `sample1-near-1080p60.mp4` (1920x1080, 60 fps, 23 min) and
  `sample2-wide-2160p60.mp4` (3840x2160, 60 fps, 10 min).
- `docs/architecture.md`, `docs/roadmap.md`,
  `docs/designs/2026-11-19-s1-court-calibration-design.md`,
  `docs/superpowers/plans/2026-11-19-s1-court-calibration.md`.
- S1 tasks 1-13 implemented test-first. Suite: 75 passed, `ruff` clean.
- Court detection pipeline on real frames: surface region by colour family
  (`court_region`), white lines by local top-hat inside that region
  (`court_line_mask`), line clustering, candidate search over
  near baseline + near service line + both doubles sidelines, fit checked
  against the singles sidelines and the centre service line, then refined
  against the strong lines.

## Measured

`sample1-near-1080p60.mp4`, 20 frames, one per 60 s (`results/s1/sample1/`):

| Criterion | Required | Measured |
|---|---|---|
| Reported success | >= 0.90 | 0.95 |
| False success on negative frames | 0 | 0 (no negatives supplied yet) |
| Median 4-corner error | <= 10 px | not measured, no annotations |
| Drift of corners over the video | <= 5 px | 1.5-6.9 px near, 16-41 px far |

Distance from every projected marking to the nearest white pixel, t=60:

| Marking | Median px | Marking | Median px |
|---|---|---|---|
| `baseline_near` | 0.0 | `service_near` | 0.0 |
| `sideline_left` | 0.0 | `service_far` | 9.5 |
| `sideline_right` | 0.0 | `singles_left` | 0.0 |
| `baseline_far` | 7.0 | `singles_right` | 0.0 |
| | | `centre_service` | 0.0 |

Synthetic check (rendered court, sub-pixel lines): worst corner 3.4 px,
median over the four corners 2.1 px.

## Findings

- The two doubles sidelines are NOT parallel in the image and differ by about
  40 degrees of image angle, so the planned "two direction families" cannot
  separate them. Replaced by horizontal/slanted split plus left-right ordering
  at the near baseline.
- The strong horizontal line at v=601 in `sample1` is the net's white top band,
  not the far baseline. Treating it as the far baseline puts the singles lines
  25-42 px off; the near service line at v=717 is the correct second line.
- Cloud and shadow move the court surface chroma from 39 to 33 while its hue
  stays within a few degrees. A fixed chroma floor cut the surface along the
  shadow line and lost every shaded sideline, which was the single biggest
  cause of failures (success 0.55).
- The near half of the court fits to 0-1 px and the far half is 5-12 px off.
  The residual grows towards the far end in a way a single homography cannot
  express, so lens distortion is the likely cause.
- `sample1` starts with a black frame at t=0, which is counted as a failure.

## Open decisions

- `MIN_COURT_COVERAGE = 0.4` labels anything `low`. The real court covers
  0.13 of the frame, so no real frame can ever be `high`. Needs a new threshold
  or the label should be dropped.
- Corner drift is worst at the far end because the far baseline is rarely
  detected and the far corners are then an extrapolation. Camera-fixed pooling
  over sampled frames is the planned remedy and needs your approval as it makes
  the reported calibration per video rather than per frame.
- The service line distance of 6.40 m from the net was confirmed on unofficial
  sources only.

## Next

1. You mark 10 frames per video: `scripts/annotate_corners.py --corners ...`
   plus timestamps of frames with no court for the negative test.
2. Re-run `scripts/evaluate_calibration.py --annotations` and record all five
   criteria.
3. Decide the coverage threshold.
4. Implement camera-fixed pooling if drift still fails.

## Verification data

| File | Role |
|---|---|
| `datasets/samples/sample1-near-1080p60.mp4` | near composition, 1080p60 |
| `datasets/samples/sample2-wide-2160p60.mp4` | far and high composition, 2160p60 |
| `results/s1/sample1/` | summary JSON plus one overlay per frame |
| `results/s1/debug/` | mask and candidate-diagram screenshots |

## Known risks

- Strong shadows on a clay court, and white objects outside the court.
- The near composition cuts part of the court out of frame, limiting how much
  of the court a calibration can be based on.
- A 30 fps version is still to be produced by dropping every other frame.
