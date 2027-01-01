# bboy-pose: Pose Analysis for Breaking

*   **Status:** Draft, living document
*   **Owner:** Ray (@ryq99)
*   **Last updated:** 2027-01-01 (daily run)

## Quickstart

Requires Python 3.10 to 3.12. On Linux, MediaPipe also needs `libegl1` and
`libgles2`.

```shell
pip install -r requirements-dev.txt
python predict.py path/to/image.png --output_dir data/outputs
pyink --check . && pylint bboy_pose predict.py tests && pytest
```

The first run downloads the MediaPipe Pose Landmarker model to `models/`.

## Objective

Turn video of breaking (breakdance) into structured, per-frame body pose data,
and use it to answer concrete questions dancers, coaches and judges ask: Is this
freeze stable? How many rotations was that windmill? How close is my flare to a
reference? The repo should grow from a single-image MediaPipe demo into a small,
tested pipeline with a measurable answer for each question.

## Background

Off-the-shelf pose models (MediaPipe, MoveNet, RTMPose, ViTPose) are trained
mostly on upright people: walking, sports, yoga. Breaking breaks those
assumptions:

*   **Inverted and sideways bodies.** Headspins, freezes and airflares put the
    head below the hips. Detectors that rely on an upright person prior miss the
    person or swap left and right.
*   **Fast rotation and motion blur.** Power moves reach several rotations per
    second, so single frames are blurry and limbs self-occlude.
*   **Floor contact.** Much of the vocabulary (footwork, freezes) is on the
    floor, with hands, head, shoulders and back as support points.
*   **No labeled data.** There is no public breaking pose dataset with move
    labels, so evaluation needs a small, purpose-built labeled set.

The project started as MediaPipe Pose on one hardcoded image that saved an
annotated copy. Everything below builds from that.

## Goals

1.  Extract per-frame 2D (and MediaPipe's relative 3D) landmarks from a video
    into a tidy, versioned table that downstream code reads without rerunning
    the model.
2.  Be robust to inverted poses, measured on a labeled set of breaking frames.
3.  Answer the bboy questions below with explicit, testable metrics.
4.  Keep the code Google-style, typed, tested and runnable from one command on
    a laptop CPU.

## Non-goals

*   Real-time or on-device inference. Offline batch processing of clips is the
    target; latency matters only enough to process a battle round in minutes.
*   Training a new pose model from scratch. Fine-tuning or test-time tricks are
    in scope only if the evaluation shows a gap that justifies them.
*   Producing an official judging score. The project produces signals that a
    human can inspect, not verdicts.
*   Multi-dancer tracking in crowded cyphers (deferred; see backlog).

## Bboy questions

Each question maps to one or more backlog items and must have a metric before
it is called answered.

| ID | Question | Signal | Metric |
| --- | --- | --- | --- |
| Q1 | Is this a freeze, and how stable is it? | Low joint velocity for N frames; center of mass over the support polygon | Hold duration (s); CoM drift (px/s); precision/recall vs. labeled freezes |
| Q2 | How many rotations, and how fast? (windmill, flare, headspin, swipe) | Unwrapped torso or hip-line angle over time | Count error vs. hand count; rotations/s |
| Q3 | Which move category is this clip? (toprock, footwork, power, freeze, transition) | Windowed features or a sequence model over landmarks | Macro F1 on held-out dancers |
| Q4 | How clean is the execution? | Leg extension, knee/hip angles, left/right symmetry | Angle error vs. reference; symmetry index |
| Q5 | How close is my move to a reference dancer? | Joint-angle sequences aligned with dynamic time warping | DTW distance; per-joint deviation |
| Q6 | Do hits land on the beat? | Velocity peaks vs. audio beat times | Mean offset (ms) of hits to nearest beat |
| Q8 | Which body parts support the dancer right now? | Lowest landmarks with near-zero velocity and floor contact | Accuracy vs. labeled support points per frame |
| Q7 | What does a battle round look like? | Move segments, variety, difficulty, transitions | Exploratory; define after Q1 to Q3 work |

## Overview

```
video / image
    │
    ▼
1. Ingest          decode frames, timestamps, optional resize
    │
    ▼
2. Pose extraction MediaPipe Pose Landmarker (backend behind an interface),
    │              optional rotation test-time augmentation for inverted poses
    ▼
3. Landmark table  one row per (clip, frame, landmark): x, y, z, visibility
    │              written to Parquet with a schema version
    ▼
4. Smoothing       One Euro / Savitzky-Golay filter, gap filling
    │
    ▼
5. Features        joint angles, velocities, center of mass, torso orientation
    │
    ▼
6. Analyzers       freeze detector, rotation counter, move classifier, DTW
    │
    ▼
7. Outputs         annotated video, per-clip JSON/CSV report, plots
```

### Design choices

*   **Persist landmarks, not just pictures.** Pose inference is the expensive,
    model-dependent step. Writing a landmark table once lets features and
    analyzers iterate fast and makes backends comparable on the same clips.
*   **Backend interface.** Pose extraction sits behind one function signature
    (frames in, landmark table out) so MediaPipe can be swapped for RTMPose or
    ViTPose without touching features or analyzers.
*   **Rules before models.** Freezes and rotations are well defined
    geometrically, so start with transparent heuristics and a labeled
    evaluation; move to learned models only for Q3, where rules won't scale.
*   **Normalized coordinates.** Features use body-relative units (for example,
    torso length) so camera distance and resolution don't change the answer.

## Alternatives considered

### Pose backend

| Option | Pros | Cons | Verdict |
| --- | --- | --- | --- |
| MediaPipe Pose Landmarker (BlazePose) | 33 landmarks incl. feet and hands; relative 3D; CPU-fast; pip install | Single-person per detector call; upright-person prior hurts inverted poses | **Default.** Already used; good enough to build the pipeline and eval |
| MoveNet (Thunder) | Very fast, robust on fitness/dance | 17 keypoints, no feet, 2D only | Skip; feet matter for freezes and footwork |
| RTMPose / RTMW (MMPose) | Top-down SOTA accuracy, whole-body variants, multi-person | Heavier install (mmcv), needs a person detector | **First alternative** to benchmark once the eval set exists |
| ViTPose | Strong accuracy, good on unusual poses | GPU-hungry; slow on CPU | Benchmark only if RTMPose still fails on inverted frames |

### 2D vs 3D

MediaPipe's world landmarks are a relative, monocular 3D estimate and are noisy
in fast rotation. Start with 2D image coordinates for Q1, Q2 and Q6, where 2D is
enough, and use 3D only for Q4 and Q5, where out-of-plane angles matter. Lifting
models (for example, MotionBERT) are deferred until 2D results show the need.

### Handling inverted poses

1.  **Rotation test-time augmentation (TTA):** run the model on the frame
    rotated by 0, 90, 180 and 270 degrees, keep the result with the highest
    mean visibility, and rotate landmarks back. Cheap, no training, 4x cost.
2.  **Tracking from previous frame:** use VIDEO mode so the landmarker tracks
    instead of re-detecting. Cheap, but fails after a full loss.
3.  **Fine-tuning on breaking frames:** best ceiling, but needs labeled data.

Plan: do 2 by default, add 1 behind a flag, measure both on the eval set, and
only consider 3 if the measured gap is large.

## Evaluation

*   **Eval set.** About 200 frames from 20+ clips across at least 10 dancers,
    stratified by category (upright, floor, inverted, mid-rotation), labeled
    with keypoints; plus clip-level labels for freezes, rotation counts and
    move categories.
*   **Pose metrics.** PCK@0.2 (torso-normalized) and detection rate, reported
    separately for inverted frames, which is the number that matters here.
*   **Task metrics.** As listed per question above. Splits are by dancer, not
    by frame, to avoid leaking a dancer's style between train and test.
*   **Regression guard.** A few short fixture clips with stored expected
    outputs run in CI so changes don't silently shift results.

## Code and style

*   Follows the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html):
    4-space indent, 80-column lines, type hints, Google-style docstrings.
*   Lint with `pylint` using Google's `pylintrc`; format with `pyink`.
*   Tests with `pytest`; CI runs lint and tests on every pull request.

## Roadmap

| Milestone | Scope | Exit criteria |
| --- | --- | --- |
| M0: Foundations | Repo hygiene, Google style tooling, tests, CI, modern MediaPipe API | CI green; one-command image run |
| M1: Video to landmarks | Video ingest, landmark table, annotated video, smoothing | A clip produces a Parquet table and an annotated MP4 |
| M2: Measure | Eval set, pose metrics, rotation TTA comparison | PCK on inverted frames reported for each option |
| M3: First answers | Freeze detector (Q1), rotation counter (Q2) | Metrics on the eval set beat a stated baseline |
| M4: Understand moves | Move classifier (Q3), reference comparison (Q5) | Macro F1 and DTW reports on held-out dancers |
| M5: Musicality and rounds | Beat alignment (Q6), round summaries (Q7) | Per-round report |

## Backlog

This table drives the daily work: each run reviews it, reprioritizes, picks the
top open item, ships it in one pull request and updates its status here.

Priority: P0 now, P1 next, P2 later. Status: Open, In review, Done, Blocked.

| ID | Type | Item | Priority | Status | Notes |
| --- | --- | --- | --- | --- | --- |
| I1 | Improvement | Repo hygiene: `.gitignore`, drop `.DS_Store` and `__pycache__`, pinned requirements incl. OpenCV | P0 | In review | M0; PR #2 |
| I2 | Improvement | Google style tooling (pylint, pyink) and refactor `predict.py` and utils with types, docstrings and a CLI | P0 | In review | M0; PR #2 |
| I3 | Improvement | `pytest` suite and GitHub Actions lint + test workflow | P0 | In review | M0; PR #2 |
| I4 | Improvement | Migrate from removed `mp.solutions.pose` to the MediaPipe Tasks Pose Landmarker | P0 | In review | M0; PR #2; legacy API is gone in current MediaPipe releases |
| F1 | Feature | Video ingest and per-frame landmark table (Parquet, schema version) | P0 | In review | M1; PR #3; unblocks every question |
| F2 | Feature | Annotated video output | P1 | Open | M1; for eyeballing results, after F3 |
| F3 | Feature | Temporal smoothing and gap filling (One Euro filter) | P0 | In review | M1; PR #5; zero-phase by default for offline clips |
| F4 | Feature | Feature module: joint angles, velocities, center of mass, torso angle | P1 | In review | M1; PR #4; inputs for Q1 to Q5 |
| F5 | Feature | Labeled eval set and PCK / detection-rate metrics by pose category | P1 | Open | M2; needs labeled clips from Ray |
| F6 | Feature | Rotation test-time augmentation for inverted poses | P1 | Open | M2; compare against VIDEO-mode tracking |
| Q1 | Question | Freeze detector and stability score | P1 | Open | M3; needs F3, F4 |
| Q2 | Question | Rotation counter and speed for power moves | P1 | Open | M3; needs F3, F4 |
| Q8 | Question | Which body parts support the dancer at each moment (hands, head, shoulders, back, feet)? | P1 | Open | M3; needs F4; a shared signal for Q1, Q2 and Q3 |
| F7 | Feature | Pose backend interface plus RTMPose adapter for benchmarking | P2 | Open | M2 |
| I5 | Improvement | Update Dockerfile: supported Python and Debian base, no notebook as default command | P2 | In review | PR #6; CI now builds and smoke-tests the image |
| I6 | Improvement | Bridge the landmark table to feature arrays (pivot to frames x 33 x D in pixels) | P0 | Open | Joins F1, F3 and F4; next once #2 to #5 merge |
| Q3 | Question | Move category classifier | P2 | Open | M4; needs labels |
| Q4 | Question | Execution cleanliness: extension and symmetry | P2 | Open | M4 |
| Q5 | Question | Reference comparison with DTW | P2 | Open | M4 |
| Q6 | Question | Beat alignment of hits | P2 | Open | M5; needs audio beat tracking |
| Q7 | Question | Battle round summary | P2 | Open | M5; exploratory |
| F8 | Feature | Multi-dancer tracking for cyphers | P2 | Open | Non-goal for now |

## Open questions

*   Which clips can be used for the eval set (own footage vs. public battle
    videos, and their licenses)?
*   Is CPU-only a hard constraint, or is a GPU available for benchmarking
    heavier backends?
