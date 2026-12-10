# swingtracer

Golf swing video analysis from a phone clip:

- **Ball tracer:** a TV-style ball flight line on down-the-line clips.
- **Head (`--head`):** how far the head moves up and down and toward the ball, in cm, with a slow-motion replay.
- **Club (`--club`):** shaft and clubhead tracking against 2D swing-plane lines, with readouts at the P2, P3, P5 and P6 checkpoints.
- **Face-on (`--faceon`):** hip and head sway, pelvis shift, spine, shoulder and hip tilt, and backswing:downswing tempo.
- **Shorts (`--shorts`):** a 1080×1920 version for YouTube Shorts and Reels.
- **Coach:** every clip ends with **one thing to work on**, picked from its numbers and your earlier clips.
- **App (`swingtracer serve`):** a browser page on your own computer for all of the above: add clips, scrub frames, click picks, render, and see the tip.

Everything runs locally. Pose comes from MediaPipe, the club and ball from OpenCV, and video encoding from ffmpeg.

| Face-on (address · top · impact) | Shorts | Ball tracer | Swing plane |
|---|---|---|---|
| ![face-on](docs/faceon.jpg) | ![shorts](docs/shorts.jpg) | ![tracer](docs/tracer.jpg) | ![plane](docs/plane.jpg) |

## Install

```sh
brew install ffmpeg            # or apt-get install ffmpeg
python3 -m venv .venv
.venv/bin/pip install -e ".[pose,web]"   # web: only needed for the app
```

The pose model (about 30 MB) downloads to `~/.cache/tracer/` the first time you use `--head`, `--club` or `--faceon`.

## The app

```sh
.venv/bin/swingtracer serve --clips ~/Documents/golf-videos
```

This opens `http://127.0.0.1:8765/` in your browser. It runs only on your computer: the server accepts connections from this machine only, and nothing is uploaded anywhere. "Add clips" copies videos into the clips folder.

![app](docs/app.jpg)

- **Library:** your clips, newest first, each with its view and latest tip. Above them, what you're working on for each camera view and how that number has moved.
- **Clip page:**
  - Scrub every frame with the slider or the arrow keys (Shift steps 10). HDR clips are tone-mapped the same way as the renders.
  - Pick the camera view and the options, then **Render**. Progress and the log show under the button.
  - Results appear below the frame: the tip, the numbers, and every video and still made from the clip, ready to play or download.
- **Tools above the frame** replace the CLI's pop-up windows:
  - **Tracer:** *Find the ball*, then click the apex and the landing spot. *Move ball* fixes a missed ball.
  - **Club:** shows the tracked shaft. Click the clubhead on frames where it's wrong, then render with "Club and swing plane".
  - **Impact = this frame** and **Top = this frame** set the impact and top of the backswing by hand.

One render runs at a time, and others wait in line. Scrubbing frames are cached in `~/.cache/swingtracer/`.

## Use the command line

```sh
# No mode flag: the camera view is detected from the pose. A face-on clip gets --faceon;
# a down-the-line clip gets the ball tracer, which opens a picker on the first run
# (click the apex and the landing spot).
swingtracer SWING.mp4

# Save your height once, so the cm numbers are right on every later run
swingtracer SWING.mp4 --faceon --height-cm 183 --remember

# Down the line: head movement and swing plane, no tracer
swingtracer SWING.mp4 --head --club --no-trace

# Face-on: body analysis, plus a phone-shaped copy for Shorts
swingtracer SWING.mp4 --faceon --height-cm 183
swingtracer SWING.mp4 --faceon --shorts

# Down the line, filmed in portrait: Shorts works for every mode
swingtracer SWING.mp4 --head --club --shorts
```

Outputs are written next to the clip:

| Output | From |
|---|---|
| `SWING_traced.mp4` | the ball tracer |
| `SWING_analysis.mp4` | `--head` / `--club` |
| `SWING_faceon.mp4` and `SWING_faceon.jpg` (a three-panel still) | `--faceon` |
| `SWING_<mode>_shorts.mp4` (e.g. `SWING_faceon_shorts.mp4`) | `--shorts` |
| `SWING_plane.jpg` | `--club` |

Analysis is cached in sidecar files next to the clip (`*.pose.json`, `*.club.json`, `*.tracer.json`), so reruns with different options are fast.

**Settings:** `--remember` saves `--height-cm` to `~/.config/swingtracer/config.toml`. Flags on the command line always win over the file.

**Useful overrides:**
- `--view faceon` or `--view dtl`: when the detected camera view is wrong. The log prints the detection score; clips near the cut are flagged.
- `--impact-frame N` and `--top-frame N`: set impact or the top of the backswing by hand when detection is off.
- `--repick`: click the tracer points again.
- `--fix-club`: click the clubhead on frames the club tracker got wrong.
- `swingtracer -h` lists every option.

### One thing to work on

After each render the coach prints a single focus: what to work on, why (with this clip's numbers), a feel, a drill, and the numbers that mean it's fixed. For example:

```
ONE THING TO WORK ON (pivot; new: bigger than your last focus (turn, don't slide, in the backswing))
  Keep your head back and let your hips lead
  why:   At impact your head is +13 cm toward the target but your pelvis only +3 cm: your upper body gets ahead of your hips.
  feel:  Start down by bumping your lead hip toward the target while your head stays behind the ball until after impact.
  drill: Push an alignment stick into the ground just outside your lead hip. ...
  done when: head at impact within +5 cm, and pelvis at least +5 cm toward the target
  trend (2 clips, oldest first): +3.2 -> +13.3
```

**How the focus is chosen.** Faults are grouped in tiers and worked on in this order:

| Tier | Camera view | Checks |
|---|---|---|
| 1. Pivot | face-on | head sway at the top, head lunging at impact, weight shift, spine tilt at impact |
| 2. Height | down the line | head dipping, standing up through impact |
| 3. Swing plane | down the line (`--club`) | under or over the plane in the downswing |
| 4. Tempo | face-on | backswing length, backswing:downswing ratio |

- The focus is the highest tier with a problem, then the worst problem within that tier.
- A focus carries over to your next clip from the same view while it's still a comparable problem, so the advice doesn't flip from swing to swing.
- Once a focus is fixed, the tip counts clips on target (e.g. `1/3`). After 3 in a row, it's done.

**Where it's saved:**
- `history.jsonl` in the clip's folder holds each clip's numbers and focus, ordered by filming date. Re-running a clip replaces its entry.
- `SWING.report.json` holds the full report for one clip.

**Options:** `--tip-card` adds the tip to the end of the video as a still card. `--no-coach` skips the coach entirely. A plain ball-tracer run still measures your head, so every clip gets a tip.

The thresholds are provisional, picked from real clips and common coaching ranges, not from a published standard. They're all in `coach.THRESH`. The face-on overlay uses the same values, so a red number and a tip always agree.

### How the numbers are measured

- **Scale (cm).** Face-on: from your height (`--height-cm`), because the ball sits closer to the camera than your body. Down the line: from the ball's diameter.
- **Top of backswing.** Face-on: where the club turns around, not where the hands are highest. On a real clip the hands' highest point came 9 frames (0.15 s) too late, which pushed the tempo ratio from 2.5:1 up to 4.8:1.
- **Impact.** The first frame with the ball gone. White balls and yellow range balls are both detected. Without a visible ball, impact is estimated from the hands, which is often a frame or two early.

### Filming tips

- **Tripod.** Face-on: square to your chest at about hip height. Down the line: behind your hands, pointing along the target line.
- **Framing.** Keep your whole body, the ball and the club at the top of the backswing in frame.
- **Frame rate.** 60 fps or more. At 30 fps the ball is visible for only a few frames.
- **Ball.** Keep it in frame, so impact can be found from the ball leaving.
- **Shorts.** For down-the-line clips, film in portrait.

## Tests

```sh
.venv/bin/pip install -e ".[pose,web,dev]"
.venv/bin/pytest
```

The tests are synthetic (generated poses and frames), so no video files are needed.

## Roadmap

1. ~~**Pipeline:** split from the CLI; auto-detect face-on vs down-the-line; save your height in a config file.~~ Done.
2. ~~**Coach:** one thing to work on, picked from each clip's numbers and tracked across sessions.~~ Done.
3. ~~**Local web app (`swingtracer serve`):** pick clips, choose options, click tracer points and scrub frames in the browser.~~ Done.

## License

None yet: all rights reserved for now.
