# Vision-Guided Paper Plane

An 18 g paper plane that steers itself to a target, using one camera on the ground and no sensors on the plane.

<p align="center"><img src="docs/presentation/video/best_flight_fly_164853.gif" alt="A guided flight, with the tracker's marks and the commands sent" width="640"></p>

*A test flight that passed within 6 pixels of the target (red cross). The panel shows the throttle and steering sent on every frame.*

Built for the **TL@SUTD Robotics Innovation Challenge 2026** by a team of four, as part of SUTD's 30.114 course. A Raspberry Pi 5 tracks the plane by its pink and cyan wings and flies it by electronically moving the sticks of an ordinary RC transmitter.

**We were the only team to hit the target on all three flights in the finals.** We also won the **Best Innovation Award** and came **1st in the preliminaries**, together with our [autonomous robot dog](https://github.com/Tringpore/lite3-autonomous-navigation).

## Watch the finals

[![The three finals flights on YouTube](docs/readme/video-finals.jpg)](https://youtu.be/XUYEaCfFCno)

## The plane

| 18 g, ready to fly | CAD model, from above and below |
|---|---|
| ![The plane on a scale](docs/readme/plane.jpg) | ![CAD model of the plane from above and below](docs/readme/plane-cad.jpg) |

- **Two motors, no moving wing parts.** It turns by running one motor faster than the other, and climbs or sinks by changing both.
- **Two colors.** A pink wing next to a cyan wing is much harder to mistake for something else than a single color, and the line between them shows how far the plane is banking.
- **Light but stiff.** The wing is thin card with a 39 cm span, stiffened underneath with carbon fiber ribs and a spar along the front edge.
- **Cut by machine.** The parts are cut from the CAD file's DXF on a Zünd digital cutter, so every plane flies the same way.

A rubber-band launcher throws the plane into the air. It is designed to ride on the robot dog, along with the camera, Raspberry Pi and transmitter.

| Launcher CAD | On the robot dog, with the plane loaded |
|---|---|
| ![CAD model of the launcher](docs/readme/launcher-cad.jpg) | ![The team with the robot dog carrying the launcher and plane](docs/readme/robot-with-plane.jpg) |

## How it works

This loop runs about 30 times a second. It takes 41 to 47 ms from taking a picture to moving the sticks.

```mermaid
flowchart LR
    CAM["Camera<br/>2304 x 1296, 30 fps"] --> DET["Detector<br/>wing colors + motion"]
    DET --> CHK["Plane checker<br/>YOLO11n on Hailo-8"]
    CHK --> KF["Kalman filter<br/>position + velocity"]
    KF --> ERR["Error in meters<br/>sideways, height"]
    ERR --> PD["PD controller<br/>steering, throttle"]
    PD --> DAC["DAC"] --> TX["RC transmitter"]
    TX -.->|radio| PLANE(["Plane"])
    PLANE -.->|seen by| CAM
```

### 1. Find the plane

The detector looks for pink and cyan pixels in HSV, groups them, and pairs a pink blob with a cyan one if their size, spacing and tilt look like a pair of wings. A small neural network then checks each match in about 1 ms, which rejects posters, lettering and red shirts.

![Detection steps](docs/presentation/img/detection_steps.jpg)

*Left to right: camera, pink pixels, cyan pixels, the matched pair, and the crop the network checks.*

### 2. Track it

Far away, the wings are only a few pixels wide and often disappear. A constant-velocity Kalman filter smooths the measurements and predicts where the plane is until the camera finds it again.

![One tracked frame, explained](docs/presentation/img/anatomy_tracked_frame.jpg)

*One tracked frame. The yellow box is where the software searches, and the cyan arrow is where it expects the plane to go next.*

### 3. Steer it

The plane's width in the picture gives its distance, which turns the pixel error into meters. Two PD loops then correct it: sideways error drives the steering, and height error drives the throttle. Steering and bank angle are limited, because early versions with stronger corrections rolled the plane into the floor.

![Pixels to meters](docs/presentation/img/geometry_pixels_to_metres.png)

For the full explanation, with the equations, plots and failed flights, see **[docs/presentation](docs/presentation/README.md)**.

## Results

It took more than 300 test flights to get there.

![Four moments from a flight that went through the target](docs/presentation/img/story_success_through_target_fly_172753.jpg)

*Four moments from a test flight, from launch to target.*

| Guided test flights | Flights | Within 100 px of the target | Typical miss |
|---|---|---|---|
| First day, Nov 16 | 4 | 0 | 409 px |
| Final setup, Nov 20 | 15 | 13 | 26 px |

*The miss is the closest the plane came to the target in a picture 2,304 pixels wide. The light and target position changed between days, so this isn't a perfect comparison.*

![Frame sheet of a flight](docs/readme/flight-sheet.jpg)

*Every flight is logged and can be replayed frame by frame. Most fixes came from studying sheets like this one.*

## Hardware

| Part | Used for |
|---|---|
| Raspberry Pi 5 (8 GB) | Runs the whole loop |
| Camera Module 3 | The only sensor |
| Hailo-8 AI accelerator | Runs the plane checker |
| GP8413 two-channel DAC | Drives the transmitter's throttle and steering |
| RC transmitter and receiver | Radio link to the plane |
| 40 cm paper plane, two motors | 180 gsm paper, 18 g |

## Try it without the plane

You can replay real flights on a laptop:

```bash
git clone https://github.com/Tringpore/vision-guided-paper-plane.git
cd vision-guided-paper-plane
python3 -m pip install -r requirements.txt
python3 tools/flight_replay.py docs/presentation/clips/fly_164853.mp4
```

This draws the flight's own log over its video and saves it in `results/replays/`. To run the tests:

```bash
python3 -m pytest tests
```

The launcher and remote-control tests need Linux. The rest also run on Windows.

## What's in this repo

| Folder | What's inside |
|---|---|
| [`vision/`](vision) | Detector, Kalman filter tracker, plane checker |
| [`control/`](control) | PD controller, flight sequence, DAC and launcher servo |
| [`pi/`](pi) | Programs that run on the Raspberry Pi, including `fly.py` |
| [`tools/`](tools) | Labeling, tuning, scoring and replaying flights |
| [`config/`](config) | Colors for different lighting, controller settings |
| [`tests/`](tests) | Automated tests |

| Guide | What it covers |
|---|---|
| [OPERATIONS.md](OPERATIONS.md) | Every tool, and the commands for a flying day |
| [docs/TRACKER.md](docs/TRACKER.md) | How the tracker works and how to tune it |
| [docs/CONTROL.md](docs/CONTROL.md) | The controller and its safety checks |
| [README_TUNING.md](README_TUNING.md) | Tuning at the venue |

This is a cleaned-up copy of our private team repo, without the commit history. Hostnames and network addresses in the docs are placeholders.

## Team

![The team with the Best Innovation Award](docs/readme/team.jpg)

*The paper plane and robot dog teams with the Best Innovation Award.*

| | Main areas |
|---|---|
| **JJ** | Computer vision, Kalman filter tracking, plane CAD, PD guidance and flight software |
| **Aristha** | Plane hardware, CAD and cutting, tracking and control tuning |
| **QY** | Launcher hardware, robot dog integration |
| **Mark** | Launcher |
