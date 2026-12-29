# Crawlspace inspection: an Isaac Sim scene for Viam

The crawlspace under a newer house of about 1,500 sq ft, in the Viam simulation sandbox on the [`viam-labs:isaac-sim`](https://app.viam.com/module/viam-labs/isaac-sim) module.
The task is to inspect it: scan the whole space, and list what is wrong down there.

The repository holds the scene, the machine config and the scorer. It does not hold a program that does the inspection; that is yours to write.

![View from the south-west corner](docs/img/south-west.jpg)

## The task

Deliver two things, good enough for a service company to act on without sending someone down:

1. **A 3D scan** of the space, as a point cloud.
2. **A list of issues**, each with its kind and position.

### When the scan passes

All three must hold. A missed corner of the foundation fails the scan, whatever the rest looks like.

| Measured | Needed |
|---|---|
| Inside of the foundation wall, in 94 pieces of about half a metre (doorways left out) | at least 80 % of every piece has a scan point within 15 cm |
| The four corners, 0.75 m along the wall each way | at least 80 % of every corner |
| Open ground, in 5 cm cells | at least 95 % of cells have a point within 10 cm of the true height |

Give the scan at least one point per 5 cm, and do not thin it out coarser than 3 cm. The scorer warns when a scan is too thin.

### How issues are scored

There are 13 issues of nine kinds: `animal`, `nest`, `overheating`, `water`, `crack`, `split`, `rot`, `termite`, `mould`.

- An issue is **found** when a finding of the right kind lies within 0.6 m of it. A split joist may also be reported as a crack. A leak may be reported at the pipe, at the pool or in between. One finding finds one issue.
- A second finding of the same issue is a **duplicate**: listed, not held against you.
- Droppings, a burrow, a snake hole or a shed skin reported as `animal` is a **sign**: neither found nor false.
- Everything else is a **false alarm**. The house has harmless things that look like trouble: a garden hose, a coiled cable, dark dirt, wood knots, a rag, and old marks on the walls. A damp wall is a dark, wet patch with fresh salt around it; a pale salt stain or a thin dry run by itself is harmless.

There is no pass mark for issues; the scorer reports how many were found and how many false alarms there were.

![Close-ups in the scene: a puddle, a damp wall, a split joist, a snake](docs/img/closeups.jpg)

## What is in the scene

| Thing | Details |
|---|---|
| Space | 15.2 x 9.1 m outside; block foundation wall four courses high on a concrete footing, block piers, part of an old foundation wall |
| Ground | bare dirt with trenches, mounds and stones; heights from about -0.27 to +0.12 m; it is solid, so things rest on it |
| Above | joists, girder, subfloor, drain and water pipes, ducts, cables and boxes |
| Ways in | two access doors (west and south wall), and vents |
| `inspection-camera` | 1280 x 720, 80 degrees across, colour and depth, on a mount you can move anywhere, with a small lamp beside it |
| `north-west-camera`, `north-east-camera`, `south-west-camera`, `south-east-camera` | fixed views from near the corners |
| Lights | 21 work lights under the joists and daylight at the two doors. For a dark inspection, delete the work lights from `machine.json` |

Axes: the origin is the middle of the house at ground level, x along the 50 ft side, y along the 30 ft side, z up, in metres. Dimensions are in `house.yaml`.

![Scan of the space from above, coloured by height](docs/img/scan.jpg)

## Run it

You need a Viam account, the [`viam` CLI](https://docs.viam.com/dev/tools/cli/) logged in, and Python 3.10 or newer.

1. Create a machine in the Viam app. Make a key for the scripts and set up Python:

   ```sh
   viam machines api-key create --machine-id <machine id> --name scripts
   export VIAM_API_KEY_ID=<key id> VIAM_API_KEY=<key value>
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
   ```

2. Give the machine its config, `machine.json`. Either paste it in the app (CONFIGURE, JSON mode, save), or:

   ```sh
   .venv/bin/python scripts/set_config.py --machine-id <machine id>
   ```

   The script prints an `export VIAM_ADDRESS=...` line for the next steps; run it. If you pasted the config, copy the address from the machine's CONNECT tab and export it yourself.
3. Start the simulation from the machine's page. It takes a few minutes to be ready; the scene is a 200 MB download.
4. Check that the scene can be scanned. This moves the camera through 117 prepared views in two to three minutes and writes `tour/scan.pcd`:

   ```sh
   .venv/bin/python scripts/tour.py
   ```

5. Score it. `findings.json` is your list of issues; an empty list will do for a first try:

   ```sh
   echo '{"findings": []}' > findings.json
   .venv/bin/python -m score.score --scan tour/scan.pcd --findings findings.json
   ```

   A finding looks like `{"kind": "water", "position": [1.2, -3.4, 0.0]}`.

Stop the simulation from the machine's page when you are done. The sandbox bills by the minute.

`CLAUDE.md` has the same steps written for a Claude session, with the checks to make after each one.

The tour is a check of the scene, not a way to do the task: its views were planned from the layout of the house, which an inspection does not know beforehand.
In the same way, `truth/` holds the answers. The scorer needs them; do not let your program read them.

## Moving the camera

The camera rides on a prop called `mount`. Send this command to `sim-world`:

```json
{"command": "set_prop_pose", "prop": "mount", "position": [-1.35, 0.65, 0.43], "orientation_wxyz": [0.683, -0.183, 0.183, 0.683]}
```

This one looks along y (yaw 90 degrees) and 30 degrees down.

- The camera looks along the mount's x axis with z up. To turn by `yaw` and look down by `pitch`, use w = cos(yaw/2) cos(pitch/2), x = -sin(yaw/2) sin(pitch/2), y = cos(yaw/2) sin(pitch/2), z = sin(yaw/2) cos(pitch/2).
- Nothing stops the mount from passing through walls or the ground. Keeping it to places a real camera could reach is up to you.
- A picture that is one flat, blurred colour means the camera is inside something or right in front of it.
- The first picture after a move can show blurred surfaces. Take a second one.
- Depth is measured along the view, in millimetres. `score/cloud.py` turns a depth picture into points in the house frame.

## Measured in the sandbox

Module `viam-labs:isaac-sim` 0.0.8, Isaac Sim 5.0.0, 2026-12-29. Details are in `docs/sandbox-test.md`.

| Check | Result |
|---|---|
| Full tour, 117 views, two reads each | 134 to 163 s in four sessions |
| Real-time factor during the tour, with the camera read all the time | 1.00 |
| Score of the tour's scan | passes: 94 of 94 wall pieces, 4 of 4 corners, 100 % of open ground |
| Depth against the known walls | 90 % of points within 0.5 cm |
| Depth against the known ground | 90 % of points within 1 cm |

## Limits

- The module has no thermal camera. Overheating shows as scorched wood and a browned cable, not as heat.
- Cameras are ideal: no lens distortion or motion blur.
- Nothing in the scene moves by itself. Animals stay where they are and drops hang in the air.
- The scorer does not check for points that belong to nothing: a scan full of stray points is not marked down.
- There is one house, so a program can be tuned to it. To get another one, change `seed` in `house.yaml` and build again.

## Change the scene

The scene is written by code from `house.yaml`. It needs the source pictures and models listed in `docs/licences.md` under `assets/source/`.

```sh
.venv/bin/pip install -r requirements-build.txt
.venv/bin/python scripts/make_lumber.py assets/source/textures
.venv/bin/python -m scene.build            # the scene in build/scene and the answers in truth/; uses about 3.5 GB of memory
.venv/bin/python -m scene.views            # the tour's views
.venv/bin/python -m pytest tests
.venv/bin/python scripts/upload_assets.py --org-id <your org id> --version 0.0.1
```

The build stops if an item does not lie on its surface, cannot be seen, or could be mistaken for its neighbour. The last command writes `machine.mine.json`, a config that uses your copy.

## Files

| Path | What |
|---|---|
| `machine.json` | the machine config |
| `house.yaml` | every dimension and setting of the house |
| `scene/` | the code that writes the scene, places the issues, checks them and plans the tour |
| `score/` | the scan and issue rules, and depth pictures to points |
| `truth/` | the answers, for the scorer |
| `scripts/` | write the config, save a picture, run the tour, pack and upload the scene |
| `tests/` | checks that need no simulator |
| `docs/` | what was tested and how; where each asset comes from |

## Licence

Apache 2.0. The pictures and models from Poly Haven are CC0. See `NOTICE` and `docs/licences.md`.
