# Sandbox test notes

Module `viam-labs:isaac-sim` 0.0.8, Isaac Sim 5.0.0 with CPU physics at 60 Hz, rendering at 15 Hz, `real_time` on. All on 2026-12-29.

## First load (an earlier build of the same house)

| Question | Result |
|---|---|
| Time from start to a ready world | 99 s, first boot of the machine |
| Real-time factor, cameras paused | 1.00; a step took 12.6 ms of the 66.7 ms available |
| Does the ground hold things | 8 of 8 cubes (6 cm) came to rest on it, two of them in trenches |
| Does the camera follow its mount | yes, after `set_prop_pose` |

## Stains

Stains were first laid over the surfaces as partly see-through pictures. The damp wall and the mould did not show at all, and a scorched joist showed as a flat black shape. One try with a renderer setting for partial transparency made no visible difference.
Now they are painted into the pictures of the wall, the ground and the wood. The build measures how much of each stain differs plainly from its surroundings and stops if that is too little.

## The scene as published

Run with the scripts of this repository on the exact archive below, loaded as a private package under another name. The machine config was otherwise the same as `machine.json`.

| File | SHA-256 |
|---|---|
| scene archive, 198,197,826 bytes | `fd74940fc264571ba18715aad11283cfb0ed081fa21335cdcf54891d7add6c65` |
| `truth/issues.json` | `86d212c272e2c363e3efa530a9fb96b09f9b03c94c7e236833346755da59a2ba` |
| `truth/space.npz` | `8105a24b824b840bf2a816cbbdc671278caf1ff09939f169ad5537135a1fc14c` |

- **Ready** and all 18 items (13 issues, 5 look-alikes) photographed 213 s after the start; 114 s in an earlier session.
- **Items:** photographed from about 0.5 to 1 m. Each could be seen and lay on its surface.
- **Tour:** 117 views, two reads each, in two sessions: 160 s and 134 s.
- **Speed:** 1.00 of real time during the second tour, with the camera read all the time.
- **Score of the tour's scan:** pass; 94 of 94 wall pieces, 4 of 4 corners, 100.0 % of open ground.
- **Depth against known surfaces.** Difference between scan points and the true surface, points within 6 cm of a wall or 10 cm of the ground:

| Surface | Points | Median | 5th to 95th percentile |
|---|---|---|---|
| West wall | 9,011 | 0.08 cm | -0.13 to 0.48 cm |
| East wall | 9,361 | 0.00 cm | -0.24 to 0.44 cm |
| South wall | 12,489 | 0.01 cm | -0.19 to 0.15 cm |
| North wall | 13,124 | -0.02 cm | -0.29 to 0.17 cm |
| Open ground | 363,758 | 0.16 cm | -0.25 to 0.98 cm |

- **The scan rule on spoiled copies of that scan:**

| Change | Result |
|---|---|
| none | pass |
| south-west corner removed | fail, names the corner |
| north-east corner removed | fail, names the corner |
| one wall piece removed | fail, names the piece |
| 4 % of the ground removed | pass (96 %) |
| 6 % of the ground removed | fail (94 %) |
| thinned to 10 cm | fail, with the warning that the scan is too thin |

The issue rule is tested in `tests/test_score.py`, without a simulator.

## Clean test

A Claude session that knew nothing about the project cloned this repository and followed `CLAUDE.md` on a new machine, with `machine.json` and the scene package it names. Nothing had to be repaired.

- **Ready** about 82 s after the start.
- **Tour:** 163 s at 1.00 of real time. The scan passes: 94 of 94 wall pieces, 4 of 4 corners, 100.0 % of open ground.
- **Found and corrected:** the inspection camera started 15 cm in front of a pier and showed only blank wall, and the example pose in the README lay inside that pier. Both are now in open space, with a test. `scripts/picture.py` was added for the first look.
- **Second run with those corrections,** same machine: first picture 92 s after the start, the start view and the README's example both clear, tour 161 s at 1.00 of real time, same score.

## Not tested

- How much memory the simulation uses.
- Whether moving the camera keeps the sandbox from stopping by itself when idle.
- Physics contacts other than small cubes on the ground.
