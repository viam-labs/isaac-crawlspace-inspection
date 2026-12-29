# Crawlspace inspection: notes for a Claude session

This repository is a simulated crawlspace for the Viam simulation sandbox (`viam-labs:isaac-sim` module). It holds the scene, the machine config and
the scorer. It does not hold a program that does the inspection.

## The task

Scan the whole crawlspace and list its issues. `README.md` has the rules. In short: the scan passes when every half-metre piece of foundation wall
and all four corners are 80 % seen and 95 % of the open ground is covered; a missed corner fails it. Issues are found by kind and position within 0.6 m.
Frame: metres, origin in the middle of the house at ground level, x along the long side, z up.

`truth/` holds the answers and `scene/` places them. If you are asked to write an inspection program, do not read either into the program or use
them to choose where it looks; only the scorer may.

## Set it up in the sandbox

Use the Viam MCP tools if you have them; the Viam app's buttons do the same. Shell commands assume `python3` and the `viam` CLI, logged in.

1. **Check what else is running.** An organization may be limited in how many simulations run at once. `list_machines`, then `read_simulation` for any
   machine that was online recently. Do not stop a simulation you did not start.
2. **Create a machine** in the user's organization and location (ask which if it is not given). Note its machine id.
3. **Make a key for the scripts and set up Python.** The key's value is printed once; keep it out of the repository and out of your reports.

   ```sh
   viam machines api-key create --machine-id <machine id> --name scripts     # prints Key ID and Key Value
   export VIAM_API_KEY_ID=<key id> VIAM_API_KEY=<key value>
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
   ```

4. **Set the machine's config** to `machine.json`, whole:

   ```sh
   .venv/bin/python scripts/set_config.py --machine-id <machine id>
   ```

   It prints an `export VIAM_ADDRESS=...` line; run that line. The config downloads the scene by itself.
5. **Start the simulation** and wait. `read_simulation` goes from `provisioning` to `started`; the world is ready a few minutes later.
6. **Check the resources.** `read_machine_status` must list as ready: `sim-world`, `inspection-camera`, `north-west-camera`, `north-east-camera`,
   `south-west-camera`, `south-east-camera`. If `read_machine_logs` shows `StreamTerminatedError`, or resources stay unready after five minutes,
   stop the simulation and start it again.
7. **Look at one picture** from a corner camera:

   ```sh
   .venv/bin/python scripts/picture.py south-west-camera     # writes tour/south-west-camera.jpg
   ```

   It should show a dirt floor, grey block walls and piers, wooden joists above, pipes and ducts. The rooms are lit; deep shadows in the trenches and under the ducts are normal.
8. **Run the tour:** `.venv/bin/python scripts/tour.py`. Expect 117 views in two to three minutes. If it is cut off, run it again; it goes on where it stopped.
9. **Score it:**

   ```sh
   echo '{"findings": []}' > findings.json
   .venv/bin/python -m score.score --scan tour/scan.pcd --findings findings.json
   ```

   Expect `SCAN PASS`, 94 of 94 pieces, 4 of 4 corners, about 100 % of open ground, and 0 of 13 issues.
10. **Stop the simulation** when the work is done, and check with `read_simulation` that it stopped. It is billed by the minute.

## Things that will trip you up

- The logs show errors at every start that do no harm: Warp CUDA errors (`cuDeviceGetUuid`, error 36), `nvidia-smi` permission denied, GLFW and display messages, and `Hub failed to launch`.
- The corner cameras return one picture, named after the camera. `inspection-camera` returns two, `color` and `depth`.
- A picture that is one flat, blurred colour means the camera is inside something or right in front of it. Move the mount.
- The first picture after a camera move can be blurred while surfaces load. Read twice and keep the second.
- Depth comes in the `depth` image of `get_images`, in millimetres along the view. A point cloud from the camera is in the camera's own frame.
- Light colours in the config must be between 0 and 1.
- The renderer does not draw partly see-through surfaces reliably. That is why stains are painted into the wall, ground and wood pictures (`scene/marks.py`). Keep it so.
- Changing the size or parent of a camera needs the simulation stopped and started. Lights change while it runs.
- With the Viam Python SDK, import the component classes you will use before `RobotClient` connects.

## Working on the repository

- `.venv/bin/pip install -r requirements-build.txt && .venv/bin/python -m pytest tests` needs no simulator. Some tests are skipped until the scene is built.
- After `python -m scene.build`, run `python -m scene.views` again: a changed house needs new views.
- Do not loosen a limit in `scene/check.py` to get a build through; move or enlarge the item instead.
- Do not state a number that was not measured. Keep the README, this file and `docs/sandbox-test.md` in step.
- Do not commit API keys, machine addresses, organization ids other than the public asset organization in `machine.json`, or anything under `tour/`.
