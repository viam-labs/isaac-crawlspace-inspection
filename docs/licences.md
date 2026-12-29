# Assets and their licences

The scene is not in the repository but in the archive that `machine.json` downloads. The licence pages below were checked on 2026-12-29.

| Asset | Where it comes from | Author | Licence | In the archive |
|---|---|---|---|---|
| House, services, ground, issues, look-alikes | written by `scene/` | this repository | Apache 2.0 | yes |
| Surface pictures (`tex/`): walls, ground, lumber, subfloor, pipes, ducts, cables, stains | drawn by `scene/`, some from the pictures below | this repository | Apache 2.0, from CC0 sources | yes |
| Framing lumber (`framing_pine`) | made from coated_pine by `scripts/make_lumber.py`: its grain in new colours, its relief unchanged | this repository | Apache 2.0, from a CC0 source | as part of the lumber picture |
| [brown_mud_dry](https://polyhaven.com/a/brown_mud_dry) | Poly Haven | Rob Tuytel | CC0 | yes |
| [concrete_wall_007](https://polyhaven.com/a/concrete_wall_007) | Poly Haven | Charlotte Baglioni, Dario Barresi, Rico Cilliers | CC0 | yes |
| [concrete_floor_02](https://polyhaven.com/a/concrete_floor_02) | Poly Haven | Rob Tuytel | CC0 | yes |
| [coated_pine](https://polyhaven.com/a/coated_pine) | Poly Haven | Charlotte Baglioni, Rico Cilliers | CC0 | yes |
| [plywood](https://polyhaven.com/a/plywood) | Poly Haven | Rob Tuytel | CC0 | yes |
| [dirt](https://polyhaven.com/a/dirt) | Poly Haven | Charlotte Baglioni | CC0 | yes |
| [dirt_floor](https://polyhaven.com/a/dirt_floor) | Poly Haven | eye-candy.xyz | CC0 | yes |
| [gravelly_sand](https://polyhaven.com/a/gravelly_sand) | Poly Haven | Dario Barresi | CC0 | yes |
| [street_rat](https://polyhaven.com/a/street_rat), model | Poly Haven | Sean Buckley | CC0 | yes |
| [garden_hose_wall_mounted_01](https://polyhaven.com/a/garden_hose_wall_mounted_01), model without its bracket | Poly Haven | Kuutti Siitonen | CC0 | yes |
| OmniPBR material | named in the scene files; supplied by the Isaac Sim installation that renders them | NVIDIA | NVIDIA | no (reference by name only) |

The build gives pictures neutral names (`scene/issues.py`, `neutral`) and takes out what cameras and programs wrote into them, so a file in the archive does not carry the name in this table. Every picture in it comes from a row above.

## Files needed to build the scene

Put them under `assets/source/`. Textures at 2k, models at 1k:

- `textures/<name>_diff.jpg` for every texture above, and `textures/<name>_nor_gl.jpg` for brown_mud_dry, coated_pine, concrete_floor_02, concrete_wall_007 and plywood
- `models/street_rat/street_rat_1k.usdc` and `models/garden_hose_wall_mounted_01/garden_hose_wall_mounted_01_1k.usdc`, each with its `textures/` folder

Then run `python scripts/make_lumber.py assets/source/textures` once; it adds the two `framing_pine` pictures.
