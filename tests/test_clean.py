"""Nothing in the repository or the scene names a real product or a person's folder, or gives the answers away."""
import ast
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
PRINTS = {"DRAIN 3 IN", "DUCT WRAP", "FLEX DUCT", "WATER 3/4", "INDOOR CABLE 12-2", "INDOOR CABLE 14-2", "LOT 247  DRY", "LOT 113  DRY", "LOT 86", "TREATED", "SUBFLOOR  23/32  THIS SIDE DOWN"}  # every text drawn on a surface: made up
FILES = [p for p in ROOT.rglob("*") if p.is_file() and p.suffix in (".py", ".md", ".yaml", ".json", ".txt", ".usda") and not {".git", ".venv", ".scratch", "source"} & set(p.relative_to(ROOT).parts) and p.name != "test_clean.py"]


def test_only_approved_prints():
    found = set()
    for f in ("scene/bake.py", "scene/looks.py", "scene/issues.py"):
        found |= {n.value for n in ast.walk(ast.parse((ROOT / f).read_text())) if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.fullmatch(r"[A-Z][A-Z0-9 ./#-]{5,}", n.value)}
    assert found - {"LINEAR"} == PRINTS


@pytest.mark.parametrize("f", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_private_paths_or_leftovers(f):
    t = f.read_text(errors="replace"); assert not re.search(r"/home/|/opt/|CRAWL_|api_key\W+\w{16}|-----BEGIN", t, re.I)


SCENE = ROOT / "build/scene"


@pytest.mark.skipif(not (SCENE / "stage.usda").exists(), reason="the scene is not built")
def test_the_scene_is_whole_and_gives_nothing_away():
    from pxr import Sdf, Usd, UsdLux, UsdUtils

    st = Usd.Stage.Open(str(SCENE / "stage.usda")); assert st.GetDefaultPrim().GetPath() == "/World"; words = re.compile(r"rat|snake|nest|scorch|puddle|leak|damp|crack|split|rot(?!ate)|mud|mould|hose|glove|knot|issue|hazard|animal|fur", re.I)
    assert not [p for p in st.Traverse() if p.HasAPI(UsdLux.LightAPI)]; bad = [str(p.GetPath()) for p in st.Traverse() if str(p.GetPath()).startswith("/World/Details") and words.search(str(p.GetPath()))]; assert not bad
    used = set()
    for n in ("house.usdc", "details.usdc"):
        UsdUtils.ModifyAssetPaths(Sdf.Layer.FindOrOpen(str(SCENE / n)), lambda p: used.add(p) or p)
    pics = {p for p in used if p and not p.endswith(".mdl")}; assert {p for p in used if p.endswith(".mdl")} == {"OmniPBR.mdl"}; assert all(p.startswith("./tex/") and (SCENE / p).exists() for p in pics); assert {Path(p).name for p in pics} == {p.name for p in (SCENE / "tex").iterdir()}
    glowing = [p for p in st.Traverse() for a in p.GetAttributes() if "emissi" in a.GetName()]; assert not glowing


@pytest.mark.skipif(not (SCENE / "stage.usda").exists(), reason="the scene is not built")
def test_nothing_depends_on_partly_see_through_pictures():
    """The renderer drops them without a word: a stain drawn that way is not there."""
    import cv2
    from pxr import Usd

    st = Usd.Stage.Open(str(SCENE / "stage.usda")); masks = {a.Get().path for p in st.Traverse() for a in p.GetAttributes() if a.GetName() == "inputs:opacity_texture"}
    for m in masks:
        assert set(np.unique(cv2.imread(str(SCENE / m), 0))) <= {0, 255}, m
    assert not [a for p in st.Traverse() if str(p.GetPath()).startswith("/World/Details") for a in p.GetAttributes() if "opacity" in a.GetName()]
