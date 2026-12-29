"""Every kind of part the house is made of. A build stops on a kind that is missing here."""
GROUPS = {"block wall": ("cmu", "stem_wall_core"), "sill and rim": ("sill_plate", "rim_joist", "termite_shield"), "joists": ("joist", "blocking"), "girder": ("girder",), "piers": ("pier_core", "pier_pad", "shim"),
          "subfloor": ("subfloor",), "pipes, ducts, cable": ("drain", "duct", "flex_duct", "pex", "cable", "duct_strap", "drain_hub", "water_pipe", "valve", "pipe_foam", "duct_collar", "duct_boot", "condensate", "junction_box", "lamp_holder"),
          "clutter": ("offcut", "loose_block", "rock", "chip")}
OTHER = ("footing", "anchor_washer", "anchor_bolt", "siding", "house_top", "door_frame", "door_threshold", "door_panel", "vent_louver", "insulation", "hanger", "lv_cable", "bulb", "box_cover")


def check(kinds):
    known = {k for g in GROUPS.values() for k in g} | set(OTHER); bad = sorted(set(kinds) - known)
    if bad:
        raise ValueError(f"part kinds without a label: {bad}")
