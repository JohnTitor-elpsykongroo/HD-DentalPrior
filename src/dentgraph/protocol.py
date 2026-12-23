"""Strict single-turn edit schema used in Phase 2. No filesystem or model access."""

import json, math, hashlib


def decode(text):
    def obj(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate key")
        return dict(pairs)

    return json.loads(text, object_pairs_hook=obj)


def parse(text):
    raw = decode(text)
    if not isinstance(raw, dict) or not raw or not set(raw) <= {"upper", "lower", "condition"}:
        raise ValueError("root")
    edits = []
    cond = raw.get("condition", {})
    if not isinstance(cond, dict) or set(cond) - {"kind", "fdi", "value", "angle"}:
        raise ValueError("condition")
    c = cond.get("kind", "none")
    if c not in ["none", "missing", "unerupted", "extract", "crowding", "ectopic", "open", "reverse", "deep"]:
        raise ValueError("kind")

    def number(v, bound=20):
        if type(v) not in [float, int] or not math.isfinite(v) or abs(v) > bound:
            raise ValueError("number")
        return round(v, 6)

    fd = cond.get("fdi", 0)
    if type(fd) != int or (fd and fd not in IDS):
        raise ValueError("FDI")
    for jaw in ["upper", "lower"]:
        if jaw not in raw:
            continue
        if type(raw[jaw]) != dict or set(raw[jaw]) != {"teeth"} or not isinstance(raw[jaw]["teeth"], dict):
            raise ValueError("jaw")
        for i, sets in raw[jaw]["teeth"].items():
            if (
                not i.isascii()
                or not i.isdecimal()
                or len(i) != 2
                or int(i) not in IDS
                or (int(i) < 30) != (jaw == "upper")
            ):
                raise ValueError("tooth")
            if not isinstance(sets, dict) or not sets:
                raise ValueError("operation")
            for k, d in sets.items():
                if k not in OPS or not isinstance(d, dict) or not d:
                    raise ValueError("attribute group")
                for name, v in d.items():
                    if name not in OPS[k]:
                        raise ValueError("op")
                    edits.append(dict(fdi=int(i), op=name, value=number(v, 70 if name == "rot_deg" else 4)))
    if bool(edits) != (c == "none"):
        raise ValueError("mixed/empty")
    return dict(
        condition=c,
        fdi=fd,
        value=number(cond.get("value", 0)),
        angle=number(cond.get("angle", 0), 70),
        edits=sorted(edits, key=lambda e: (e["fdi"], e["op"])),
    )


def canonical(x):
    return {**x, "edits": sorted(x["edits"], key=lambda e: (e["fdi"], e["op"]))}


def atoms(p):
    if not p:
        return set()
    if p["condition"] != "none":
        return {tuple(p[k] for k in ("condition", "fdi", "value", "angle"))}
    return {(r["fdi"], r["op"], r["value"]) for r in p["edits"]}


def key(p):
    return hashlib.sha256(json.dumps(canonical(p), sort_keys=True).encode()).hexdigest()


IDS = [10 * a + i for a in [1, 2, 3, 4] for i in range(1, 8)]
OPS = {
    "semantic_delta": [
        "md_width_mm",
        "bl_thick_mm",
        "crown_height_mm",
        "buccal_prominence_mm",
        "occlusal_relief_mm",
    ],
    "part_deltas": [
        "incisal_edge",
        "cusp_tip",
        "buccal_cusp",
        "lingual_cusp",
        "central_groove",
        "MB_cusp",
        "DB_cusp",
        "ML_cusp",
        "DL_cusp",
        "central_fossa",
    ],
    "pose": ["rot_deg", "dx_mm", "dy_mm", "dz_mm"],
}
