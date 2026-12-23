"""One-shot interface adapters. Only the answer and arm enter parse().

No model, dataset or
geometry imports. The shared executor checks per-class anatomical support.
"""

import json
import re

from . import protocol


ARMS = ("J", "T", "D", "H", "G")
_GROUP = {op: group for group, ops in protocol.OPS.items() for op in ops}
_PARAMS = {
    "missing": ("fdi",),
    "unerupted": ("fdi",),
    "extract": ("fdi", "value"),
    "crowding": (),
    "ectopic": ("fdi", "value", "angle"),
    "open": ("value",),
    "reverse": ("value",),
    "deep": ("value",),
}
_CALL = re.compile(r"([a-zA-Z_][a-zA-Z_0-9]*)\s*\(([^()]*)\)")
_ARG = re.compile(
    r"([a-zA-Z_][a-zA-Z_0-9]*)\s*=\s*"
    r"(-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
)


def _dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _check_arm(arm):
    if arm not in ARMS:
        raise ValueError("arm")


def _jaw(fd):
    if type(fd) is not int or fd not in protocol.IDS:
        raise ValueError("FDI")
    return "upper" if fd < 30 else "lower"


def _delta(op):
    return "delta_deg" if op == "rot_deg" else "delta_mm"


def _grouped(fields):
    if not isinstance(fields, dict) or not fields:
        raise ValueError("operation")
    groups = {}
    for op, value in fields.items():
        if op not in _GROUP:
            raise ValueError("op")
        groups.setdefault(_GROUP[op], {})[op] = value
    return groups


def _records(rows, grouped):
    if not isinstance(rows, list):
        raise ValueError("teeth")
    root = {}
    for row in rows:
        if not isinstance(row, dict) or "fdi" not in row:
            raise ValueError("record")
        fd = row["fdi"]
        teeth = root.setdefault(_jaw(fd), {"teeth": {}})["teeth"]
        if str(fd) in teeth:
            raise ValueError("duplicate tooth")
        fields = {key: value for key, value in row.items() if key != "fdi"}
        teeth[str(fd)] = fields if grouped else _grouped(fields)
    return root


def _json_root(arm, raw):
    root = protocol.decode(raw)  # Reject repeated keys before any conversion.
    if not isinstance(root, dict) or not root:
        raise ValueError("root")
    if set(root) == {"clarify"} and root["clarify"] is True:
        raise ValueError("clarify")
    if "condition" in root:
        if len(root) != 1:
            raise ValueError("mixed/empty")
        return root
    if arm in ("J", "G"):
        if set(root) != {"teeth"}:
            raise ValueError("root")
        return _records(root["teeth"], arm == "G")
    for jaw, obj in root.items():
        if jaw not in ("upper", "lower") or not isinstance(obj, dict) or set(obj) != {"teeth"}:
            raise ValueError("jaw")
        teeth = obj["teeth"]
        if not isinstance(teeth, dict) or not teeth:
            raise ValueError("teeth")
        if arm == "H":
            obj["teeth"] = {fd: _grouped(fields) for fd, fields in teeth.items()}
    return root


def _call(line):
    """Parse literal named arguments only. Never interpret the line as code."""
    match = _CALL.fullmatch(line)
    if not match:
        raise ValueError("call")
    name, body = match.groups()
    args = {}
    if body.strip():
        for item in body.split(","):
            arg = _ARG.fullmatch(item.strip())
            if not arg:
                raise ValueError("argument")
            key, value = arg.groups()
            if key in args:
                raise ValueError("duplicate key")
            args[key] = protocol.decode(value)
    return name, args


def _calls_root(raw):
    by_tooth = {}
    condition = None
    for line in raw.splitlines():
        if not line.strip():
            continue
        name, args = _call(line.strip())
        if name == "clarify" and not args:
            raise ValueError("clarify")
        if name in _PARAMS:
            if condition is not None or by_tooth:
                raise ValueError("mixed/empty")
            condition = {"kind": name, **args}
            continue
        if name not in _GROUP:
            raise ValueError("op")
        if condition is not None:
            raise ValueError("mixed/empty")
        unit = _delta(name)
        if set(args) != {"fdi", unit}:
            raise ValueError("argument")
        fd = args["fdi"]
        _jaw(fd)
        row = by_tooth.setdefault(fd, {"fdi": fd})
        if name in row:
            raise ValueError("duplicate edit")
        row[name] = args[unit]
    if condition is not None:
        return {"condition": condition}
    return _records(list(by_tooth.values()), False)


def _check_condition(cond):
    if not isinstance(cond, dict) or not isinstance(cond.get("kind"), str):
        raise ValueError("condition")
    kind = cond["kind"]
    if kind not in _PARAMS:
        raise ValueError("kind")
    required = _PARAMS[kind]
    if not set(required).issubset(cond):
        raise ValueError("missing argument")
    for key in ("fdi", "value", "angle"):
        if key not in required and cond.get(key, 0) != 0:
            raise ValueError("irrelevant argument")
    if "fdi" in required:
        fd = cond["fdi"]
        _jaw(fd)
        if kind == "extract" and fd not in (14, 24):
            raise ValueError("unsupported FDI")
        if kind == "ectopic" and fd not in (13, 23):
            raise ValueError("unsupported FDI")


def parse(arm, raw):
    """Return Phase 2's five canonical fields, or raise ValueError."""
    _check_arm(arm)
    if not isinstance(raw, str):
        raise ValueError("text")
    try:
        root = _calls_root(raw) if arm == "T" else _json_root(arm, raw)
        if "condition" in root:
            _check_condition(root["condition"])
        # One validator for membership, FDI/jaw consistency, numeric types,
        # bounds, six-place rounding, ordering and irrelevant zero defaults.
        return protocol.parse(_dump(root))
    except (OverflowError, RecursionError) as exc:
        raise ValueError("numeric overflow or excessive nesting") from exc


def _format_call(name, args):
    return name + "(" + ", ".join(f"{k}={_dump(v)}" for k, v in args.items()) + ")"


def _render(arm, gold):
    kind = gold["condition"]
    if kind != "none":
        if kind not in _PARAMS:
            raise ValueError("kind")
        args = {key: gold[key] for key in _PARAMS[kind]}
        if arm == "T":
            return _format_call(kind, args)
        return _dump({"condition": {"kind": kind, **args}})

    rows = {}
    calls = []
    for edit in gold["edits"]:
        fd, op, value = edit["fdi"], edit["op"], edit["value"]
        _jaw(fd)
        if op not in _GROUP:
            raise ValueError("op")
        fields = rows.setdefault(fd, {})
        if op in fields:
            raise ValueError("duplicate edit")
        fields[op] = value
        if arm == "T":
            calls.append(_format_call(op, {"fdi": fd, _delta(op): value}))
    if arm == "T":
        return "\n".join(calls)
    records = []
    root = {}
    for fd, fields in rows.items():
        data = _grouped(fields) if arm in ("D", "G") else fields
        if arm in ("J", "G"):
            records.append({"fdi": fd, **data})
        else:
            root.setdefault(_jaw(fd), {"teeth": {}})["teeth"][str(fd)] = data
    return _dump({"teeth": records} if arm in ("J", "G") else root)


def encode(arm, gold):
    """Render a canonical reference and verify the full five-field round trip."""
    _check_arm(arm)
    canonical = protocol.canonical(gold)
    raw = _render(arm, canonical)
    if parse(arm, raw) != canonical:
        raise ValueError("lossy reference")
    return raw


_EXAMPLE = {
    "condition": "none",
    "fdi": 0,
    "value": 0,
    "angle": 0,
    "edits": [{"fdi": 11, "op": "md_width_mm", "value": 0.20}],
}
_INTRO = """你是独立的牙科指令编译器。本会话仅处理当前这一条合成牙科指令。禁止工具、联网、查看文件或其他会话。只输出答案，禁止解释或代码围栏。不做推断补值或自动补偿，不列未要求改动的对象。
初始为独立生成的上下颌恒牙列，无智齿。FDI 按患者自身左右，象限 1 右上、2 左上、3 左下、4 右下。各象限从中线起，1 中切牙、2 侧切牙、3 尖牙、4 和 5 第一和第二前磨牙、6 和 7 第一和第二磨牙。牙群指令须逐牙展开，排除指定例外。
普通编辑可同时涉及多牙、多属性和双颌，每个牙位的同一属性只能写一次。毫米增量绝对值不超过 4，旋转角度绝对值不超过 70 度。增加为正，减少为负。数值均按 JSON 数字书写，正数省略加号，不带引号或单位。
尺寸与形态可用 md_width_mm 近远中宽，bl_thick_mm 颊舌厚，crown_height_mm 冠高，buccal_prominence_mm 唇颊侧突度，occlusal_relief_mm 咬合面起伏。
局部部位可用 incisal_edge 切缘，cusp_tip 尖牙牙尖，buccal_cusp 前磨牙颊尖，lingual_cusp 前磨牙舌或腭尖，central_groove 中央沟，MB_cusp 近中颊尖，DB_cusp 远中颊尖，ML_cusp 近中舌或腭尖，DL_cusp 远中舌或腭尖，central_fossa 中央窝。向咬合或切缘方向抬高为正，沟窝加深为负。
位姿可用 rot_deg 长轴旋转（有符号角度），dx_mm 远中为正，dy_mm 唇颊向为正，dz_mm 向咬合面为正。
特殊状态只生成一种条件，不能与普通编辑混写。正常位置增量不能误作异位条件。fdi 为牙位整数，value 为有符号毫米数，绝对值不超过 20，angle 为有符号角度，绝对值不超过 70 度。相关参数必填，无关数值填 0 或省略。
八种条件为 missing 缺失、unerupted 未萌出（都填 fdi），extract 拔牙间隙（拔除牙 fdi 限 14 或 24，间隙 value），crowding 上前牙拥挤（无需参数），ectopic 异位（fdi 限 13 或 23，颊向位移 value 和旋转 angle），open 开颌（value 是负覆颌），reverse 反颌（value 是负覆盖），deep 深覆颌（value 是正覆颌）。"""
_LIST = "普通编辑的顶层 teeth 为记录数组，每颗目标牙一条记录，fdi 为牙位整数。"
_HIERARCHY = "普通编辑以 upper 和/或 lower 为顶层字段，各含一个 teeth 对象，以两位 FDI 字符串为牙位键。"
_FLAT = "每颗牙直接写所需的属性名和增量。"
_GROUPS = "每颗牙按 semantic_delta 尺寸与形态、part_deltas 局部部位、pose 位姿分组，组内写属性名和增量，只写所需的组和属性。"
_JSON_CONDITION = (
    '条件生成只写 {"condition":{"kind":"类型","fdi":牙位整数,"value":毫米数值,"angle":角度数值}}。'
    '信息确实不足输出 {"clarify":true}。'
)
_FUNCTIONS = """只回复文本函数调用，每行一次，可在同一轮提交任意多次普通编辑调用。每个属性名都是函数名，具名参数为 fdi 和 delta_mm，只有 rot_deg 用 delta_deg 代替 delta_mm。
条件生成只调用一次，以条件类型为函数名，按需在括号内写 fdi、value、angle 具名参数。所有参数用名称=数值，多个参数以英文逗号分隔，无参数时写空括号。信息确实不足输出 clarify()。"""


def prompt(arm, text):
    """Shared task, vocabulary and example. Vary only the wire syntax."""
    _check_arm(arm)
    if arm == "T":
        syntax = _FUNCTIONS
    else:
        layout = _LIST if arm in ("J", "G") else _HIERARCHY
        fields = _GROUPS if arm in ("D", "G") else _FLAT
        syntax = "只回复一行合法 JSON。" + layout + fields + "\n" + _JSON_CONDITION
    return "\n".join(
        (
            _INTRO,
            syntax,
            "示例指令为“上颌右中切牙近远中宽增加 0.20 mm，其他不变”。",
            "示例答案如下",
            encode(arm, _EXAMPLE),
            "本条指令如下",
            text,
        )
    )
