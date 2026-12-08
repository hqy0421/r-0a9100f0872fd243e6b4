"""Original, deterministic drawings for the fictional collection."""

from math import cos, hypot, pi, sin


TAXA = {
    "reed": "澄针叶",
    "fan": "圆幕叶",
    "saw": "霜齿叶",
    "heart": "云肩叶",
    "direct": "贯脉叶",
    "nested": "续络叶",
}


LENGTH = 300.0
EDGE_STEPS = 48
PAIR_WIDTH = .30
PAIR_TEETH = .05
PAIR_SHOULDER = .06


def half_width(width, shoulder, t):
    return width * sin(pi * t) ** .83 * (1 + shoulder * (1 - 2 * t))


def outline_points(width, teeth, shoulder, phase=0.0):
    """The shared 96-point closed outline used by every synthetic specimen."""
    n = EDGE_STEPS
    outline = [[0.0, 0.0]]
    for side, indices in ((1, range(1, n)), (-1, range(n - 1, 0, -1))):
        for i in indices:
            t = i / n
            texture = 1 + teeth * cos(2 * pi * 10 * t + phase * side)
            outline.append([LENGTH * t, side * LENGTH * half_width(width, shoulder, t) * texture])
        if side == 1:
            outline.append([LENGTH, 0.0])
    return outline


def specimen(width, teeth, shoulder, branches, phase=0.0):
    """Create a 300-unit leaf with 48 samples per edge and optional vein strokes."""
    outline = outline_points(width, teeth, shoulder, phase)
    veins = []
    if branches is not None:
        veins.append({"kind": "midrib", "points": [[0, 0], [150, 0], [300, 0]]})
        for i in range(branches):
            t = .18 + .60 * (i + .5) / branches
            end = t + .048
            offset = LENGTH * half_width(width, shoulder, end) * .62 * (-1 if i % 2 else 1)
            veins.append({"kind": "branch", "points": [[LENGTH * t, 0], [LENGTH * end, offset]]})
    return {"outline": outline, "base": 0, "tip": EDGE_STEPS, "veins": veins}


def midrib():
    return {"kind": "midrib", "points": [[0.0, 0.0], [150.0, 0.0], [300.0, 0.0]]}


def direct_veins(count=8, width=PAIR_WIDTH):
    """Same branch count as :func:`nested_veins`: every branch joins the midrib."""
    veins = [midrib()]
    for i in range(count):
        t = .18 + .60 * (i + .5) / count
        end = t + .048
        offset = LENGTH * half_width(width, PAIR_SHOULDER, end) * .62 * (-1 if i % 2 else 1)
        veins.append({"kind": "branch",
                      "points": [[LENGTH * t, 0.0], [LENGTH * end, offset]]})
    return veins


def nested_veins(primary=4, secondary=1, width=PAIR_WIDTH, unclear_primary=None):
    """Four lateral veins on the midrib, each carrying branchlets on a lateral.

    Total ``branch`` strokes is ``primary + primary * secondary`` = 8, matching
    :func:`direct_veins` with eight direct branches.  Outline recipe is shared,
    so outline and raw stroke count do not separate the two taxa.

    ``unclear_primary`` names one primary whose first branchlet is drawn close
    to the lateral but deliberately short of a clear joint (used by the
    connection-unknown demonstration trial).
    """
    veins = [midrib()]
    for i in range(primary):
        t_root = .22 + .16 * i
        sign = 1.0 if i % 2 == 0 else -1.0
        t_end = t_root + .05
        reach = LENGTH * half_width(width, PAIR_SHOULDER, t_end) * .72
        root = (LENGTH * t_root, 0.0)
        end = (LENGTH * t_end, sign * reach)
        veins.append({"kind": "branch", "points": [list(root), list(end)]})
        for k in range(secondary):
            ratio = .55 + .15 * k
            attach = (root[0] + ratio * (end[0] - root[0]),
                      root[1] + ratio * (end[1] - root[1]))
            # Branchlet diverges clearly from the parent lateral toward the
            # margin and the tip, so non-root parts stay well apart.
            length = 46.0 + 6.0 * k
            tip = (attach[0] + length * 0.58, attach[1] + sign * length * 0.81)
            t_tip = min(.97, tip[0] / LENGTH)
            limit = LENGTH * half_width(width, PAIR_SHOULDER, t_tip) * .88
            if abs(tip[1]) > limit:
                tip = (tip[0], sign * limit)
            if i == unclear_primary and k == 0:
                # Draw this branchlet close to its parent but short of a clear
                # joint: shift its root along the parent normal by ~2.6% of
                # the axis length and leave the gap open.
                gap = .026 * LENGTH
                tangent_length = hypot(end[0] - root[0], end[1] - root[1])
                normal = (-(end[1] - root[1]) / tangent_length,
                          (end[0] - root[0]) / tangent_length)
                attach = (attach[0] + gap * normal[0], attach[1] + gap * normal[1])
            veins.append({"kind": "branch", "points": [list(attach), list(tip)]})
    return veins


def unknown_near_sketch():
    """Same-shape nested leaf where one branchlet-to-lateral joint is unclear.

    Three branchlets join their lateral veins clearly; the fourth is drawn
    nearby with a visible gap.  The topology layer must report that pair as
    ``连接未知`` and must not count it as a lateral attachment.
    """
    return {
        "outline": outline_points(PAIR_WIDTH - .002, PAIR_TEETH, PAIR_SHOULDER, .51),
        "base": 0, "tip": EDGE_STEPS,
        "veins": nested_veins(4, 1, width=PAIR_WIDTH - .002, unclear_primary=3),
    }


RECIPES = {
    "reed": (.105, .013, -.12, 3),
    "fan": (.333, .018, -.08, 6),
    "saw": (.29, .24, -.06, 10),
    "heart": (.43, .06, .87, 8),
}


def references():
    for taxon, (width, teeth, shoulder, branches) in RECIPES.items():
        for i, perturbation in enumerate((-.008, .008), 1):
            yield {
                "id": f"{taxon}-{i}", "taxon": taxon, "title": f"{TAXA[taxon]} · 参照 {i}",
                "sketch": specimen(width + perturbation, teeth, shoulder, branches, i * .13),
            }
    for taxon, builder in (("direct", direct_veins), ("nested", nested_veins)):
        for i, perturbation in enumerate((-.008, .008), 1):
            width = PAIR_WIDTH + perturbation
            yield {
                "id": f"{taxon}-{i}", "taxon": taxon, "title": f"{TAXA[taxon]} · 参照 {i}",
                "sketch": {
                    "outline": outline_points(width, PAIR_TEETH, PAIR_SHOULDER, i * .13),
                    "base": 0, "tip": EDGE_STEPS,
                    "veins": builder(width=width),
                },
            }


def trials():
    return [
        {"id": "needle", "title": "试片 A · 细长", "sketch": specimen(.108, .017, -.11, 3, .23)},
        {"id": "frost", "title": "试片 B · 密齿", "sketch": specimen(.29, .235, -.02, 10, .19)},
        {"id": "no-veins", "title": "试片 C · 无脉草图", "sketch": specimen(.434, .06, .84, None)},
        {"id": "outside", "title": "试片 D · 库外宽形", "sketch": specimen(.96, .06, -.11, 15)},
        {"id": "between", "title": "试片 E · 细宽之间", "sketch": specimen(.219, .015, -.1, None)},
        {"id": "fork-direct", "title": "试片 F · 同形 · 支线直连中脉",
         "sketch": {
             "outline": outline_points(PAIR_WIDTH + .004, PAIR_TEETH, PAIR_SHOULDER, .21),
             "base": 0, "tip": EDGE_STEPS,
             "veins": direct_veins(8, width=PAIR_WIDTH + .004),
         }},
        {"id": "fork-nested", "title": "试片 G · 同形 · 支线续接侧脉",
         "sketch": {
             "outline": outline_points(PAIR_WIDTH - .004, PAIR_TEETH, PAIR_SHOULDER, .37),
             "base": 0, "tip": EDGE_STEPS,
             "veins": nested_veins(4, 1, width=PAIR_WIDTH - .004),
         }},
        {"id": "fork-unknown", "title": "试片 H · 近线 · 接头待辨", "sketch": unknown_near_sketch()},
    ]
