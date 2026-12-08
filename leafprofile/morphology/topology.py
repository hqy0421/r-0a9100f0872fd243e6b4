"""Canonical branching topology for vein sketches.

The comparison needs to know *what a branch joins*, not only how many branch
strokes were entered.  This module turns the raw stroke list into an order-
and segmentation-independent branching description.

Pipeline
--------
1. Geometry is evaluated in the base-to-tip normalized frame (axis length
   one), so scale, translation and rotation do not matter.
2. Every stroke pair is measured with polyline segment distances.  Contacts
   within :data:`JOIN_TOL` are *clear*; contacts in the next band up to
   :data:`NEAR_TOL` are *near* (two lines that come close without a joint).
3. Pieces of one traced vein are reconstructed into *logical-vein components*
   with a union-find: two clear contacts are segmentation seams when their
   stroke axes are collinear (``abs(dot) >= AXIS_COLLINEAR_COS``).  A real
   fork in the collection diverges by 20 degrees or more, so a parent and a
   branch are never merged by this step -- even when a split lands right next
   to the attachment.
4. Clear contacts between *different* logical components are aggregated by
   component pair.  Each such pair is one fork event; all fragment-level
   contacts of the same parent/child pair collapse into that one event.  The
   event is classified by the parent it touches (the labelled midrib /
   axis-best main vein => ``target="midrib"``, otherwise ``"lateral"``) and
   assigned to one of four axial bands from its axis-nearest contact.
5. Near contacts are likewise aggregated by component pair.  A component pair
   that already has a clear fork is the same confirmed joint seen through
   split fragments and produces no unknown.  Every remaining near pair is one
   ``unknown`` site: it is reported as ``连接未知`` and is never inserted into
   the junction graph, so proximity alone can never create a connection.

The flat :attr:`Topology.signature` feeds the weighted ``branching`` channel;
:attr:`Topology.wire` is the JSON-safe evidence document rendered by the desk
UI on top of the original drawing.
"""

from dataclasses import dataclass, replace
from math import hypot

from .geometry import Frame, crosses

JOIN_TOL = 0.012
"""Maximum normalized gap that counts as a clear joint (1.2% of axis length)."""

NEAR_TOL = 0.045
"""Outer band for two nearby lines without a clear joint."""

ENDPOINT_TOL = 0.016
"""A contact closer than this to a stroke end is treated as an endpoint."""

AXIS_COLLINEAR_COS = 0.978
"""Cosine of ~12 degrees: fragment axes of one traced vein stay collinear.

Pieces produced by splitting one straight trace are exactly collinear, while a
genuine fork in the collection's drawings diverges by 20 degrees or more.
"""

BAND_COUNT = 4


Point = tuple[float, float]


@dataclass(frozen=True)
class PairContact:
    i: int
    j: int
    distance: float
    point: Point
    point_i: Point
    point_j: Point


@dataclass(frozen=True)
class Topology:
    signature: tuple[float, ...]
    wire: dict
    logical_branches: tuple[tuple[Point, ...], ...] = ()
    """Normalized point sets of reconstructed non-main logical veins.

    Each tuple is the union of the normalized points of every stroke joined
    into one segmentation component, so descriptor math on these sets is
    invariant to how many pieces a logical vein was entered as.
    """


def _point_segment(p: Point, a: Point, b: Point) -> tuple[float, Point]:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-18:
        return hypot(p[0] - a[0], p[1] - a[1]), a
    ratio = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length_sq
    ratio = max(0.0, min(1.0, ratio))
    closest = (a[0] + ratio * dx, a[1] + ratio * dy)
    return hypot(p[0] - closest[0], p[1] - closest[1]), closest


def _point_polyline_distance(point: Point, polyline: tuple[Point, ...]) -> float:
    return min(_point_segment(point, polyline[k], polyline[k + 1])[0]
               for k in range(len(polyline) - 1))


def _intersection(a: Point, b: Point, c: Point, d: Point) -> Point:
    x1, y1 = a
    x2, y2 = b
    x3, y3 = c
    x4, y4 = d
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) > 1e-15:
        px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
        py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
        return px, py
    return ((a[0] + b[0] + c[0] + d[0]) / 4, (a[1] + b[1] + c[1] + d[1]) / 4)


def _segment_contact(a: Point, b: Point, c: Point, d: Point) -> tuple[float, Point, Point]:
    if crosses(a, b, c, d):
        point = _intersection(a, b, c, d)
        return 0.0, point, point
    candidates = (
        (*_point_segment(a, c, d), a),
        (*_point_segment(b, c, d), b),
        (*_point_segment(c, a, b), c),
        (*_point_segment(d, a, b), d),
    )
    distance, closest, endpoint = min(candidates, key=lambda row: row[0])
    if endpoint is a or endpoint is b:
        return distance, endpoint, closest
    return distance, closest, endpoint


def polyline_contact(left: tuple[Point, ...], right: tuple[Point, ...]) -> PairContact:
    """Best (minimum-distance) contact between two polylines."""
    best = None
    for i in range(len(left) - 1):
        for j in range(len(right) - 1):
            distance, p_left, p_right = _segment_contact(
                left[i], left[i + 1], right[j], right[j + 1])
            if best is None or distance < best[0]:
                midpoint = ((p_left[0] + p_right[0]) / 2, (p_left[1] + p_right[1]) / 2)
                best = (distance, midpoint, p_left, p_right)
    distance, point, point_i, point_j = best
    return PairContact(-1, -1, distance, point, point_i, point_j)


def _endpoint_distance(stroke: tuple[Point, ...], point: Point) -> float:
    return min(hypot(point[0] - stroke[0][0], point[1] - stroke[0][1]),
               hypot(point[0] - stroke[-1][0], point[1] - stroke[-1][1]))


def _stroke_axis(points: tuple[Point, ...]) -> Point:
    """Unoriented unit axis of a stroke (first point to last point)."""
    dx = points[-1][0] - points[0][0]
    dy = points[-1][1] - points[0][1]
    length = hypot(dx, dy) or 1.0
    return dx / length, dy / length


def _axes_collinear(left: tuple[Point, ...], right: tuple[Point, ...]) -> bool:
    ax, ay = _stroke_axis(left)
    bx, by = _stroke_axis(right)
    return abs(ax * bx + ay * by) >= AXIS_COLLINEAR_COS


def _anchor_contact(contacts: list[PairContact] | tuple[PairContact, ...]) -> PairContact:
    """Contact that best locates the joint: nearest the main axis, then tightest."""
    return min(contacts, key=lambda contact: (
        abs(contact.point[1]), contact.distance, contact.point[0]))


def signature_from_counts(fork_count, main_bands, lateral_bands, unknown_count, main_coverage):
    """Flat canonical vector consumed by the weighted channel distance."""
    return (
        float(fork_count),
        *(float(value) for value in main_bands),
        *(float(value) for value in lateral_bands),
        float(unknown_count),
        float(main_coverage),
    )


def analyze_topology(sketch) -> Topology:
    """Build the canonical branching description of a parsed :class:`Sketch`."""
    frame = Frame.of(sketch)
    normalized = tuple(
        tuple(frame.normalize(point) for point in stroke.points)
        for stroke in sketch.veins
    )
    count = len(normalized)

    clear: list[PairContact] = []
    near: list[PairContact] = []
    for i in range(count):
        for j in range(i + 1, count):
            contact = replace(polyline_contact(normalized[i], normalized[j]), i=i, j=j)
            if contact.distance <= JOIN_TOL:
                clear.append(contact)
            elif contact.distance <= NEAR_TOL:
                near.append(contact)

    main_indices = {i for i, stroke in enumerate(sketch.veins) if stroke.kind == "midrib"}
    if not main_indices and count:
        # No midrib was labelled: fall back to the vein best aligned with the
        # base-to-tip axis as the main vein.
        def axis_score(index):
            points = normalized[index]
            span = max(p[0] for p in points) - min(p[0] for p in points)
            error = sum(abs(p[1]) for p in points) / len(points)
            return span - 3.0 * error

        main_indices = {max(range(count), key=axis_score)}
    main_polylines = [normalized[i] for i in main_indices]

    # Reconstruct logical veins from collinear segmentation seams.  Only clear,
    # axis-collinear contacts merge fragments; divergent fork contacts never
    # enter this union.
    component = list(range(count))

    def find(value):
        while component[value] != value:
            component[value] = component[component[value]]
            value = component[value]
        return value

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            component[max(root_left, root_right)] = min(root_left, root_right)

    for contact in clear:
        if _axes_collinear(normalized[contact.i], normalized[contact.j]):
            union(contact.i, contact.j)

    roots = {find(i) for i in range(count)}
    main_root = next((find(i) for i in main_indices), None)
    branch_components = sum(1 for root in roots if root != main_root)
    main_coverage = 0.0
    if main_indices:
        main_points = [point for i in main_indices for point in normalized[i]]
        main_coverage = max(p[0] for p in main_points) - min(p[0] for p in main_points)

    # Reconstructed logical branches: all normalized points of the member
    # strokes of every non-main component.  Feeding these flat point sets to
    # the vein descriptor makes its count/spread identical for a whole trace
    # and for arbitrary split/reversed/shuffled re-entry.
    component_points: dict[int, list[Point]] = {}
    for index, points in enumerate(normalized):
        component_points.setdefault(find(index), []).extend(points)
    logical_branches = tuple(
        tuple(component_points[root])
        for root in sorted(
            (root for root in roots if root != main_root),
            key=lambda value: (min(p[0] for p in component_points[value]),
                               min(abs(p[1]) for p in component_points[value]),
                               value))
    )

    def root_key(left: PairContact) -> tuple[int, int]:
        root_i, root_j = find(left.i), find(left.j)
        return (min(root_i, root_j), max(root_i, root_j))

    # One fork event per pair of distinct logical veins with a clear contact.
    fork_groups: dict[tuple[int, int], list[PairContact]] = {}
    for contact in clear:
        key = root_key(contact)
        if key[0] == key[1]:
            continue  # fragments of the same reconstructed trace
        fork_groups.setdefault(key, []).append(contact)

    fork_events: list[dict] = []
    participating: set[int] = set()
    for key, contacts in fork_groups.items():
        anchor_contact = _anchor_contact(contacts)
        anchor = anchor_contact.point
        strokes = {index for contact in contacts for index in (contact.i, contact.j)}
        participating.update(strokes)
        on_main = (
            (main_root is not None and main_root in key)
            or bool(strokes & main_indices)
            or any(_point_polyline_distance(anchor, polyline) <= JOIN_TOL
                   for polyline in main_polylines)
        )
        target = "midrib" if on_main else "lateral"
        band = min(BAND_COUNT - 1, max(0, int(anchor[0] * BAND_COUNT)))
        fork_events.append({
            "key": key, "anchor": anchor, "target": target, "band": band,
            "strokes": frozenset(strokes), "contacts": contacts,
        })
    fork_events.sort(key=lambda event: (
        round(event["anchor"][0], 3), round(abs(event["anchor"][1]), 3)))

    main_bands = [0] * BAND_COUNT
    lateral_bands = [0] * BAND_COUNT
    for event in fork_events:
        if event["target"] == "midrib":
            main_bands[event["band"]] += 1
        else:
            lateral_bands[event["band"]] += 1

    # Unknown sites: near contacts between logical-vein pairs that have no
    # clear fork.  Pair-level aggregation makes one ambiguous joint remain one
    # unknown site no matter how many fragments the two lines were split into.
    fork_root_pairs = set(fork_groups)
    unknown_groups: dict[tuple[int, int], list[PairContact]] = {}
    for contact in near:
        key = root_key(contact)
        if key[0] == key[1] or key in fork_root_pairs:
            continue
        unknown_groups.setdefault(key, []).append(contact)

    unknown_events = [
        (min(contacts, key=lambda item: item.distance), contacts)
        for contacts in unknown_groups.values()
    ]
    unknown_events.sort(key=lambda item: item[0].distance)

    junctions_wire = []
    for index, event in enumerate(fork_events):
        anchor = event["anchor"]
        raw_point = frame.draw(anchor[0], anchor[1])
        if event["target"] == "midrib":
            label = f"清楚接头 · 支线接中脉（轴位 {round(anchor[0] * 100)}%）"
        else:
            label = f"清楚接头 · 支线接另一根侧脉（轴位 {round(anchor[0] * 100)}%）"
        junctions_wire.append({
            "id": f"j{index}",
            "status": "clear",
            "target": event["target"],
            "t": round(anchor[0], 6),
            "offset": round(anchor[1], 6),
            "point": [round(raw_point[0], 3), round(raw_point[1], 3)],
            "label": label,
            "strokes": sorted(event["strokes"]),
        })

    unknown_rows = []
    unknown_strokes: set[int] = set()
    for index, (representative, contacts) in enumerate(unknown_events):
        raw_point = frame.draw(representative.point[0], representative.point[1])
        raw_i = frame.draw(representative.point_i[0], representative.point_i[1])
        raw_j = frame.draw(representative.point_j[0], representative.point_j[1])
        unknown_strokes.update(
            index for contact in contacts for index in (contact.i, contact.j))
        unknown_rows.append({
            "id": f"u{index}",
            "status": "unknown",
            "gap": round(representative.distance, 6),
            "contact_count": len(contacts),
            "point": [round(raw_point[0], 3), round(raw_point[1], 3)],
            "from": [round(raw_i[0], 3), round(raw_i[1], 3)],
            "to": [round(raw_j[0], 3), round(raw_j[1], 3)],
            "strokes": [representative.i, representative.j],
            "label": "连接未知 · 两根靠近线没有清楚接头，未自动连接",
        })

    signature = signature_from_counts(
        len(fork_events), main_bands, lateral_bands,
        len(unknown_events), main_coverage)

    forks = [
        {"points": [[round(x, 3), round(y, 3)] for x, y in sketch.veins[index].points],
         "kind": sketch.veins[index].kind}
        for index in sorted(participating)
    ]
    unknown_overlays = [
        {"points": [[round(x, 3), round(y, 3)] for x, y in sketch.veins[index].points],
         "kind": sketch.veins[index].kind}
        for index in sorted(unknown_strokes)
    ]
    wire = {
        "observed": True,
        "branch_count": branch_components,
        "fork_count": len(fork_events),
        "logical_veins": len(roots),
        "main_attachments": sum(main_bands),
        "lateral_attachments": sum(lateral_bands),
        "unknown_count": len(unknown_events),
        "junctions": junctions_wire,
        "unknown_links": unknown_rows,
        "forks": forks,
        "unknown_strokes": unknown_overlays,
    }
    return Topology(signature=signature, wire=wire, logical_branches=logical_branches)
