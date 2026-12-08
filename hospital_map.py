import math

LOCATIONS = {
    "Main Entrance": (0, 0), "Reception": (2, 0), "Emergency": (2, 4),
    "Triage": (4, 4), "Laboratory": (6, 0), "Radiology": (6, 3),
    "Pharmacy": (4, 0), "Cardiology Ward": (8, 3), "Surgery": (8, 0),
}

CORRIDORS = [
    ("Main Entrance", "Reception"), ("Reception", "Emergency"),
    ("Reception", "Pharmacy"), ("Emergency", "Triage"),
    ("Triage", "Radiology"), ("Pharmacy", "Laboratory"),
    ("Laboratory", "Radiology"), ("Laboratory", "Surgery"),
    ("Radiology", "Cardiology Ward"), ("Surgery", "Cardiology Ward"),
]

SERVICES = {
    "Emergency Department": "Emergency", "Laboratory": "Laboratory",
    "Radiology": "Radiology", "Pharmacy": "Pharmacy",
    "Cardiology": "Cardiology Ward", "Surgery": "Surgery",
}

def distance(a, b):
    (x1, y1), (x2, y2) = LOCATIONS[a], LOCATIONS[b]
    return math.hypot(x2 - x1, y2 - y1)

def build_graph(blocked=None):
    blocked = set() if blocked is None else {frozenset(b) for b in blocked}
    graph = {n: {} for n in LOCATIONS}
    for a, b in CORRIDORS:
        if frozenset((a, b)) in blocked:
            continue
        d = distance(a, b)
        graph[a][b] = d
        graph[b][a] = d
    return graph
