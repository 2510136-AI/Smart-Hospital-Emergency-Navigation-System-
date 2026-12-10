import heapq
import math
import time
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="MedNav AI", page_icon="🏥", layout="wide")

# ---------- 1. HOSPITAL MAP (graph) ----------
# Room -> (x, y) position on the floor plan
ROOMS = {
    "Main Entrance": (14, 16), "Reception & Triage": (38, 16),
    "Emergency Ward": (62, 16), "Ambulance Bay": (86, 16),
    "Pharmacy": (14, 48), "Hub A": (38, 48),
    "Radiology": (62, 48), "ICU": (86, 48),
    "Pathology Lab": (14, 80), "Hub B": (38, 80),
    "Cardiology": (62, 80), "Operation Theater": (86, 80),
}

# Corridors. Cost of each corridor = straight-line distance between its rooms.
EDGES = [
    ("Main Entrance", "Reception & Triage"), ("Reception & Triage", "Emergency Ward"),
    ("Emergency Ward", "Ambulance Bay"),
    ("Pharmacy", "Hub A"), ("Hub A", "Radiology"), ("Radiology", "ICU"),
    ("Pathology Lab", "Hub B"), ("Hub B", "Cardiology"), ("Cardiology", "Operation Theater"),
    ("Main Entrance", "Pharmacy"), ("Reception & Triage", "Hub A"),
    ("Emergency Ward", "Radiology"), ("Ambulance Bay", "ICU"),
    ("Pharmacy", "Pathology Lab"), ("Hub A", "Hub B"),
    ("Radiology", "Cardiology"), ("ICU", "Operation Theater"),
]

# Requested service -> destination room
SERVICES = {
    "General Help / Registration": "Reception & Triage",
    "Emergency / Trauma": "Emergency Ward",
    "Pharmacy": "Pharmacy",
    "X-Ray / Radiology": "Radiology",
    "Blood Test / Lab": "Pathology Lab",
    "Intensive Care (ICU)": "ICU",
    "Surgery (OT)": "Operation Theater",
    "Heart / Cardiology": "Cardiology",
    "Ambulance Exit": "Ambulance Bay",
}


def dist(a, b):
    (x1, y1), (x2, y2) = ROOMS[a], ROOMS[b]
    return math.hypot(x2 - x1, y2 - y1)


def neighbors(node, blocked):
    for u, v in EDGES:
        if frozenset((u, v)) in blocked:
            continue
        if u == node:
            yield v
        elif v == node:
            yield u


# ---------- 2. SEARCH (A* and Dijkstra in one function) ----------
def search(start, goal, blocked, use_heuristic=True):
    """use_heuristic=True -> A*, False -> Dijkstra (heuristic is 0)."""
    h = (lambda n: dist(n, goal)) if use_heuristic else (lambda n: 0)
    pq = [(h(start), 0, start)]
    best = {start: 0}
    parent = {}
    explored = []
    while pq:
        f, g, node = heapq.heappop(pq)
        if node in explored:
            continue
        explored.append(node)
        if node == goal:
            path = [node]
            while node in parent:
                node = parent[node]
                path.append(node)
            return path[::-1], g, explored
        for nxt in neighbors(node, blocked):
            new_g = g + dist(node, nxt)
            if new_g < best.get(nxt, float("inf")):
                best[nxt] = new_g
                parent[nxt] = node
                heapq.heappush(pq, (new_g + h(nxt), new_g, nxt))
    return None, float("inf"), explored


# ---------- 3. MAP DRAWING ----------
def draw_map(start, goal, path, explored, blocked):
    fig = go.Figure()
    for u, v in EDGES:
        (x0, y0), (x1, y1) = ROOMS[u], ROOMS[v]
        is_blocked = frozenset((u, v)) in blocked
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="none", showlegend=False,
            line=dict(color="red" if is_blocked else "#cbd5e1",
                      width=4, dash="dot" if is_blocked else "solid")))
    if path and len(path) > 1:
        fig.add_trace(go.Scatter(
            x=[ROOMS[n][0] for n in path], y=[ROOMS[n][1] for n in path],
            mode="lines", hoverinfo="none", showlegend=False,
            line=dict(color="#10b981", width=8)))

    def color(n):
        if n == start: return "#2563eb"      # blue
        if n == goal: return "#dc2626"       # red
        if path and n in path: return "#10b981"  # green
        if n in explored: return "#f59e0b"   # amber
        return "#94a3b8"                     # grey

    fig.add_trace(go.Scatter(
        x=[p[0] for p in ROOMS.values()], y=[p[1] for p in ROOMS.values()],
        mode="markers+text", text=list(ROOMS), textposition="bottom center",
        marker=dict(size=28, color=[color(n) for n in ROOMS],
                    line=dict(width=2, color="white")),
        hoverinfo="text", showlegend=False))
    fig.update_layout(
        height=480, margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(visible=False, range=[0, 100]),
        yaxis=dict(visible=False, range=[100, 0]))
    return fig


# ---------- 4. USER INTERFACE ----------
st.title("🏥 MedNav AI - Smart Hospital Navigation")
st.caption("Goal-based agent using A* search. Navigation support only - no medical diagnosis.")

with st.sidebar:
    st.header("Input")
    start = st.selectbox("Where are you now?", list(ROOMS))
    service = st.selectbox("What do you need?", list(SERVICES))
    corridor_labels = {f"{u} ↔ {v}": (u, v) for u, v in EDGES}
    chosen = st.multiselect("Blocked corridors (for testing)", list(corridor_labels))
    st.caption("Team: Afrah Rasool (2510124) & Mahpara (2510136)")

# ---------- 5. AGENT: Perceive -> Interpret -> Plan -> Act ----------
# Perceive + Interpret: read input, map service to goal room
goal = SERVICES[service]
blocked = {frozenset(corridor_labels[c]) for c in chosen}   # Update: blocked corridors

# Plan: A* (main) and Dijkstra (comparison)
t0 = time.perf_counter()
path, cost, a_explored = search(start, goal, blocked, use_heuristic=True)
ms = (time.perf_counter() - t0) * 1000
d_path, d_cost, d_explored = search(start, goal, blocked, use_heuristic=False)

# Act: show result
map_col, info_col = st.columns([2, 1], gap="large")

with map_col:
    st.plotly_chart(draw_map(start, goal, path, a_explored, blocked))
    st.caption("🟦 Start | 🟥 Destination | 🟩 Route | 🟧 Rooms checked | Red dotted = blocked")

with info_col:
    if path is None:
        st.error("No route found. Please unblock a corridor.")
    elif start == goal:
        st.success("You are already at your destination.")
    else:
        st.success(f"Route found: {cost:.1f} units, {len(path) - 1} segments")
        st.subheader("Directions")
        for i, (a, b) in enumerate(zip(path, path[1:]), 1):
            st.write(f"{i}. {a} → {b} ({dist(a, b):.0f} units)")

        # Evaluation checks (from the proposal)
        valid = path[-1] == goal and all(b in list(neighbors(a, blocked)) for a, b in zip(path, path[1:]))
        optimal = abs(cost - d_cost) < 1e-9
        st.write(f"Route valid: {'✅' if valid else '❌'}")
        st.write(f"A* cost equals Dijkstra cost (optimal): {'✅' if optimal else '❌'}")
        st.write(f"Response time: {ms:.3f} ms")

        st.subheader("A* vs Dijkstra")
        st.table({
            "Algorithm": ["A*", "Dijkstra"],
            "Cost": [round(cost, 1), round(d_cost, 1)],
            "Rooms explored": [len(a_explored), len(d_explored)],
        })
