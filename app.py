import heapq
import math
import time
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(
    page_title="Smart Hospital Emergency Navigation System",
    page_icon="🏥",
    layout="wide",
)

# ---------- LOOK & FEEL ----------
st.markdown("""
<style>
.block-container { padding-top: 1.2rem; }
.hero {
    background: linear-gradient(90deg, #0f766e 0%, #0e7490 60%, #1d4ed8 100%);
    padding: 22px 28px; border-radius: 12px; color: white; margin-bottom: 18px;
}
.hero h1 { color: white; margin: 0; font-size: 28px; font-weight: 700; }
.hero p { color: #d1fae5; margin: 6px 0 0 0; font-size: 14px; }
div[data-testid="stMetric"] {
    background: #ffffff; border: 1px solid #e2e8f0; border-left: 5px solid #0f766e;
    padding: 12px 16px; border-radius: 10px; box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
div[data-testid="stMetric"] label { color: #475569; }
.step-card {
    background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 8px;
    padding: 8px 12px; margin-bottom: 6px; color: #134e4a; font-size: 14px;
}
.legend { font-size: 13px; color: #475569; }
section[data-testid="stSidebar"] { background-color: #f0fdfa; }
</style>
""", unsafe_allow_html=True)

# ---------- 1. HOSPITAL MAP (graph) ----------
ROOMS = {
    "Main Entrance": (14, 16), "Reception & Triage": (38, 16),
    "Emergency Ward": (62, 16), "Ambulance Bay": (86, 16),
    "Pharmacy": (14, 48), "Hub A": (38, 48),
    "Radiology": (62, 48), "ICU": (86, 48),
    "Pathology Lab": (14, 80), "Hub B": (38, 80),
    "Cardiology": (62, 80), "Operation Theater": (86, 80),
}

ICONS = {
    "Main Entrance": "🚪", "Reception & Triage": "📋", "Emergency Ward": "🚨",
    "Ambulance Bay": "🚑", "Pharmacy": "💊", "Hub A": "🧭", "Radiology": "🩻",
    "ICU": "💓", "Pathology Lab": "🔬", "Hub B": "🧭", "Cardiology": "❤️",
    "Operation Theater": "🏥",
}

# Cost of each corridor = straight-line distance between its two rooms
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

    # hospital floor background
    fig.add_shape(type="rect", x0=2, y0=2, x1=98, y1=96, layer="below",
                  line=dict(color="#99f6e4", width=2), fillcolor="#f8fafc")

    # corridors
    for u, v in EDGES:
        (x0, y0), (x1, y1) = ROOMS[u], ROOMS[v]
        is_blocked = frozenset((u, v)) in blocked
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="none", showlegend=False,
            line=dict(color="#ef4444" if is_blocked else "#cbd5e1",
                      width=4 if is_blocked else 9,
                      dash="dot" if is_blocked else "solid")))
        if is_blocked:
            fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text="❌",
                               showarrow=False, font=dict(size=15), bgcolor="white")

    # route
    if path and len(path) > 1:
        fig.add_trace(go.Scatter(
            x=[ROOMS[n][0] for n in path], y=[ROOMS[n][1] for n in path],
            mode="lines", hoverinfo="none", showlegend=False,
            line=dict(color="#10b981", width=8)))

    def color(n):
        if n == start: return "#2563eb"
        if n == goal: return "#dc2626"
        if path and n in path: return "#10b981"
        if n in explored: return "#f59e0b"
        return "#94a3b8"

    names = list(ROOMS)
    fig.add_trace(go.Scatter(
        x=[ROOMS[n][0] for n in names], y=[ROOMS[n][1] for n in names],
        mode="markers", hoverinfo="text", showlegend=False,
        hovertext=names,
        marker=dict(size=44, color=[color(n) for n in names],
                    line=dict(width=3, color="white"))))

    # icons inside nodes + names below
    for n in names:
        x, y = ROOMS[n]
        fig.add_annotation(x=x, y=y, text=ICONS[n], showarrow=False, font=dict(size=20))
        fig.add_annotation(x=x, y=y + 8, text=f"<b>{n}</b>", showarrow=False,
                           font=dict(size=11, color="#0f172a"))

    fig.update_layout(
        height=500, margin=dict(l=0, r=0, t=5, b=0),
        paper_bgcolor="white", plot_bgcolor="white",
        xaxis=dict(visible=False, range=[0, 100]),
        yaxis=dict(visible=False, range=[100, 0]))
    return fig


# ---------- 4. HEADER & SIDEBAR ----------
st.markdown("""
<div class="hero">
  <h1>🏥 Smart Hospital Emergency Navigation System</h1>
  <p>Goal-based intelligent agent using A* search &nbsp;|&nbsp;
     Navigation support only - no medical diagnosis</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("🧭 Navigation Setup")
    start = st.selectbox("Where are you now?", list(ROOMS))
    service = st.selectbox("What service do you need?", list(SERVICES), index=1)
    corridor_labels = {f"{u} ↔ {v}": (u, v) for u, v in EDGES}
    chosen = st.multiselect("Blocked corridors (for testing)", list(corridor_labels))
    st.divider()
    st.caption("**Project Team**")
    st.caption("Afrah Rasool (2510124)")
    st.caption("Mahpara (2510136)")
    st.caption("Introduction to Artificial Intelligence")

# ---------- 5. AGENT: Perceive -> Interpret -> Plan -> Act ----------
# Perceive + Interpret: read input, map the service to a goal room
goal = SERVICES[service]
# Update: blocked corridors are removed from the graph
blocked = {frozenset(corridor_labels[c]) for c in chosen}

# Plan: A* (main agent) and Dijkstra (comparison)
t0 = time.perf_counter()
path, cost, a_explored = search(start, goal, blocked, use_heuristic=True)
ms = (time.perf_counter() - t0) * 1000
d_path, d_cost, d_explored = search(start, goal, blocked, use_heuristic=False)

# Act: show result
k1, k2, k3, k4 = st.columns(4)
k1.metric("Destination", f"{ICONS[goal]} {goal}")
k2.metric("Distance", f"{cost:.1f} units" if path else "Blocked")
k3.metric("Segments", len(path) - 1 if path else "-")
k4.metric("Response time", f"{ms:.2f} ms")

st.write("")
map_col, info_col = st.columns([2, 1], gap="large")

with map_col:
    st.subheader("🗺️ Hospital Floor Plan")
    st.plotly_chart(draw_map(start, goal, path, a_explored, blocked),
                    use_container_width=True)
    st.markdown(
        "<div class='legend'>🟦 Start &nbsp;|&nbsp; 🟥 Destination &nbsp;|&nbsp; "
        "🟩 Route &nbsp;|&nbsp; 🟧 Rooms checked &nbsp;|&nbsp; ❌ Blocked corridor</div>",
        unsafe_allow_html=True)

with info_col:
    st.subheader("📍 Directions")
    if path is None:
        st.error("No route found. Please unblock a corridor.")
    elif start == goal:
        st.success("You are already at your destination.")
    else:
        for i, (a, b) in enumerate(zip(path, path[1:]), 1):
            st.markdown(
                f"<div class='step-card'><b>Step {i}:</b> {a} → {b} "
                f"({dist(a, b):.0f} units)</div>", unsafe_allow_html=True)
        st.success(f"You will reach {goal} in {len(path) - 1} segments.")

        # Evaluation checks (from the proposal)
        valid = path[-1] == goal and all(
            b in list(neighbors(a, blocked)) for a, b in zip(path, path[1:]))
        optimal = abs(cost - d_cost) < 1e-9

        st.subheader("✅ Evaluation")
        st.write(f"Route valid: {'✅' if valid else '❌'}")
        st.write(f"A* cost = Dijkstra cost (optimal): {'✅' if optimal else '❌'}")

        st.subheader("⚖️ A* vs Dijkstra")
        st.table({
            "Algorithm": ["A*", "Dijkstra"],
            "Cost": [round(cost, 1), round(d_cost, 1)],
            "Rooms explored": [len(a_explored), len(d_explored)],
        })
