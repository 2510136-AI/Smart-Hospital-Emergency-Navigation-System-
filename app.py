import streamlit as st
import heapq
import math
import time
import plotly.graph_objects as go
import pandas as pd

# --- 1. PAGE SETUP & CLEAN MEDICAL THEME ---
st.set_page_config(
    page_title="MedNav AI | Hospital Emergency Navigation",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    /* Clean Modern Typography & Spacing */
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    
    /* Sleek KPI Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 14px 18px;
        border-radius: 10px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    
    /* Clean Log Feed */
    .log-panel {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px;
        height: 270px;
        overflow-y: auto;
        font-family: 'Segoe UI', sans-serif;
        font-size: 13px;
        line-height: 1.7;
    }
    .badge-visit { background: #fef3c7; color: #92400e; padding: 2px 6px; border-radius: 4px; font-weight: 600; }
    .badge-reject { background: #fee2e2; color: #991b1b; padding: 2px 6px; border-radius: 4px; font-weight: 600; }
    .badge-goal { background: #dcfce7; color: #166534; padding: 2px 6px; border-radius: 4px; font-weight: 600; }
    .badge-move { background: #e0f2fe; color: #075985; padding: 2px 6px; border-radius: 4px; font-weight: 600; }
    </style>
""", unsafe_allow_html=True)

# --- 2. CLEAN ORTHOGONAL HOSPITAL GRID (3x4 Spacious Layout) ---
ROOMS = {
    "Main Entrance":        {"pos": (14, 16), "icon": "🚪", "label": "Entrance"},
    "Reception & Triage":   {"pos": (38, 16), "icon": "📋", "label": "Reception"},
    "Emergency Ward (ER)":  {"pos": (62, 16), "icon": "🚨", "label": "Emergency"},
    "Ambulance Bay":        {"pos": (86, 16), "icon": "🚑", "label": "Ambulance"},
    
    "Pharmacy":             {"pos": (14, 48), "icon": "💊", "label": "Pharmacy"},
    "Central Corridor A":   {"pos": (38, 48), "icon": "🧭", "label": "Hub A"},
    "Radiology & X-Ray":    {"pos": (62, 48), "icon": "🩻", "label": "Radiology"},
    "ICU":                  {"pos": (86, 48), "icon": "💓", "label": "ICU"},
    
    "Pathology Lab":        {"pos": (14, 80), "icon": "🔬", "label": "Lab"},
    "Central Corridor B":   {"pos": (38, 80), "icon": "🧭", "label": "Hub B"},
    "Cardiology Ward":      {"pos": (62, 80), "icon": "❤️", "label": "Cardiology"},
    "Operation Theater":    {"pos": (86, 80), "icon": "🏥", "label": "Surgery (OT)"}
}

SERVICE_MAP = {
    "General Help / Registration": "Reception & Triage",
    "Critical Trauma / Emergency": "Emergency Ward (ER)",
    "Medicines / Pharmacy": "Pharmacy",
    "X-Ray / MRI / CT Scan": "Radiology & X-Ray",
    "Blood Test / Pathology": "Pathology Lab",
    "Intensive Care (ICU)": "ICU",
    "Emergency Surgery (OT)": "Operation Theater",
    "Heart / Cardiac Care": "Cardiology Ward",
    "Ambulance Exit": "Ambulance Bay"
}

# Pure Horizontal & Vertical Hallways (No messy diagonal lines)
EDGES = [
    ("Main Entrance", "Reception & Triage", 15),
    ("Reception & Triage", "Emergency Ward (ER)", 20),
    ("Emergency Ward (ER)", "Ambulance Bay", 20),
    
    ("Pharmacy", "Central Corridor A", 18),
    ("Central Corridor A", "Radiology & X-Ray", 22),
    ("Radiology & X-Ray", "ICU", 22),
    
    ("Pathology Lab", "Central Corridor B", 18),
    ("Central Corridor B", "Cardiology Ward", 22),
    ("Cardiology Ward", "Operation Theater", 25),
    
    ("Main Entrance", "Pharmacy", 20),
    ("Reception & Triage", "Central Corridor A", 20),
    ("Emergency Ward (ER)", "Radiology & X-Ray", 20),
    ("Ambulance Bay", "ICU", 25),
    
    ("Pharmacy", "Pathology Lab", 22),
    ("Central Corridor A", "Central Corridor B", 20),
    ("Radiology & X-Ray", "Cardiology Ward", 22),
    ("ICU", "Operation Theater", 22)
]

def get_neighbors(node):
    res = []
    for u, v, w in EDGES:
        if u == node: res.append((v, w))
        elif v == node: res.append((u, w))
    return res

def heuristic(a, b):
    x1, y1 = ROOMS[a]["pos"]
    x2, y2 = ROOMS[b]["pos"]
    return round(math.hypot(x2 - x1, y2 - y1), 1)

# --- 3. A* & DIJKSTRA ENGINES ---
def a_star_trace(start, goal, blocked):
    t0 = time.perf_counter()
    pq = [(0, start)]
    came_from = {}
    g = {n: float('inf') for n in ROOMS}
    g[start] = 0
    visited, rejected, steps = [], [], []

    steps.append({
        "curr": start, "vis": [], "rej": [], "path": [],
        "msg": f"<span class='badge-move'>START</span> Agent initialized at <b>{start}</b>"
    })

    while pq:
        _, curr = heapq.heappop(pq)
        if curr in visited:
            continue
        visited.append(curr)
        
        steps.append({
            "curr": curr, "vis": list(visited), "rej": list(rejected), "path": [],
            "msg": f"<span class='badge-visit'>VISIT</span> Checking <b>{ROOMS[curr]['label']}</b> (Cost: {g[curr]}m)"
        })

        if curr == goal:
            path = []
            c = curr
            while c in came_from:
                path.append(c)
                c = came_from[c]
            path.append(start)
            path.reverse()
            dt = (time.perf_counter() - t0) * 1000
            steps.append({
                "curr": goal, "vis": list(visited), "rej": list(rejected), "path": path,
                "msg": f"<span class='badge-goal'>GOAL</span> Optimal route found ({g[goal]}m)"
            })
            return path, g[goal], visited, dt, steps

        for nxt, w in get_neighbors(curr):
            if (curr, nxt) in blocked or (nxt, curr) in blocked:
                if (curr, nxt) not in rejected and (nxt, curr) not in rejected:
                    rejected.append((curr, nxt))
                steps.append({
                    "curr": curr, "vis": list(visited), "rej": list(rejected), "path": [],
                    "msg": f"<span class='badge-reject'>BLOCKED</span> {ROOMS[curr]['label']} → {ROOMS[nxt]['label']} closed!"
                })
                continue

            new_g = g[curr] + w
            if new_g < g[nxt]:
                came_from[nxt] = curr
                g[nxt] = new_g
                f = new_g + heuristic(nxt, goal)
                heapq.heappush(pq, (f, nxt))

    dt = (time.perf_counter() - t0) * 1000
    steps.append({
        "curr": start, "vis": list(visited), "rej": list(rejected), "path": [],
        "msg": "<span class='badge-reject'>FAILED</span> No open path to destination."
    })
    return None, float('inf'), visited, dt, steps

def dijkstra(start, goal, blocked):
    t0 = time.perf_counter()
    pq = [(0, start)]
    dist = {n: float('inf') for n in ROOMS}
    dist[start] = 0
    came_from, vis = {}, []
    while pq:
        d, curr = heapq.heappop(pq)
        if curr not in vis: vis.append(curr)
        if curr == goal:
            path = []
            while curr in came_from:
                path.append(curr)
                curr = came_from[curr]
            path.append(start)
            path.reverse()
            return path, dist[goal], vis, (time.perf_counter() - t0) * 1000
        for nxt, w in get_neighbors(curr):
            if (curr, nxt) in blocked or (nxt, curr) in blocked: continue
            if d + w < dist[nxt]:
                dist[nxt] = d + w
                came_from[nxt] = curr
                heapq.heappush(pq, (dist[nxt], nxt))
    return None, float('inf'), vis, (time.perf_counter() - t0) * 1000

# --- 4. ULTRA-CLEAN ARCHITECTURAL FLOOR PLAN ---
def draw_clean_blueprint(start_node, goal_node, agent_node, visited, blocked, rejected, path):
    fig = go.Figure()

    # Subtle outer hospital floor boundary
    fig.add_shape(
        type="rect", x0=2, y0=3, x1=98, y1=93,
        line=dict(color="#cbd5e1", width=2),
        fillcolor="#f8fafc", layer="below"
    )

    # 1. Clean Hallway Lines
    for u, v, w in EDGES:
        x0, y0 = ROOMS[u]["pos"]
        x1, y1 = ROOMS[v]["pos"]
        is_blk = (u, v) in blocked or (v, u) in blocked
        is_rej = (u, v) in rejected or (v, u) in rejected

        # Soft hallway base
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines",
            line=dict(color="#e2e8f0", width=10),
            hoverinfo="none", showlegend=False
        ))

        if is_rej or is_blk:
            fig.add_trace(go.Scatter(
                x=[x0, x1], y=[y0, y1], mode="lines",
                line=dict(color="#ef4444", width=3, dash="dot"),
                hoverinfo="none", showlegend=False
            ))
            # Show small clean X only on blocked corridors
            fig.add_annotation(
                x=(x0+x1)/2, y=(y0+y1)/2, text="❌",
                showarrow=False, font=dict(size=12),
                bgcolor="#ffffff", borderpad=1
            )
        else:
            # Show distance cleanly on hover instead of cluttering the map
            fig.add_trace(go.Scatter(
                x=[(x0+x1)/2], y=[(y0+y1)/2], mode="markers",
                marker=dict(size=8, color="rgba(0,0,0,0)"),
                hovertemplate=f"Corridor: {w} meters<extra></extra>",
                showlegend=False
            ))

    # 2. Smooth Emerald Optimal Route
    if path and len(path) > 1:
        fig.add_trace(go.Scatter(
            x=[ROOMS[n]["pos"][0] for n in path],
            y=[ROOMS[n]["pos"][1] for n in path],
            mode="lines",
            line=dict(color="#10b981", width=7, shape="linear"),
            hoverinfo="none", showlegend=False
        ))

    # 3. Minimalist Room Cards (Unified Clean White Palette)
    rw, rh = 7.5, 8.5
    for name, info in ROOMS.items():
        cx, cy = info["pos"]
        bg = "#ffffff"
        border = "#cbd5e1"
        bw = 1.8

        if name == start_node:
            bg, border, bw = "#eff6ff", "#2563eb", 3
        elif name == goal_node:
            bg, border, bw = "#fef2f2", "#dc2626", 3
        elif path and name in path:
            bg, border, bw = "#ecfdf5", "#10b981", 2.8
        elif name in visited:
            bg, border, bw = "#fffbeb", "#f59e0b", 2.2

        fig.add_shape(
            type="rect",
            x0=cx - rw, y0=cy - rh, x1=cx + rw, y1=cy + rh,
            line=dict(color=border, width=bw),
            fillcolor=bg, layer="above"
        )

        # Clean Icon
        fig.add_annotation(
            x=cx, y=cy + 2.4, text=info["icon"],
            showarrow=False, font=dict(size=22)
        )
        # Clean Short Label
        fig.add_annotation(
            x=cx, y=cy - 3.6, text=f"<b>{info['label']}</b>",
            showarrow=False, font=dict(size=10, color="#1e293b", family="Segoe UI, Arial")
        )

    # 4. Sleek Moving AI Indicator
    if agent_node:
        ax, ay = ROOMS[agent_node]["pos"]
        fig.add_trace(go.Scatter(
            x=[ax], y=[ay + 9.2], mode="markers+text",
            marker=dict(size=14, color="#6366f1", symbol="triangle-down", line=dict(width=1.5, color="#ffffff")),
            text=["AI Agent"], textposition="top center",
            textfont=dict(size=10, color="#4f46e5", family="Segoe UI Black"),
            hoverinfo="none", showlegend=False
        ))

    fig.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0, 100]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0, 98]),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        height=510,
        margin=dict(l=0, r=0, t=10, b=0)
    )
    return fig

# --- 5. CLEAN HEADER & SIDEBAR ---
st.title("🏥 MedNav AI — Smart Hospital Navigation")
st.caption("Goal-Based Intelligent Agent • A* Heuristic Pathfinding & Dynamic Obstacle Re-Routing")

with st.sidebar:
    st.header("Navigation Setup")
    start_loc = st.selectbox("Current Location", list(ROOMS.keys()), index=0)
    
    search_by = st.radio("Search Destination By", ["Medical Service", "Department Name"], horizontal=True)
    if search_by == "Medical Service":
        svc = st.selectbox("Select Service", list(SERVICE_MAP.keys()), index=1)
        goal_loc = SERVICE_MAP[svc]
    else:
        goal_loc = st.selectbox("Select Department", list(ROOMS.keys()), index=2)

    st.divider()
    st.subheader("Obstacle Simulation")
    edge_opts = [f"{u} ↔ {v}" for u, v, _ in EDGES]
    default_blk = ["Reception & Triage ↔ Emergency Ward (ER)"] if start_loc == "Main Entrance" and goal_loc == "Emergency Ward (ER)" else []
    blk_sel = st.multiselect("Block Corridors", edge_opts, default=default_blk)
    blocked_set = {tuple(x.split(" ↔ ")) for x in blk_sel}

    st.divider()
    speed = st.slider("Simulation Speed (sec)", 0.2, 1.0, 0.4, 0.1)
    run_btn = st.button("▶ Run Live Simulation", type="primary", use_container_width=True)

    st.divider()
    st.caption("**Project Team:** Afrah Rasool (2510124) & Mahpara (2510136)")

# --- 6. EXECUTION & TABS ---
astar_path, astar_cost, astar_vis, astar_ms, trace = a_star_trace(start_loc, goal_loc, blocked_set)
dijk_path, dijk_cost, dijk_vis, dijk_ms = dijkstra(start_loc, goal_loc, blocked_set)

# Clean Top KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Destination", f"{ROOMS[goal_loc]['icon']} {ROOMS[goal_loc]['label']}")
c2.metric("Total Distance", f"{astar_cost} m" if astar_path else "Blocked")
c3.metric("Rooms Explored", f"{len(astar_vis)} / {len(ROOMS)}")
c4.metric("A* Compute Time", f"{astar_ms:.2f} ms")

st.write("")

tab1, tab2 = st.tabs(["🗺️ Interactive Floor Plan & Simulation", "📊 Algorithm Benchmark (A* vs Dijkstra)"])

with tab1:
    map_col, side_col = st.columns([1.75, 1], gap="large")
    map_slot = map_col.empty()
    
    with side_col:
        st.markdown("**Agent Decision Feed**")
        log_slot = st.empty()
        st.write("")
        dir_slot = st.empty()

    fid = 0
    if run_btn:
        logs = []
        for s in trace:
            fid += 1
            logs.append(s["msg"])
            fig = draw_clean_blueprint(start_loc, goal_loc, s["curr"], s["vis"], blocked_set, s["rej"], s["path"])
            map_slot.plotly_chart(fig, use_container_width=True, key=f"f_{fid}")
            log_slot.markdown("<div class='log-panel'>" + "<br>".join(logs) + "</div>", unsafe_allow_html=True)
            time.sleep(speed)

        if astar_path and len(astar_path) > 1:
            for node in astar_path:
                fid += 1
                logs.append(f"<span class='badge-move'>WALK</span> Entering <b>{ROOMS[node]['label']}</b>")
                fig = draw_clean_blueprint(start_loc, goal_loc, node, astar_vis, blocked_set, trace[-1]["rej"], astar_path)
                map_slot.plotly_chart(fig, use_container_width=True, key=f"w_{fid}")
                log_slot.markdown("<div class='log-panel'>" + "<br>".join(logs) + "</div>", unsafe_allow_html=True)
                time.sleep(speed * 0.7)
    else:
        last = trace[-1]
        fig = draw_clean_blueprint(start_loc, goal_loc, goal_loc if astar_path else start_loc, astar_vis, blocked_set, last["rej"], astar_path)
        map_slot.plotly_chart(fig, use_container_width=True, key="static_clean")
        log_slot.markdown("<div class='log-panel'>" + "<br>".join([s["msg"] for s in trace]) + "</div>", unsafe_allow_html=True)

    map_col.caption("🟦 **Blue:** Start &nbsp;|&nbsp; 🟥 **Red:** Destination &nbsp;|&nbsp; 🟨 **Amber:** Checked &nbsp;|&nbsp; 🟩 **Green:** Optimal Path &nbsp;|&nbsp; ❌ **Dotted Red:** Blocked")

    with dir_slot.container():
        st.markdown("**Turn-by-Turn Route**")
        if astar_path:
            route_str = " → ".join([f"{ROOMS[n]['icon']} {ROOMS[n]['label']}" for n in astar_path])
            st.success(f"**Path:** {route_str} (**{astar_cost}m**)")
        else:
            st.error("No open route available. Please unblock a corridor.")

with tab2:
    st.markdown("### Performance & Optimality Verification")
    st.write("Comparison of Heuristic-Guided **$A^*$ Search** against Uninformed **Dijkstra's Algorithm** on the current hospital graph:")
    
    bench_df = pd.DataFrame({
        "Metric": ["Search Strategy", "Selected Route", "Total Path Cost", "Nodes Explored", "Execution Time"],
        "A* Search (Primary Agent)": [
            "Heuristic-Guided (Euclidean)",
            " → ".join([ROOMS[n]['label'] for n in astar_path]) if astar_path else "Unreachable",
            f"{astar_cost} meters" if astar_path else "∞",
            f"{len(astar_vis)} rooms",
            f"{astar_ms:.4f} ms"
        ],
        "Dijkstra's Algorithm (Baseline)": [
            "Uninformed Uniform-Cost",
            " → ".join([ROOMS[n]['label'] for n in dijk_path]) if dijk_path else "Unreachable",
            f"{dijk_cost} meters" if dijk_path else "∞",
            f"{len(dijk_vis)} rooms",
            f"{dijk_ms:.4f} ms"
        ]
    })
    st.dataframe(bench_df, use_container_width=True, hide_index=True)
