import streamlit as st
import heapq
import math
import time
import plotly.graph_objects as go
import pandas as pd

st.set_page_config(
    page_title="Smart Hospital Emergency Navigation AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main { background-color: #f8fafc; }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.08);
        border-left: 5px solid #0284c7;
    }
    .console-box {
        background-color: #0f172a;
        color: #38bdf8;
        font-family: 'Courier New', monospace;
        padding: 15px;
        border-radius: 10px;
        height: 290px;
        overflow-y: auto;
        font-size: 13px;
        line-height: 1.6;
        border: 2px solid #334155;
    }
    .log-visit { color: #facc15; }
    .log-reject { color: #f87171; font-weight: bold; }
    .log-accept { color: #4ade80; font-weight: bold; }
    .log-info { color: #94a3b8; }
    </style>
""", unsafe_allow_html=True)

NODES = {
    "Main Entrance": (8, 12),
    "Reception & Triage": (28, 12),
    "Emergency Ward (ER)": (50, 12),
    "Ambulance Bay": (74, 12),
    "Pharmacy": (28, 35),
    "Central Corridor A": (50, 35),
    "Radiology & X-Ray": (76, 35),
    "Pathology Lab": (28, 60),
    "Central Corridor B": (50, 60),
    "ICU": (76, 60),
    "Cardiology Ward": (50, 80),
    "Operation Theater (OT)": (88, 76)
}

SERVICE_MAP = {
    "General Checkup / Help Desk": "Reception & Triage",
    "Critical Trauma / Emergency": "Emergency Ward (ER)",
    "Medicines / Prescription": "Pharmacy",
    "X-Ray / MRI / CT Scan": "Radiology & X-Ray",
    "Blood Test / Diagnostics": "Pathology Lab",
    "Intensive Care (ICU)": "ICU",
    "Emergency Surgery (OT)": "Operation Theater (OT)",
    "Heart / Cardiac Care": "Cardiology Ward",
    "Ambulance Exit": "Ambulance Bay"
}

EDGES = [
    ("Main Entrance", "Reception & Triage", 15),
    ("Reception & Triage", "Emergency Ward (ER)", 20),
    ("Emergency Ward (ER)", "Ambulance Bay", 20),
    ("Reception & Triage", "Pharmacy", 20),
    ("Emergency Ward (ER)", "Central Corridor A", 20),
    ("Pharmacy", "Central Corridor A", 20),
    ("Central Corridor A", "Radiology & X-Ray", 25),
    ("Pharmacy", "Pathology Lab", 25),
    ("Central Corridor A", "Central Corridor B", 25),
    ("Radiology & X-Ray", "ICU", 25),
    ("Pathology Lab", "Central Corridor B", 20),
    ("Central Corridor B", "ICU", 25),
    ("Central Corridor B", "Cardiology Ward", 20),
    ("ICU", "Operation Theater (OT)", 22),
    ("Cardiology Ward", "Operation Theater (OT)", 40),
    ("Ambulance Bay", "Radiology & X-Ray", 22)
]

def get_all_neighbors(node):
    neighbors = []
    for u, v, w in EDGES:
        if u == node:
            neighbors.append((v, w))
        elif v == node:
            neighbors.append((u, w))
    return neighbors

def heuristic(node_a, node_b):
    x1, y1 = NODES[node_a]
    x2, y2 = NODES[node_b]
    return round(math.hypot(x2 - x1, y2 - y1), 1)

def a_star_with_trace(start, goal, blocked_corridors):
    start_time = time.perf_counter()
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {node: float('inf') for node in NODES}
    g_score[start] = 0
    visited_nodes = []
    rejected_edges = []
    trace_steps = []

    init_msg = f"<span class='log-info'>[INIT] Start: <b>{start}</b> | Goal: <b>{goal}</b></span>"
    trace_steps.append({
        "current": start,
        "visited": list(visited_nodes),
        "rejected": list(rejected_edges),
        "path": [],
        "log": init_msg
    })

    while open_set:
        _, current = heapq.heappop(open_set)
        if current in visited_nodes:
            continue
        visited_nodes.append(current)
        h_val = heuristic(current, goal)
        visit_msg = f"<span class='log-visit'>[VISITING] <b>{current}</b> (g={g_score[current]}m, h={h_val}m)</span>"
        trace_steps.append({
            "current": current,
            "visited": list(visited_nodes),
            "rejected": list(rejected_edges),
            "path": [],
            "log": visit_msg
        })

        if current == goal:
            path = []
            curr_p = current
            while curr_p in came_from:
                path.append(curr_p)
                curr_p = came_from[curr_p]
            path.append(start)
            path.reverse()
            elapsed = (time.perf_counter() - start_time) * 1000
            goal_msg = f"<span class='log-accept'>[GOAL REACHED] Distance: {g_score[goal]}m</span>"
            trace_steps.append({
                "current": goal,
                "visited": list(visited_nodes),
                "rejected": list(rejected_edges),
                "path": path,
                "log": goal_msg
            })
            return path, g_score[goal], visited_nodes, elapsed, trace_steps

        for neighbor, weight in get_all_neighbors(current):
            is_blocked = (current, neighbor) in blocked_corridors or (neighbor, current) in blocked_corridors
            if is_blocked:
                if (current, neighbor) not in rejected_edges and (neighbor, current) not in rejected_edges:
                    rejected_edges.append((current, neighbor))
                rej_msg = f"<span class='log-reject'>[REJECTED ❌] {current} → {neighbor} BLOCKED!</span>"
                trace_steps.append({
                    "current": current,
                    "visited": list(visited_nodes),
                    "rejected": list(rejected_edges),
                    "path": [],
                    "log": rej_msg
                })
                continue

            tentative_g = g_score[current] + weight
            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_val = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_val, neighbor))
                eval_msg = f"<span class='log-info'>[EVALUATE] <b>{neighbor}</b> → Valid (f={f_val:.1f})</span>"
                trace_steps.append({
                    "current": current,
                    "visited": list(visited_nodes),
                    "rejected": list(rejected_edges),
                    "path": [],
                    "log": eval_msg
                })

    elapsed = (time.perf_counter() - start_time) * 1000
    fail_msg = "<span class='log-reject'>[FAILED ❌] All routes are blocked!</span>"
    trace_steps.append({
        "current": start,
        "visited": list(visited_nodes),
        "rejected": list(rejected_edges),
        "path": [],
        "log": fail_msg
    })
    return None, float('inf'), visited_nodes, elapsed, trace_steps

def dijkstra_search(start, goal, blocked_corridors):
    start_time = time.perf_counter()
    pq = [(0, start)]
    distances = {node: float('inf') for node in NODES}
    distances[start] = 0
    came_from = {}
    visited = []
    while pq:
        curr_dist, current = heapq.heappop(pq)
        if current not in visited:
            visited.append(current)
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path, distances[goal], visited, (time.perf_counter() - start_time) * 1000
        for neighbor, weight in get_all_neighbors(current):
            if (current, neighbor) in blocked_corridors or (neighbor, current) in blocked_corridors:
                continue
            if curr_dist + weight < distances[neighbor]:
                distances[neighbor] = curr_dist + weight
                came_from[neighbor] = current
                heapq.heappush(pq, (distances[neighbor], neighbor))
    return None, float('inf'), visited, (time.perf_counter() - start_time) * 1000

def render_map(start_node, goal_node, current_agent_node, visited_nodes, blocked_corridors, rejected_edges, final_path):
    fig = go.Figure()
    for u, v, w in EDGES:
        x0, y0 = NODES[u]
        x1, y1 = NODES[v]
        is_blocked = (u, v) in blocked_corridors or (v, u) in blocked_corridors
        is_rejected_now = (u, v) in rejected_edges or (v, u) in rejected_edges

        if is_rejected_now:
            color, dash, width, label = "#dc2626", "dash", 5, "❌ REJECTED"
        elif is_blocked:
            color, dash, width, label = "#f87171", "dot", 3, "🚧 BLOCKED"
        else:
            color, dash, width, label = "#cbd5e1", "solid", 2.5, f"{w}m"

        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines",
            line=dict(color=color, width=width, dash=dash),
            hoverinfo="none", showlegend=False
        ))
        fig.add_annotation(
            x=(x0 + x1)/2, y=(y0 + y1)/2, text=label, showarrow=False,
            font=dict(size=10, color="#b91c1c" if is_blocked else "#475569"),
            bgcolor="rgba(255,255,255,0.85)"
        )

    if final_path and len(final_path) > 1:
        fig.add_trace(go.Scatter(
            x=[NODES[n][0] for n in final_path],
            y=[NODES[n][1] for n in final_path],
            mode="lines", line=dict(color="#10b981", width=7),
            showlegend=False
        ))

    for node, (x, y) in NODES.items():
        if node == goal_node:
            color, size, symbol = "#dc2626", 20, "diamond"
        elif node == start_node:
            color, size, symbol = "#2563eb", 18, "square"
        elif final_path and node in final_path:
            color, size, symbol = "#10b981", 16, "circle"
        elif node in visited_nodes:
            color, size, symbol = "#f59e0b", 15, "circle"
        else:
            color, size, symbol = "#64748b", 13, "circle"

        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers+text",
            marker=dict(size=size, color=color, symbol=symbol, line=dict(width=2, color="white")),
            text=[node], textposition="top center",
            textfont=dict(size=10, color="#0f172a", family="Arial Black"),
            hovertemplate=f"<b>{node}</b><extra></extra>",
            showlegend=False
        ))

    if current_agent_node:
        ax, ay = NODES[current_agent_node]
        fig.add_trace(go.Scatter(
            x=[ax], y=[ay], mode="markers+text",
            marker=dict(size=26, color="#7c3aed", symbol="circle", line=dict(width=3, color="#fde047")),
            text=["🤖 AI AGENT"], textposition="bottom center",
            textfont=dict(size=11, color="#6d28d9", family="Arial Black"),
            showlegend=False
        ))

    fig.update_layout(
        title="🏥 Real-Time Hospital Environment & AI Agent Simulation",
        xaxis=dict(showgrid=True, gridcolor="#e2e8f0", zeroline=False, showticklabels=False, range=[0, 100]),
        yaxis=dict(showgrid=True, gridcolor="#e2e8f0", zeroline=False, showticklabels=False, range=[0, 90]),
        plot_bgcolor="#f8fafc", height=540, margin=dict(l=10, r=10, t=45, b=10)
    )
    return fig

st.title("🏥 Smart Hospital Emergency Navigation System")
st.markdown("**Live Interactive AI Agent Simulation** — Watch the agent explore corridors and compute optimal routes.")

with st.sidebar:
    st.header("🎛️ Simulation Control Panel")
    start_loc = st.selectbox("📍 Starting Point:", list(NODES.keys()), index=0)
    mode = st.radio("🎯 Destination Mode:", ["By Medical Service", "By Department Name"])
    if mode == "By Medical Service":
        service = st.selectbox("Select Required Service:", list(SERVICE_MAP.keys()), index=1)
        goal_loc = SERVICE_MAP[service]
    else:
        goal_loc = st.selectbox("Select Department:", list(NODES.keys()), index=2)

    st.divider()
    st.header("🚧 Block Corridors")
    edge_labels = [f"{u} <--> {v}" for u, v, _ in EDGES]
    default_block = ["Reception & Triage <--> Emergency Ward (ER)"] if start_loc == "Main Entrance" and goal_loc == "Emergency Ward (ER)" else []
    blocked_input = st.multiselect("Select Blocked Paths:", edge_labels, default=default_block)
    blocked_set = set()
    for b in blocked_input:
        u, v = b.split(" <--> ")
        blocked_set.add((u, v))

    st.divider()
    sim_speed = st.slider("⏱️ Animation Speed (sec):", 0.2, 1.2, 0.5, 0.1)
    run_sim = st.button("▶️ RUN LIVE AI SIMULATION", type="primary", use_container_width=True)
    st.divider()
    st.info("👩‍💻 **Team:** Afrah Rasool (2510124) & Mahpara (2510136)")

astar_path, astar_cost, astar_visited, astar_time, trace_steps = a_star_with_trace(start_loc, goal_loc, blocked_set)
dijkstra_path, dijkstra_cost, dijkstra_visited, dijkstra_time = dijkstra_search(start_loc, goal_loc, blocked_set)

m1, m2, m3, m4 = st.columns(4)
m1.metric("🎯 Target Goal", goal_loc)
m2.metric("📏 Shortest Distance", f"{astar_cost} m" if astar_path else "Blocked")
m3.metric("🔍 Nodes Visited", f"{len(astar_visited)} / {len(NODES)}")
m4.metric("⚡ Compute Time", f"{astar_time:.3f} ms")

left_col, right_col = st.columns([1.65, 1])
map_placeholder = left_col.empty()

with right_col:
    st.subheader("🖥️ Live AI Agent Thinking Console")
    console_placeholder = st.empty()
    steps_placeholder = st.empty()

frame_id = 0

if run_sim:
    logs_accumulated = []
    for step in trace_steps:
        frame_id += 1
        logs_accumulated.append(step["log"])
        fig = render_map(start_loc, goal_loc, step["current"], step["visited"], blocked_set, step["rejected"], step["path"])
        map_placeholder.plotly_chart(fig, use_container_width=True, key=f"sim_frame_{frame_id}")
        log_html = "<div class='console-box'>" + "<br>".join(logs_accumulated) + "</div>"
        console_placeholder.markdown(log_html, unsafe_allow_html=True)
        time.sleep(sim_speed)

    if astar_path and len(astar_path) > 1:
        for walk_node in astar_path:
            frame_id += 1
            logs_accumulated.append(f"<span class='log-accept'>[MOVING 🚶] Walking through <b>{walk_node}</b>...</span>")
            fig = render_map(start_loc, goal_loc, walk_node, astar_visited, blocked_set, trace_steps[-1]["rejected"], astar_path)
            map_placeholder.plotly_chart(fig, use_container_width=True, key=f"walk_frame_{frame_id}")
            log_html = "<div class='console-box'>" + "<br>".join(logs_accumulated) + "</div>"
            console_placeholder.markdown(log_html, unsafe_allow_html=True)
            time.sleep(sim_speed * 0.8)
else:
    final_step = trace_steps[-1]
    fig = render_map(start_loc, goal_loc, goal_loc if astar_path else start_loc, astar_visited, blocked_set, final_step["rejected"], astar_path)
    map_placeholder.plotly_chart(fig, use_container_width=True, key="static_final_map")
    all_logs = [s["log"] for s in trace_steps]
    console_placeholder.markdown("<div class='console-box'>" + "<br>".join(all_logs) + "</div>", unsafe_allow_html=True)

left_col.caption("🟦 Start | 🟥 Goal | 🟣 Live AI Agent | 🟠 Visited | 🟢 Optimal Path | ❌ Rejected")

with steps_placeholder.container():
    st.subheader("📋 Turn-by-Turn Directions")
    if astar_path:
        for i in range(len(astar_path) - 1):
            u, v = astar_path[i], astar_path[i+1]
            dist = next(w for x, y, w in EDGES if (x == u and y == v) or (x == v and y == u))
            st.write(f"**{i+1}.** **{u}** $\\rightarrow$ **{v}** *({dist}m)*")
        st.success(f"✅ Arrived at **{goal_loc}** ({astar_cost} meters)")
    else:
        st.error("🚨 No valid path exists! Unblock a corridor in the sidebar.")

st.divider()
st.subheader("📊 Proposal Evaluation: A* vs. Dijkstra's Algorithm")
df_comp = pd.DataFrame({
    "Metric": ["Algorithm Type", "Calculated Route", "Total Distance", "Nodes Visited", "Execution Time"],
    "A* Search (Primary)": [
        "Heuristic-Guided",
        " → ".join(astar_path) if astar_path else "No Path",
        f"{astar_cost} m" if astar_path else "∞",
        f"{len(astar_visited)} nodes",
        f"{astar_time:.4f} ms"
    ],
    "Dijkstra's Algorithm": [
        "Uninformed Search",
        " → ".join(dijkstra_path) if dijkstra_path else "No Path",
        f"{dijkstra_cost} m" if dijkstra_path else "∞",
        f"{len(dijkstra_visited)} nodes",
        f"{dijkstra_time:.4f} ms"
    ]
})
st.table(df_comp)
