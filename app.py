import streamlit as st
import heapq
import math
import time
import plotly.graph_objects as go
import pandas as pd

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Smart Hospital Emergency Navigation AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Modern Medical Dashboard UI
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
    .agent-box {
        background-color: #e0f2fe;
        padding: 12px 16px;
        border-radius: 8px;
        border-left: 4px solid #0369a1;
        margin-bottom: 10px;
        font-size: 14px;
    }
    </style>
""", unsafe_allow_html=True)

# --- 1. HOSPITAL GRAPH & COORDINATES (KNOWLEDGE BASE) ---
# Coordinates (x, y) on a simulated 100x80 meter hospital floor
NODES = {
    "Main Entrance": (10, 10),
    "Reception & Triage": (25, 10),
    "Emergency Ward (ER)": (45, 10),
    "Pharmacy": (25, 30),
    "Central Corridor A": (45, 30),
    "Radiology & X-Ray": (70, 30),
    "Pathology Lab": (25, 55),
    "Central Corridor B": (45, 55),
    "ICU": (70, 55),
    "Operation Theater (OT)": (85, 70),
    "Cardiology Ward": (45, 75),
    "Ambulance Bay": (65, 10)
}

# Service-to-Node Mapping (Goal Selection Module)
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

# Undirected Weighted Edges (Corridors with distance in meters)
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

def build_graph(blocked_corridors):
    graph = {node: [] for node in NODES}
    for u, v, w in EDGES:
        if (u, v) not in blocked_corridors and (v, u) not in blocked_corridors:
            graph[u].append((v, w))
            graph[v].append((u, w))
    return graph

# --- 2. SEARCH & PLANNING ALGORITHMS ---
def heuristic(node_a, node_b):
    """Admissible Euclidean straight-line distance heuristic"""
    x1, y1 = NODES[node_a]
    x2, y2 = NODES[node_b]
    return math.hypot(x2 - x1, y2 - y1)

def a_star_search(graph, start, goal):
    start_time = time.perf_counter()
    open_set = []
    heapq.heappush(open_set, (0, start))
    
    came_from = {}
    g_score = {node: float('inf') for node in NODES}
    g_score[start] = 0
    f_score = {node: float('inf') for node in NODES}
    f_score[start] = heuristic(start, goal)
    
    visited_order = []
    
    while open_set:
        _, current = heapq.heappop(open_set)
        if current not in visited_order:
            visited_order.append(current)
            
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            elapsed = (time.perf_counter() - start_time) * 1000
            return path, g_score[goal], visited_order, elapsed
            
        for neighbor, weight in graph[current]:
            tentative_g = g_score[current] + weight
            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))
                
    elapsed = (time.perf_counter() - start_time) * 1000
    return None, float('inf'), visited_order, elapsed

def dijkstra_search(graph, start, goal):
    start_time = time.perf_counter()
    pq = [(0, start)]
    distances = {node: float('inf') for node in NODES}
    distances[start] = 0
    came_from = {}
    visited_order = []
    
    while pq:
        curr_dist, current = heapq.heappop(pq)
        if current not in visited_order:
            visited_order.append(current)
            
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            elapsed = (time.perf_counter() - start_time) * 1000
            return path, distances[goal], visited_order, elapsed
            
        if curr_dist > distances[current]:
            continue
            
        for neighbor, weight in graph[current]:
            distance = curr_dist + weight
            if distance < distances[neighbor]:
                distances[neighbor] = distance
                came_from[neighbor] = current
                heapq.heappush(pq, (distance, neighbor))
                
    elapsed = (time.perf_counter() - start_time) * 1000
    return None, float('inf'), visited_order, elapsed

# --- 3. INTERACTIVE MAP VISUALIZATION (PLOTLY) ---
def draw_hospital_map(path, blocked_corridors, start_node, goal_node, visited_nodes):
    fig = go.Figure()

    # Draw all corridors
    for u, v, w in EDGES:
        x0, y0 = NODES[u]
        x1, y1 = NODES[v]
        is_blocked = (u, v) in blocked_corridors or (v, u) in blocked_corridors
        
        color = "#ef4444" if is_blocked else "#cbd5e1"
        dash = "dash" if is_blocked else "solid"
        width = 3 if is_blocked else 2
        
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1],
            mode="lines",
            line=dict(color=color, width=width, dash=dash),
            hoverinfo="none",
            showlegend=False
        ))
        
        # Distance label on midpoint
        mid_x, mid_y = (x0 + x1) / 2, (y0 + y1) / 2
        label_text = "BLOCKED" if is_blocked else f"{w}m"
        fig.add_annotation(
            x=mid_x, y=mid_y,
            text=label_text,
            showarrow=False,
            font=dict(size=10, color="#dc2626" if is_blocked else "#475569"),
            bgcolor="#ffffff",
            opacity=0.85
        )

    # Highlight Calculated Optimal Path
    if path and len(path) > 1:
        path_x = [NODES[n][0] for n in path]
        path_y = [NODES[n][1] for n in path]
        fig.add_trace(go.Scatter(
            x=path_x, y=path_y,
            mode="lines",
            line=dict(color="#10b981", width=6),
            name="Optimal A* Route"
        ))

    # Draw Nodes
    for node, (x, y) in NODES.items():
        if node == start_node:
            color, size, symbol = "#2563eb", 18, "star"
        elif node == goal_node:
            color, size, symbol = "#dc2626", 18, "diamond"
        elif path and node in path:
            color, size, symbol = "#10b981", 14, "circle"
        elif node in visited_nodes:
            color, size, symbol = "#f59e0b", 12, "circle"
        else:
            color, size, symbol = "#64748b", 12, "circle"

        fig.add_trace(go.Scatter(
            x=[x], y=[y],
            mode="markers+text",
            marker=dict(size=size, color=color, symbol=symbol, line=dict(width=2, color="white")),
            text=[node],
            textposition="top center",
            textfont=dict(size=11, color="#0f172a", family="Arial Black"),
            name=node,
            hovertemplate=f"<b>{node}</b><br>Coordinates: ({x}m, {y}m)<extra></extra>",
            showlegend=False
        ))

    fig.update_layout(
        title="🗺️ Interactive Hospital Floor Plan & Live Agent Pathfinding",
        xaxis=dict(showgrid=True, zeroline=False, showticklabels=False, range=[0, 100]),
        yaxis=dict(showgrid=True, zeroline=False, showticklabels=False, range=[0, 88]),
        plot_bgcolor="#f1f5f9",
        height=520,
        margin=dict(l=10, r=10, t=45, b=10)
    )
    return fig

# --- 4. UI LAYOUT & SIDEBAR CONTROLS ---
st.title("🏥 Smart Hospital Emergency Navigation System")
st.markdown("**Goal-Based AI Agent** powered by $A^*$ Heuristic Search & Real-Time Dynamic Re-routing")

with st.sidebar:
    st.header("🧭 Navigation Controls")
    start_location = st.selectbox("📍 Current Location (Start State):", list(NODES.keys()), index=0)
    
    request_mode = st.radio("🎯 Select Destination By:", ["Required Medical Service", "Specific Department"])
    if request_mode == "Required Medical Service":
        selected_service = st.selectbox("Select Service Needed:", list(SERVICE_MAP.keys()), index=1)
        goal_location = SERVICE_MAP[selected_service]
    else:
        goal_location = st.selectbox("Select Destination Node:", list(NODES.keys()), index=2)

    st.divider()
    st.header("🚧 Dynamic Obstacle Simulation")
    st.caption("Simulate emergency closures (e.g., cleaning, crowd, maintenance) to test agent re-routing:")
    
    edge_options = [f"{u} <--> {v}" for u, v, _ in EDGES]
    blocked_selections = st.multiselect("Block Corridors:", edge_options)
    
    blocked_set = set()
    for item in blocked_selections:
        u, v = item.split(" <--> ")
        blocked_set.add((u, v))

    st.divider()
    st.info("👩‍💻 **Developed By:**\n\nAfrah Rasool (2510124)\n\nMahpara (2510136)\n\n*Course: Introduction to AI*")

# --- 5. AGENT EXECUTION PIPELINE ---
graph = build_graph(blocked_set)
astar_path, astar_cost, astar_visited, astar_time = a_star_search(graph, start_location, goal_location)
dijkstra_path, dijkstra_cost, dijkstra_visited, dijkstra_time = dijkstra_search(graph, start_location, goal_location)

# Top Metrics Row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("🎯 Target Destination", goal_location)
with col2:
    dist_val = f"{astar_cost} meters" if astar_path else "Unreachable"
    st.metric("📏 Optimal Distance", dist_val)
with col3:
    steps_val = f"{len(astar_path) - 1} segments" if astar_path else "0"
    st.metric("👣 Path Segments", steps_val)
with col4:
    st.metric("⚡ Agent Response Time", f"{astar_time:.3f} ms")

# Main Content Columns
map_col, info_col = st.columns([1.6, 1])

with map_col:
    fig = draw_hospital_map(astar_path, blocked_set, start_location, goal_location, astar_visited)
    st.plotly_chart(fig, use_container_width=True)
    
    # Map Legend
    st.caption("🔵 **Blue Star:** Start | 🔴 **Red Diamond:** Goal | 🟢 **Green Line:** Optimal Path | 🟠 **Orange Nodes:** Explored by A* | 🔴 **Dashed Line:** Blocked Corridor")

with info_col:
    st.subheader("🤖 Goal-Based Agent Workflow")
    
    st.markdown(f"""
    <div class="agent-box">
        <b>1. Perceive:</b> User is at <b>{start_location}</b>.<br>
        <b>2. Interpret & Goal:</b> Target mapped to <b>{goal_location}</b>.<br>
        <b>3. Plan (A* Search):</b> Evaluated {len(astar_visited)} nodes using Euclidean heuristic.<br>
        <b>4. Update Status:</b> {len(blocked_set)} corridor(s) blocked in environment.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("📋 Step-by-Step Directions")
    if start_location == goal_location:
        st.success("✅ You are already at your destination!")
    elif astar_path:
        for idx in range(len(astar_path) - 1):
            curr = astar_path[idx]
            nxt = astar_path[idx + 1]
            # Find edge weight
            seg_dist = next(w for u, v, w in EDGES if (u == curr and v == nxt) or (u == nxt and v == curr))
            st.write(f"**Step {idx + 1}:** Walk from **{curr}** $\\rightarrow$ **{nxt}** *({seg_dist}m)*")
        st.success(f"🏁 **Arrived at {goal_location}!** Total walking distance: **{astar_cost}m**.")
    else:
        st.error("🚨 **No Valid Route Available!** All paths to the destination are currently blocked. Please unblock a corridor or contact hospital staff.")

# --- 6. EVALUATION & ALGORITHM COMPARISON SECTION ---
st.divider()
st.subheader("📊 Evaluation Benchmark: A* Search vs. Dijkstra's Algorithm")
st.write("Live comparison verifying route optimality and search efficiency as defined in the evaluation plan:")

comp_data = {
    "Algorithm": ["A* Search (Heuristic-Guided)", "Dijkstra's Algorithm (Uniform Cost)"],
    "Path Found": [" → ".join(astar_path) if astar_path else "None", " → ".join(dijkstra_path) if dijkstra_path else "None"],
    "Total Path Cost (Distance)": [f"{astar_cost} m" if astar_path else "∞", f"{dijkstra_cost} m" if dijkstra_path else "∞"],
    "Nodes Explored (Search Efficiency)": [len(astar_visited), len(dijkstra_visited)],
    "Execution Time (ms)": [f"{astar_time:.4f} ms", f"{dijkstra_time:.4f} ms"],
    "Optimality Status": ["✅ Optimal (Admissible Heuristic)" if astar_cost == dijkstra_cost else "Suboptimal", "✅ Guaranteed Shortest Path"]
}
st.table(pd.DataFrame(comp_data))
