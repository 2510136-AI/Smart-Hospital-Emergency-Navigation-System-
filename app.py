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

# Custom CSS for Simulation Console & Modern UI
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

# --- 1. HOSPITAL GRAPH & COORDINATES ---
NODES = {
    "Main Entrance": (10, 10),
    "Reception & Triage": (25, 10),
    "Emergency Ward (ER)": (45, 10),
    "Ambulance Bay": (65, 10),
    "Pharmacy": (25, 30),
    "Central Corridor A": (45, 30),
    "Radiology & X-Ray": (70, 30),
    "Pathology Lab": (25, 55),
    "Central Corridor B": (45, 55),
    "ICU": (70, 55),
    "Cardiology Ward": (45, 75),
    "Operation Theater (OT)": (85, 70)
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

# --- 2. STEP-BY-STEP A* SIMULATION ENGINE ---
def a_star_with_trace(start, goal, blocked_corridors):
    start_time = time.perf_counter()
    open_set = []
    heapq.heappush(open_set, (0, start))
    
    came_from = {}
    g_score = {node: float('inf') for node in NODES}
    g_score[start] = 0
    
    visited_nodes = []
    rejected_edges = []
    trace_steps = []  # Stores every single frame for live animation

    trace_steps.append({
        "current": start,
        "visited": list(visited_nodes),
        "rejected": list(rejected_edges),
        "path": [],
        "log": f"<span class='log-info'>[INIT] Agent initialized at <b>{start}</b>. Target: <b>{goal}</b></span>"
    })

    while open_set:
        _, current = heapq.heappop(open_set)
        
        if current in visited_nodes:
            continue
            
        visited_nodes.append(current)
        h_val = heuristic(current, goal)
        trace_steps.append({
            "current": current,
            "visited": list(visited_nodes),
            "rejected": list(rejected_edges),
            "path": [],
            "log": f"<span class='log-visit'>[VISITING] Exploring <b>{current}</b> (g={g_score[current]}m, h={h_val}m)</span>"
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
            trace_steps.append({
                "current": goal,
                "visited": list(visited_nodes),
                "rejected": list(rejected_edges),
                "path": path,
                "log": f"<span class='log-accept'>[GOAL REACHED] Optimal route found! Total Distance: {g_score[goal]}m</span>"
            })
            return path, g_score[goal], visited_nodes, elapsed, trace_steps

        for neighbor, weight in get_all_neighbors(current):
            is_blocked = (current, neighbor) in blocked_corridors or (neighbor, current) in blocked_corridors
            
            if is_blocked:
                if (current, neighbor) not in rejected_edges and (neighbor, current) not in rejected_edges:
                    rejected_edges.append((current, neighbor))
                trace_steps.append({
                    "current": current,
                    "visited": list(visited_nodes),
                    "rejected": list(rejected_edges),
                    "path": [],
                    "log": f"<span class='log-reject'>[REJECTED ❌] Corridor {current} → {neighbor} is BLOCKED! Rerouting...</span>"
                })
                continue

            tentative_g = g_score[current] + weight
            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_val = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_val, neighbor))
                trace_steps.append({
                    "current": current,
                    "visited": list(visited_nodes),
                    "rejected": list(rejected_edges),
                    "path": [],
                    "log": f"<span class='log-info'>[EVALUATE] Checking neighbor <b>{neighbor}</b> → Valid (f-cost = {f_val:.1f})</span>"
                })

    elapsed = (time.perf_counter() - start_time) * 1000
    trace_steps.append({
        "current": start,
        "visited": list(visited_nodes),
        "rejected": list(rejected_edges),
        "path": [],
        "log": "<span class='log-reject'>[FAILED ❌] All corridors to destination are blocked!</span>"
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

# --- 3. DYNAMIC FLOOR PLAN RENDERER ---
def render_map(start_node, goal_node, current_agent_node, visited_nodes, blocked_corridors, rejected_edges, final_path):
    fig = go.Figure()

    # Draw Corridors
    for u, v, w in EDGES:
        x0, y0 = NODES[u]
        x1, y1 = NODES[v]
        is_blocked = (u, v) in blocked_corridors or (v, u) in blocked_corridors
        is_rejected_now = (u, v) in rejected_edges or (v, u) in rejected_edges

        if is_rejected_now:
            color, dash, width = "#dc2626", "dash", 5
            label = "❌ REJECTED"
        elif is_blocked:
            color, dash, width = "#f87171", "dot", 3
            label = "🚧 BLOCKED"
        else:
            color, dash, width = "#cbd5e1", "solid", 2.5
            label = f"{w}m"

        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1],
            mode="lines",
            line=dict(color=color, width=width, dash=dash),
            hoverinfo="none", showlegend=False
        ))

        fig.add_annotation(
            x=(x0 + x1)/2, y=(y0 + y1)/2,
            text=label, showarrow=False,
            font=dict(size=10, color="#b91c1c" if is_blocked else "#475569"),
            bgcolor="rgba(255,255,255,0.85)"
        )

    # Draw Final Optimal Green Path
    if final_path and len(final_path) > 1:
        fig.add_trace(go.Scatter(
            x=[NODES[n][0] for n in final_path],
            y=[NODES[n][1] for n in final_path],
            mode="lines",
            line=dict(color="#10b981", width=7),
            name="Optimal Route", showlegend=False
        ))

    # Draw Hospital Rooms (Nodes)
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
            x=[x], y=[y],
            mode="markers+text",
            marker=dict(size=size, color=color, symbol=symbol, line=dict(width=2, color="white")),
            text=[node],
            textposition="top center",
            textfont=dict(size=11, color="#0f172a", family="Arial Black"),
            hovertemplate=f"<b>{node}</b><extra></extra>",
            showlegend=False
        ))

    # Draw Live Moving AI Agent Marker
    if current_agent_node:
        ax, ay = NODES[current_agent_node]
        fig.add_trace(go.Scatter(
            x=[ax], y=[ay],
            mode="markers+text",
            marker=dict(size=26, color="#7c3aed", symbol="circle", line=dict(width=3, color="#fde047")),
            text=["🤖 AI AGENT"],
            textposition="bottom center",
            textfont=dict(size=12, color="#6d28d9", family="Arial Black"),
            showlegend=False
        ))

    fig.update_layout(
        title="🏥 Real-Time Hospital Environment & AI Agent Simulation",
        xaxis=dict(showgrid=True, gridcolor="#e2e8f0", zeroline=False, showticklabels=False, range=[2, 96]),
        yaxis=dict(showgrid=True, gridcolor="#e2e8f0", zeroline=False, showticklabels=False, range=[2, 85]),
        plot_bgcolor="#f8fafc",
        height=520,
        margin=dict(l=10, r=10, t=45, b=10)
    )
    return fig

# --- 4. SIDEBAR & CONTROLS ---
st.title("🏥 Smart Hospital Emergency Navigation System")
st.markdown("**Live Interactive AI Agent
