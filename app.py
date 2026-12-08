import time
import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
from hospital_map import LOCATIONS, CORRIDORS, SERVICES, build_graph
from pathfinding import a_star, dijkstra, directions

st.set_page_config(page_title="Smart Hospital Navigation", page_icon="🏥")
st.title("🏥 Smart Hospital Emergency Navigation System")
st.caption("Navigation-support prototype. This system does not diagnose patients or make clinical decisions.")

# ---------- Inputs ----------
start = st.selectbox("Where are you now?", list(LOCATIONS.keys()))
service = st.selectbox("Where do you need to go?", list(SERVICES.keys()))

st.subheader("Blocked corridors (for testing)")
labels = [f"{a} <-> {b}" for a, b in CORRIDORS]
blocked_sel = st.multiselect("Select blocked corridors", labels)
blocked = [CORRIDORS[labels.index(l)] for l in blocked_sel]

algo = st.radio("Algorithm", ["A*", "Dijkstra", "Compare both"], horizontal=True)

# ---------- Run ----------
if st.button("Find route"):
    goal = SERVICES[service]
    graph = build_graph(blocked)

    func = dijkstra if algo == "Dijkstra" else a_star
    t0 = time.perf_counter()
    path, cost, explored = func(graph, start, goal)
    ms = (time.perf_counter() - t0) * 1000

    if path is None:
        st.error("No route found (corridors are blocked).")
    else:
        st.success(f"Route found! Distance: {cost:.2f} units | Segments: {len(path) - 1}")
        for line in directions(path):
            st.write(line)
        st.caption(f"Response time: {ms:.3f} ms | Nodes explored: {explored}")

        if algo == "Compare both":
            p2, c2, e2 = dijkstra(graph, start, goal)
            st.table({
                "Algorithm": ["A*", "Dijkstra"],
                "Cost": [round(cost, 2), round(c2, 2)],
                "Nodes explored": [explored, e2],
            })

        # ---------- Map ----------
        G = nx.Graph(CORRIDORS)
        fig, ax = plt.subplots(figsize=(8, 5))
        nx.draw(G, LOCATIONS, with_labels=True, node_color="lightblue",
                node_size=1800, font_size=8, ax=ax)
        if blocked:
            nx.draw_networkx_edges(G, LOCATIONS, edgelist=blocked,
                                   edge_color="red", style="dashed", width=2, ax=ax)
        nx.draw_networkx_edges(G, LOCATIONS, edgelist=list(zip(path, path[1:])),
                               edge_color="green", width=4, ax=ax)
        st.pyplot(fig)
