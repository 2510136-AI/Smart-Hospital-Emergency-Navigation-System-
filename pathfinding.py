import heapq
from hospital_map import distance


def a_star(graph, start, goal):
    open_set = [(distance(start, goal), 0, start, [start])]
    best = {start: 0}
    explored = 0
    while open_set:
        f, g, node, path = heapq.heappop(open_set)
        explored += 1
        if node == goal:
            return path, g, explored
        for nbr, w in graph[node].items():
            ng = g + w
            if ng < best.get(nbr, float("inf")):
                best[nbr] = ng
                heapq.heappush(open_set, (ng + distance(nbr, goal), ng, nbr, path + [nbr]))
    return None, float("inf"), explored


def dijkstra(graph, start, goal):
    open_set = [(0, start, [start])]
    best = {start: 0}
    explored = 0
    while open_set:
        g, node, path = heapq.heappop(open_set)
        explored += 1
        if node == goal:
            return path, g, explored
        for nbr, w in graph[node].items():
            ng = g + w
            if ng < best.get(nbr, float("inf")):
                best[nbr] = ng
                heapq.heappush(open_set, (ng, nbr, path + [nbr]))
    return None, float("inf"), explored


def directions(path):
    return [f"Step {i}: {path[i-1]} se {path[i]} tak jaayein" for i in range(1, len(path))]
