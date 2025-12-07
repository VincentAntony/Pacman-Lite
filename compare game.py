import pandas as pd

# ===== LOAD CSV =====
df = pd.read_csv("pathfinding_stats.csv")

#Convert timestamp to readable (optional)
df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")

# ===== SEPARATE ALGORITHMS =====
astar = df[df["algorithm"] == "astar"]
dij   = df[df["algorithm"] == "dijkstra"]

def summarize(name, data):
    print(f"\n===== {name} =====")
    print(f"Total samples       : {len(data)}")
    print(f"Avg exec time (ms)  : {data['exec_ms'].mean():.4f}")
    print(f"Min exec time (ms)  : {data['exec_ms'].min():.4f}")
    print(f"Max exec time (ms)  : {data['exec_ms'].max():.4f}")
    print(f"Avg nodes explored  : {data['nodes_explored'].mean():.2f}")
#    print(f"Avg path length     : {data['path_length'].mean():.2f}")
#    print(f"Consistency ratio   : {data['consistent'].mean()*100:.1f}%")

summarize("A* Search", astar)
summarize("Dijkstra", dij)

# ===== Direct Comparisons =====
print("\n===== DIRECT COMPARISON =====")
print(f"A* faster (mean exec): {astar['exec_ms'].mean() < dij['exec_ms'].mean()}")
print(f"A* explores fewer nodes: {astar['nodes_explored'].mean() < dij['nodes_explored'].mean()}")
#print(f"A* produces shorter path: {astar['path_length'].mean() <= dij['path_length'].mean()}")
