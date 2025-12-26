import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.spatial.distance import pdist, squareform

np.random.seed(42)
n_points = 15
X = np.random.rand(n_points, 2) * 10

clusters = [[i] for i in range(n_points)]

def cluster_distance(c1, c2, points):
    return max(np.linalg.norm(points[i] - points[j]) for i in c1 for j in c2)

history = []

while len(clusters) > 1:
    # Найти пару кластеров с минимальной наибольшей дистанцией
    min_dist = float('inf')
    to_merge = None
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            d = cluster_distance(clusters[i], clusters[j], X)
            if d < min_dist:
                min_dist = d
                to_merge = (i, j)
    # Объединяем кластеры
    i, j = to_merge
    new_cluster = clusters[i] + clusters[j]
    # Сохраняем состояние для визуализации
    history.append([clusters.copy(), to_merge])
    # Удаляем старые и добавляем новый
    clusters = [clusters[k] for k in range(len(clusters)) if k not in (i, j)]
    clusters.append(new_cluster)

fig, ax = plt.subplots(figsize=(8, 6))
colors = plt.cm.tab10.colors  

scatters = []
lines = []

def update(frame):
    ax.clear()
    clusters_state, merged_pair = history[frame]
    for idx, cluster in enumerate(clusters_state):
        points = X[cluster]
        ax.scatter(points[:, 0], points[:, 1], color=colors[idx % 10], s=100)

    i, j = merged_pair
    c1 = clusters_state[i]
    c2 = clusters_state[j]
    for p1 in c1:
        for p2 in c2:
            ax.plot([X[p1, 0], X[p2, 0]], [X[p1, 1], X[p2, 1]], color='gray', alpha=0.3)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title(f'Step {frame + 1}/{len(history)}: merge clusters {i} & {j}')
    ax.grid(True)

ani = FuncAnimation(fig, update, frames=len(history), interval=1000, repeat=False)
ani.save('clustering.gif', writer=PillowWriter(fps=3))
ani.save('clustering.mp4', writer='ffmpeg', fps=3)
plt.show()
