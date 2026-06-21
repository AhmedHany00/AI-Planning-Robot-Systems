import pygame
import matplotlib.image as mpimg
import numpy as np
import math
import heapq
import random

pygame.init()



# === Load image ===
img_path = "airport plan 2.jpg"
img = mpimg.imread(img_path)

# Ensure correct pixel scale and channel count
if img.max() <= 1.0:
    img = (img * 255).astype(np.uint8)
else:
    img = img.astype(np.uint8)

if img.shape[2] == 4:  # If RGBA, drop alpha
    img = img[:, :, :3]

img_surface = pygame.surfarray.make_surface(np.transpose(img, (1, 0, 2)))

# === Grid setup ===
rows, cols = 40, 40
screen_width, screen_height = img.shape[1], img.shape[0]
cell_width = round(screen_width // cols) + 1
cell_height = (screen_height // rows) + 1
discovered_map = -1 * np.ones((rows, cols), dtype=int)

# === Luggage spots (randomly chosen for demo) ===
possible_luggage_spots = [(23,24), (23,25), (23,26), (23,27), (23,28), (23,29), (24,23), (24,29), (25,23), (25,29), (26,23), (26,29), (27,24), (27,25), (27,26), (27,27), (27,28), (27,29), (32,26), (32,29), (33,26), (33,29), (15,16), (15,17), (15,18), (15,19), (15,20), (16,16), (17,16), (17,17), (17,18), (17,19), (17,20)]
num_luggages = 3
luggage_coords = random.sample(possible_luggage_spots, num_luggages)
LUGGAGE_COLOR = (255, 255, 0)  # yellow



screen = pygame.display.set_mode((screen_width, screen_height))
pygame.display.set_caption("Airport Luggage System - Obstacle Grid")

BLACK = (0, 0, 0)
OBSTACLE_COLOR = (255, 0, 0)
ROBOT_COLOR = (0, 0, 255)
GRID_LINE_WIDTH = 1

grid = np.zeros((rows, cols), dtype=int)

# === Simplified Obstacle Coordinates (40x40 Grid) ===
obstacle_coords = [
    [0, 15], [0, 16], [0, 17], [0, 18], [0, 19], [0, 20], [0, 21], [0, 22], [0, 23], [0, 24], [0, 25], [0, 26], [0, 27], [0, 28],
    [0, 29], [0, 30], [0, 31], [0, 32], [0, 33], [0, 34], [0, 35], [0, 36], [0, 37], [0, 38],
    [1, 15], [1, 16], [1, 17], [1, 18], [1, 19], [1, 20], [1, 21], [1, 22], [1, 23], [1, 24], [1, 25], [1, 26], [1, 27], [1, 28],
    [1, 31], [1, 32], [1, 33], [1, 34], [1, 38], [1, 39],
    [2, 15], [2, 16], [2, 17], [2, 18], [2, 19], [2, 20], [2, 21], [2, 22], [2, 23], [2, 24], [2, 25], [2, 26], [2, 27], [2, 28],
    [2, 31], [2, 32], [2, 33], [2, 34],
    [3, 15], [3, 16], [3, 25], [3, 26], [3, 27], [3, 28], [3, 31], [3, 32], [3, 33], [3, 34],
    [4, 15], [4, 16], [4, 25], [4, 26], [4, 27], [4, 28], [4, 31], [4, 32], [4, 33], [4, 34],
    [5, 15], [5, 16], [5, 23], [5, 24], [5, 25], [5, 34],
    [6, 15], [6, 16], [6, 23], [6, 24], [6, 25], [6, 26], [6, 27], [6, 28], [6, 31], [6, 32], [6, 33], [6, 34], [6, 39],
    [7, 15], [7, 16], [7, 23], [7, 24], [7, 25], [7, 26], [7, 27], [7, 28], [7, 31], [7, 32], [7, 33], [7, 34], [7, 35], [7, 36], [7, 39],
    [8, 15], [8, 16], [8, 23], [8, 24], [8, 25], [8, 34], [8, 35], [8, 36], [8, 39],
    [9, 15], [9, 16], [9, 25], [9, 34], [9, 35], [9, 36], [9, 39],
    [10, 15], [10, 16], [10, 25], [10, 26], [10, 27], [10, 28], [10, 31], [10, 32], [10, 33], [10, 34], [10, 39],
    [11, 15], [11, 16], [11, 25], [11, 26], [11, 27], [11, 28], [11, 31], [11, 32], [11, 33], [11, 34], [11, 39],
    [12, 15], [12, 16], [12, 17], [12, 18], [12, 19], [12, 20], [12, 21], [12, 22], [12, 25], [12, 39],
    [13, 15], [13, 22], [13, 37], [13, 38],
    [14, 15], [14, 22], [14, 37], [14, 38],
    [15, 15], [15, 22], [15, 23], [15, 37], [15, 38],
    [16, 15], [16, 17], [16, 18], [16, 19], [16, 20], [16, 26], [16, 27], [16, 28], [16, 31], [16, 32], [16, 33], [16, 34], [16, 37], [16, 38],
    [17, 15], [17, 26], [17, 27], [17, 28], [17, 31], [17, 32], [17, 33], [17, 34], [17, 39],
    [18, 15], [18, 26], [18, 27], [18, 28], [18, 34], [18, 39],
    [19, 15], [19, 26], [19, 27], [19, 28], [19, 31], [19, 32], [19, 33], [19, 34], [19, 39],
    [20, 15], [20, 34], [20, 35], [20, 36], [20, 39],
    [21, 15], [21, 31], [21, 32], [21, 33], [21, 34], [21, 35], [21, 36], [21, 39],
    [22, 15], [22, 34], [22, 35], [22, 36], [22, 39],
    [23, 15], [23, 31], [23, 32], [23, 33], [23, 34], [23, 39],
    [24, 15], [24, 24], [24, 25], [24, 26], [24, 27], [24, 28], [24, 34], [24, 39],
    [25, 15], [25, 16], [25, 17], [25, 18], [25, 19], [25, 24], [25, 25], [25, 26], [25, 27], [25, 28], [25, 31], [25, 32], [25, 33], [25, 34], [25, 39],
    [26, 15], [26, 24], [26, 25], [26, 26], [26, 27], [26, 28], [26, 34], [26, 39],
    [27, 15], [27, 16], [27, 17], [27, 18], [27, 19], [27, 31], [27, 32], [27, 33], [27, 34],
    [28, 0], [28, 1], [28, 2], [28, 3], [28, 4], [28, 5], [28, 15], [28, 34],
    [29, 0], [29, 1], [29, 2], [29, 3], [29, 4], [29, 5], [29, 6], [29, 15], [29, 16], [29, 17], [29, 18], [29, 19], [29, 31], [29, 32], [29, 33], [29, 34],
    [30, 0], [30, 1], [30, 2], [30, 3], [30, 4], [30, 5], [30, 6], [30, 7], [30, 15], [30, 16], [30, 17], [30, 18], [30, 19], [30, 20], [30, 34],
    [31, 0], [31, 1], [31, 2], [31, 3], [31, 4], [31, 5], [31, 6], [31, 7], [31, 8], [31, 9], [31, 10], [31, 11], [31, 12], [31, 13], [31, 14], [31, 15], [31, 16], [31, 17], [31, 18], [31, 19], [31, 20],
    [31, 23], [31, 24], [31, 25], [31, 26], [31, 27], [31, 28], [31, 29], [31, 30], [31, 31], [31, 32], [31, 33], [31, 34], [31, 35], [31, 36], [31, 37], [31, 38], [31, 39],
    [32, 0], [32, 1], [32, 2], [32, 3], [32, 4], [32, 5], [32, 8], [32, 9], [32, 10], [32, 11], [32, 12], [32, 13], [32, 14], [32, 15], [32, 23], [32, 25], [32, 27], [32, 28], [32, 30], [32, 36], [32, 37], [32, 38],
    [33, 0], [33, 1], [33, 2], [33, 3], [33, 4], [33, 5], [33, 27], [33, 28], [33, 30], [33, 37], [33, 38],
    [34, 0], [34, 1], [34, 2], [34, 3], [34, 4], [34, 5], [34, 32], [34, 33], [34, 38],
    [35, 0], [35, 1], [35, 2], [35, 3], [35, 4], [35, 5], [35, 24], [35, 32], [35, 33], [35, 34], [35, 38],
    [36, 0], [36, 1], [36, 2], [36, 3], [36, 4], [36, 5], [36, 6], [36, 7], [36, 8], [36, 9], [36, 10], [36, 11], [36, 12], [36, 13], [36, 14], [36, 15], [36, 16], [36, 17], [36, 18], [36, 19], [36, 20], [36, 21],
    [36, 22], [36, 23], [36, 24], [36, 25], [36, 26], [36, 27], [36, 28], [36, 29], [36, 30], [36, 31], [36, 32], [36, 33], [36, 34], [36, 35], [36, 38],
    [37, 38]
]

# Add obstacles to grid
for r, c in obstacle_coords:
    if 0 <= r < rows and 0 <= c < cols:
        grid[r, c] = 1

# Draw luggage
for (r, c) in luggage_coords:
    pygame.draw.rect(screen, LUGGAGE_COLOR, (c * cell_width, r * cell_height, cell_width, cell_height))


# === Helper: find nearest free cell to center ===
def find_nearest_free(start_r, start_c, grid):
    if grid[start_r, start_c] == 0:
        return start_r, start_c
    # BFS outward search for nearest free cell
    visited = np.zeros_like(grid, dtype=bool)
    from collections import deque
    q = deque()
    q.append((start_r, start_c))
    visited[start_r, start_c] = True
    while q:
        r, c = q.popleft()
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1] and not visited[nr, nc]:
                if grid[nr, nc] == 0:
                    return nr, nc
                visited[nr, nc] = True
                q.append((nr, nc))
    # fallback: scan for any free cell
    free = np.argwhere(grid == 0)
    if free.size:
        return tuple(free[0])
    # if nowhere free (unlikely), return center clamped
    return max(0, min(rows-1, start_r)), max(0, min(cols-1, start_c))

# Choose center cell as a preferred spawn region
center_r, center_c = rows // 2, cols // 2
robot_row, robot_col = 34, 13  # starting position

# === Exit cells ===
exit_coords = [(4, 39), (28, 39), (37, 36), (5,39), (3,39), (2,39), (27,39), (29,39), (30,39), (37,37)]
EXIT_COLOR = (0, 0, 255)  # blue

def a_star_search(grid, start, goal):
    rows, cols = len(grid), len(grid[0])
    open_list = []
    heapq.heappush(open_list, (0, start))
    came_from = {start: None}
    g_score = {start: 0}

    # ✅ Define heuristic *inside* the function
    def heuristic(a, b):
        # Manhattan distance (works best for 4-directional movement)
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    while open_list:
        _, current = heapq.heappop(open_list)

        if current == goal:
            path = []
            while current is not None:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path


        for dr, dc in [(1,0), (-1,0), (0,1), (0,-1)]:
            neighbor = (current[0] + dr, current[1] + dc)
            r, c = neighbor

            # Skip invalid cells
            if not (0 <= r < rows and 0 <= c < cols):
                continue
            if grid[r][c] == 1:  # obstacle
                continue

            tentative_g = g_score[current] + 1
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                g_score[neighbor] = tentative_g
                f = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_list, (f, neighbor))
                came_from[neighbor] = current
     
    return None

# Find nearest exit
distances = []
for exit_cell in exit_coords:
    path = a_star_search(grid, (robot_row, robot_col), exit_cell)
    if path:
        distances.append((len(path), path))
if distances:
    path_to_exit = min(distances, key=lambda x: x[0])[1]
else:
    path_to_exit = []




# Draw exits
for (r, c) in exit_coords:
    pygame.draw.rect(
        screen,
        EXIT_COLOR,
        (c * cell_width, r * cell_height, cell_width, cell_height)
    )


# === Drawing function ===
def draw_grid():
    screen.blit(img_surface, (0, 0))

    for i in range(rows):
        for j in range(cols):
            cell_x = j * cell_width
            cell_y = i * cell_height

            if discovered_map[i, j] == -1:
                color = (128, 128, 128, 50)  # unknown - transparent gray
            elif discovered_map[i, j] == 0:
                color = (255, 255, 255, 50)  # free space - transparent white
            elif discovered_map[i, j] == 1:
                # obstacle - transparent red by default
                color = (255, 0, 0, 50)
                # make it solid if near robot
                if abs(i - robot_row) + abs(j - robot_col) <= 1:
                    color = (255, 0, 0, 255)

            s = pygame.Surface((cell_width, cell_height), pygame.SRCALPHA)
            s.fill(color)
            screen.blit(s, (cell_x, cell_y))

    # Draw path
    for (r, c) in path_to_exit:
        pygame.draw.rect(
            screen,
            (0, 255, 0, 80),  # transparent green
            (c * cell_width, r * cell_height, cell_width, cell_height)
        )


    # Draw exits
    for (r, c) in exit_coords:
        pygame.draw.rect(
            screen,
            (0, 0, 255),
            (c * cell_width, r * cell_height, cell_width, cell_height)
        )

    # Draw robot
    pygame.draw.rect(
        screen,
        (0, 255, 0),
        (robot_col * cell_width + 1, robot_row * cell_height + 1, cell_width - 2, cell_height - 2)
    )

    # Optional grid lines for clarity
    for i in range(rows + 1):
        pygame.draw.line(screen, (0, 0, 0, 30), (0, i * cell_height), (screen_width, i * cell_height), 1)
    for j in range(cols + 1):
        pygame.draw.line(screen, (0, 0, 0, 30), (j * cell_width, 0), (j * cell_width, screen_height), 1)


# === Simulated Sensor (SLAM) ===
def sense_environment(robot_r, robot_c, grid, discovered_map):
    """Simulate sensing 4-directional neighbors and update discovered map."""
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    
    # Mark current cell as free
    discovered_map[robot_r, robot_c] = 0

    for dr, dc in directions:
        nr, nc = robot_r + dr, robot_c + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            if grid[nr, nc] == 1:
                discovered_map[nr, nc] = 1  # obstacle
            elif discovered_map[nr, nc] == -1:
                discovered_map[nr, nc] = 0  # free


def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])  # Manhattan distance



# === Main loop ===
running = True
clock = pygame.time.Clock()

current_target = None
path_to_exit = []
step_delay = 150  # milliseconds between moves

last_move_time = pygame.time.get_ticks()

while running:
    sense_environment(robot_row, robot_col, grid, discovered_map)
    draw_grid()

    # Draw all luggage (yellow)
    for (r, c) in luggage_coords:
        pygame.draw.rect(screen, (255, 255, 0), (c * cell_width, r * cell_height, cell_width, cell_height))

    # Draw current path (light blue)
    for (r, c) in path_to_exit:
        pygame.draw.rect(screen, (173, 216, 230, 60), (c * cell_width, r * cell_height, cell_width, cell_height))

    pygame.display.flip()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # === Automatic pathfinding ===
    if not path_to_exit:
        # --- 1. If robot just reached luggage, remove it ---
        if current_target and (robot_row, robot_col) == current_target:
            if current_target in luggage_coords:
                luggage_coords.remove(current_target)
                print(f"🎒 Luggage collected at {current_target}")
            current_target = None

        # --- 2. If luggage remains, go to nearest one ---
        if luggage_coords:
            distances = []
            for lug in luggage_coords:
                path = a_star_search(grid, (robot_row, robot_col), lug)
                if path:
                    distances.append((len(path), path, lug))
            if distances:
                best = min(distances, key=lambda x: x[0])
                path_to_exit = best[1]
                current_target = best[2]
                print(f"➡️ Heading to luggage at {current_target} ({len(path_to_exit)} steps)")

        # --- 3. If all luggage collected, go to nearest exit ---
        else:
            distances = []
            for exit_cell in exit_coords:
                path = a_star_search(grid, (robot_row, robot_col), exit_cell)
                if path:
                    distances.append((len(path), path))
            if distances:
                path_to_exit = min(distances, key=lambda x: x[0])[1]
                print(f"🚪 Heading to nearest exit ({len(path_to_exit)} steps)")
            else:
                path_to_exit = []

    # === 4. Move robot one step every few milliseconds ===
    current_time = pygame.time.get_ticks()
    if path_to_exit and current_time - last_move_time > step_delay:
        next_cell = path_to_exit.pop(0)
        robot_row, robot_col = next_cell
        last_move_time = current_time

    # === 5. End when no path left ===
    if not path_to_exit and not luggage_coords:
        print("✅ Robot reached final destination! Simulation complete.")
        running = False

    clock.tick(60)



pygame.quit()
