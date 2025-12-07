import pygame
import sys
import heapq
import random
import time
import csv
import os

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
TILE = 24
COLS = 21
ROWS = 21
WIDTH = COLS * TILE
HEIGHT = ROWS * TILE
FPS = 10
GHOST_TICK = 3

WALL_COLOR = (0, 0, 150)
BG_COLOR = (0, 0, 0)
TEXT_COLOR = (255, 255, 255)
SELECT_COLOR = (255, 255, 0)

PAC_COLOR = (255, 255, 0)
GHOST1_COLOR = (255, 255, 0)
GHOST2_COLOR = (0, 255, 255)
GHOST3_COLOR = (255, 0, 0)
COINS_COLOR = (255, 200, 0)

SLOW_COLOR = (120, 160, 255)
CAGE_COLOR = (180, 120, 255)

# -------------------------------------------------
# MAP
# -------------------------------------------------
MAP = [
"XXXXXXXXXXXXXXXXXXXXX",
"X.........O.........X",
"X.XXX.XXX.X.XXX.XXX.X",
"X....S.........S....X",
"X.XXX.X.XXXXX.X.XXX.X",
"X.....X...X...X.....X",
"X.XXX.XXX.X.XXX.XXX.X",
"XO....XSA.B.CSX....OX",
"X.XXX.X XXXXX X.XXX.X",
"X.........X.........X",
"X.XXX.XXX.X.XXX.XXX.X",
"X...X.....P.....X...X",
"XXX.X.X.XXXXX.X.X.XXX",
"X.....X...O...X.....X",
"X.XXX.XXXX.XXXX.XX.X",
"X....S.........S....X",
"X.XXX.XXX.X.XXX.XXX.X",
"X.........O.........X",
"XXXXXXXXXXXXXXXXXXXXX",
]

# Fix map padding
if len(MAP) < ROWS:
    pad = (ROWS - len(MAP)) // 2
    MAP = ["X" * COLS] * pad + MAP + ["X" * COLS] * (ROWS - len(MAP) - pad)
MAP = [row.ljust(COLS, 'X')[:COLS] for row in MAP]

# -------------------------------------------------
# UTILITIES
# -------------------------------------------------
def is_wall(mapdata, x, y):
    if 0 <= y < len(mapdata) and 0 <= x < len(mapdata[0]):
        return mapdata[y][x] == 'X'
    return True

# Collect debuff tiles
debuff_slow = set()
debuff_cage = set()
for y, row in enumerate(MAP):
    for x, ch in enumerate(row):
        if ch == "S":
            debuff_slow.add((x, y))
        elif ch == "O":
            debuff_cage.add((x, y))

# -------------------------------------------------
# Pathfinding instrumentation: CSV logging helpers
# -------------------------------------------------
CSV_FILE = "pathfinding_stats.csv"
CSV_HEADER = ["timestamp", "algorithm", "ghost_id", "start", "goal","exec_ms", "nodes_explored", "path_length", "consistent"]

def init_csv():
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["algorithm", "execution_time", "nodes_visited", "path_length"])
        print("CSV dibuat:", CSV_FILE)

def save_to_csv(algorithm, exec_time, nodes, path_len):
    with open(CSV_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([algorithm, exec_time, nodes, path_len])

def run_pathfinding(algorithm_name, pathfinding_func, start, goal, grid):
    init_csv()

    start_time = time.time()
    path, visited_nodes = pathfinding_func(start, goal, grid)
    exec_time = time.time() - start_time

    path_length = len(path)

    # simpan ke CSV
    save_to_csv(algorithm_name, exec_time, len(visited_nodes), path_length)

    print(f"Hasil {algorithm_name} disimpan ke CSV.")
    return path
_prev_paths = {}

def log_pathfinding(algo, ghost_id, start, goal, exec_ms, nodes_explored, path):

    if ghost_id == "g2":
        return True
    # --- Konsistensi ---
    key = (algo, start, goal)
    prev = _prev_paths.get(key)
    consistent = (prev == path)
    _prev_paths[key] = path

    # --- Panjang path ---
    path_length = len(path)

    # --- Buat file jika belum ada ---
    file_exists = os.path.exists(CSV_FILE)

    try:
        with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            # tulis header pertama kali
            if not file_exists:
                writer.writerow(CSV_HEADER)

            # tulis data
            writer.writerow([
                time.time(), algo, ghost_id, start, goal,
                round(exec_ms * 1000, 4),
                nodes_explored, path_length, int(consistent)
            ])

    except Exception as e:
        print("[CSV ERROR]", e, flush=True)

    return consistent

# -------------------------------------------------
# A* PATHFINDING (instrumented wrapper and inner)
# -------------------------------------------------
def instrumented_paths(mapdata, start, goal, ghost_id="g?"):
    """
    Wrapper for A*. Returns (path_list, nodes_explored, exec_seconds).
    - path_list: full path including start and goal (or [] if no path)
    """
    t0 = time.perf_counter()

    # We'll instrument by counting how many nodes we pop from the heap
    def heuristic(a, b):
        return abs(a[0]-b[0]) + abs(a[1]-b[1])

    open_set = [(heuristic(start, goal), 0, start, None)]
    came_from = {}
    gscore = {start: 0}
    heapq.heapify(open_set)

    nodes_explored = 0

    while open_set:
        f, g, current, parent = heapq.heappop(open_set)
        nodes_explored += 1  # popped -> explored

        if current in came_from:
            continue
        came_from[current] = parent

        if current == goal:
            path = []
            while current is not None:
                path.append(current)
                current = came_from[current]
            path = list(reversed(path))
            exec_s = time.perf_counter() - t0
            # log and return
            log_pathfinding("astar", ghost_id, start, goal, exec_s, nodes_explored, path)
            return path, nodes_explored, exec_s

        x, y = current
        for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            nx, ny = x+dx, y+dy
            if is_wall(mapdata, nx, ny):
                continue
                # ---- COST MODIFIER: penalti trap ----
            tile_cost = 1
            if (nx, ny) in debuff_slow:
                tile_cost += 3      # slow trap lebih mahal
            elif (nx, ny) in debuff_cage:
                tile_cost += 5      # cage trap paling mahal
            ng = g + tile_cost
            if (nx, ny) not in gscore or ng < gscore[(nx, ny)]:
                gscore[(nx, ny)] = ng
                fscore = ng + heuristic((nx, ny), goal)
                heapq.heappush(open_set, (fscore, ng, (nx, ny), current))

    exec_s = time.perf_counter() - t0
    log_pathfinding("astar", ghost_id, start, goal, exec_s, nodes_explored, [])
    return [], nodes_explored, exec_s

# -------------------------------------------------
# DIJKSTRA (instrumented wrapper)
# -------------------------------------------------
def instrumented_dijkstra(mapdata, start, goal, ghost_id="g?"):
    """
    Wrapper for Dijkstra.
    Returns (path_list_excluding_start, nodes_explored, exec_seconds)
    - For compatibility with existing game code, path returned is a list of tiles to step to next,
      where path[0] is the immediate next tile (i.e., does NOT include start). If no path, returns [].
    """
    t0 = time.perf_counter()

    sx, sy = start
    gx, gy = goal

    pq = [(0, (sx, sy))]
    dist = {(sx, sy): 0}
    parent = {}

    nodes_explored = 0

    while pq:
        cost, (x, y) = heapq.heappop(pq)
        nodes_explored += 1

        if (x, y) == (gx, gy):
            # reconstruct full path including start
            full_path = []
            cur = (gx, gy)
            while cur != (sx, sy):
                full_path.append(cur)
                cur = parent[cur]
            full_path.reverse()
            # game expects path excluding start (so full_path[0] is first step)
            exec_s = time.perf_counter() - t0
            log_pathfinding("dijkstra", ghost_id, start, goal, exec_s, nodes_explored, full_path)
            return full_path, nodes_explored, exec_s

        for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            nx, ny = x+dx, y+dy
            if is_wall(mapdata, nx, ny):
                continue

            new_cost = cost + 1
            if (nx, ny) not in dist or new_cost < dist[(nx, ny)]:
                dist[(nx, ny)] = new_cost
                parent[(nx, ny)] = (x, y)
                heapq.heappush(pq, (new_cost, (nx, ny)))

    exec_s = time.perf_counter() - t0
    log_pathfinding("dijkstra", ghost_id, start, goal, exec_s, nodes_explored, [])
    return [], nodes_explored, exec_s

# -------------------------------------------------
# MENU
# -------------------------------------------------
def show_how_to_play(screen, font):
    while True:
        screen.fill((0, 0, 0))
        lines = [
            "Controls:",
            "- Arrow Keys / WASD : Player Move",
            "- ESC : Quit game/Back to Menu",
            "Rules:",
            "- Kumpulkan semua coin untuk menang",
            "- Jika tertangkap Ghost, player kalah",
            "- Ghost Segitiga akan selalu",
            "  mengejar pemain,",
            "- Ghost kubus, akan mengejar coin",
            "  dan mengejar player",
            "  jika player dekat",        
            "- Hati-Hati terhadap TRAP slow",
            "  dan cage yang berdurasi 2.5 detik"
        ]

        y = 60
        for line in lines:
            text = font.render(line, True, TEXT_COLOR)
            screen.blit(text, (40, y))
            y += 35

        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return


def show_menu(screen, font):
    options = ["EASY", "MEDIUM", "HARD", "HOW TO PLAY", "EXIT"]
    selected = 0

    while True:
        screen.fill((0, 0, 0))

        title = font.render("PACMAN LITE - MENU", True, TEXT_COLOR)
        screen.blit(title, (WIDTH//2 - 140, 80))

        for i, opt in enumerate(options):
            color = SELECT_COLOR if i == selected else TEXT_COLOR
            text = font.render(opt, True, color)
            screen.blit(text, (WIDTH//2 - 40, 160 + i*40))

        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_UP:
                    selected = (selected - 1) % len(options)
                elif event.key == pygame.K_DOWN:
                    selected = (selected + 1) % len(options)
                elif event.key == pygame.K_RETURN:
                    choice = options[selected]
                    if choice in ("EASY", "MEDIUM", "HARD"):
                            return choice
                    elif choice == "HOW TO PLAY":
                        show_how_to_play(screen, font)
                    elif choice == "EXIT":
                        pygame.quit(); sys.exit()
                elif event.key == pygame.K_ESCAPE:
                    pygame.quit(); sys.exit()

# -------------------------------------------------
# MAIN GAME LOOP (with freeze-start)
# -------------------------------------------------
def run_game(level):
    global MAP, FPS, GHOST_TICK
    STATE_MENU = 0
    STATE_GAME = 1
    STATE_HTP = 2   # How To Play
    current_state = STATE_MENU

    def draw_how_to_play(screen, font):
        screen.fill((0, 0, 0))

        lines = [
            "HOW TO PLAY",
            "",
            "Controls:",
            "- Arrow Keys : Move Pacman",
            "- ESC : Pause / Exit / Restart",
            "",
            "Rules:",
            "- Kumpulkan semua coin untuk menang",
            "- Hindari Ghost",
            "- Ghost dapat berubah mode chase dan roam",
            "",
            "Press ESC to return to menu"
        ]

        y = 80
        for line in lines:
            text = font.render(line, True, (255, 255, 255))
            screen.blit(text, (40, y))
            y += 40


    # Difficulty
    if level == "EASY":
        GHOST2_ACTIVE = False
        GHOST3_ACTIVE = False
        CHASE_RADIUS = 7
        GHOST_TICK = 5

    elif level == "MEDIUM":
        GHOST2_ACTIVE = False
        GHOST3_ACTIVE = True
        CHASE_RADIUS = 5
        GHOST_TICK = 4

    else:  # HARD
        GHOST2_ACTIVE = True
        GHOST3_ACTIVE = True
        CHASE_RADIUS = 5
        GHOST_TICK = 3

    # Spawn objects
    coins = set()
    player_pos = None
    ghost1_pos = None
    ghost2_pos = None
    ghost3_pos = None

    # Scan map for objects
    for y, row in enumerate(MAP):
        for x, ch in enumerate(row):
            if ch == '.':
                coins.add((x, y))
            elif ch == 'P':
                player_pos = (x, y)
            elif ch == 'A':
                ghost1_pos = (x, y)
            elif ch == 'B':
                ghost2_pos = (x, y)
            elif ch == 'C':
                ghost3_pos = (x, y)

    # Remove spawn labels from map (replace with floor)
    MAP[:] = [
        row.replace('A',' ').replace('B',' ').replace('C',' ')
        for row in MAP
    ]

    # Default player pos fallback
    if player_pos is None:
        player_pos = (COLS // 2, ROWS // 2)

    # Fallback spawn avoiding player & other ghosts
    def find_first_floor(exclude_positions=()):
        for yy, row in enumerate(MAP):
            for xx, ch in enumerate(row):
                if ch != 'X' and (xx, yy) not in exclude_positions:
                    return (xx, yy)
        return None

    # Fix ghost1
    if ghost1_pos is None:
        ghost1_pos = find_first_floor(exclude_positions=(player_pos,))

    # Fix ghost2
    if ghost2_pos is None and GHOST2_ACTIVE:
        ghost2_pos = find_first_floor(exclude_positions=(player_pos, ghost1_pos))

    # Fix ghost3 — ensure not spawn on player
    if ghost3_pos is None and GHOST3_ACTIVE:
        ghost3_pos = find_first_floor(exclude_positions=(player_pos, ghost1_pos, ghost2_pos))

    # Extra guard: if by any chance equal, re-find
    if ghost3_pos == player_pos:
        ghost3_pos = find_first_floor(exclude_positions=(player_pos, ghost1_pos, ghost2_pos))

    ghost2_visited = set()

    # ====== Debuff timers ======
    player_slow_until = player_caged_until = 0
    ghost1_slow_until = ghost1_caged_until = 0
    ghost2_slow_until = ghost2_caged_until = 0
    ghost3_slow_until = ghost3_caged_until = 0
    player_last_move_time = 0

    # Debuff application
    def apply_debuff_to(entity, pos):
        nonlocal player_slow_until, player_caged_until
        nonlocal ghost1_slow_until, ghost1_caged_until
        nonlocal ghost2_slow_until, ghost2_caged_until
        nonlocal ghost3_slow_until, ghost3_caged_until

        x, y = pos
        now = pygame.time.get_ticks()

        if (x,y) in debuff_slow:
            if entity=='player': player_slow_until = now+2500
            elif entity=='g1': ghost1_slow_until = now+2500
            elif entity=='g2': ghost2_slow_until = now+2500
            elif entity=='g3': ghost3_slow_until = now+2500

        if (x,y) in debuff_cage:
            if entity=='player': player_caged_until = now+2500
            elif entity=='g1': ghost1_caged_until = now+2500
            elif entity=='g2': ghost2_caged_until = now+2500
            elif entity=='g3': ghost3_caged_until = now+2500

    def try_move(pos, dir):
        x,y = pos
        dx,dy = dir
        nx,ny = x+dx, y+dy
        return pos if is_wall(MAP,nx,ny) else (nx,ny)

    def nearest_coin_for_ghost2(start):
        available = [c for c in coins if c not in ghost2_visited]
        if not available:
            ghost2_visited.clear()
            available = list(coins)
        if not available:
            return None
        return min(available, key=lambda c: abs(c[0]-start[0])+abs(c[1]-start[1]))

    score = 0
    last_score_decrease_time = pygame.time.get_ticks()
    frame_count = 0
    game_over = False
    win = False

    # ---------- NEW: freeze-start flag ----------
    game_started = False

    # ============================
    # GAME LOOP
    # ============================
    while True:

        # -- EVENTS --
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()

        # -------------------------
        # PLAYER INPUT & MOVEMENT (always allowed; first move starts game)
        # -------------------------
        if not (game_over or win):
            keys = pygame.key.get_pressed()
            move_dir = None
            if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                move_dir = (-1,0)
            elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                move_dir = (1,0)
            elif keys[pygame.K_UP] or keys[pygame.K_w]:
                move_dir = (0,-1)
            elif keys[pygame.K_DOWN] or keys[pygame.K_s]:
                move_dir = (0,1)
        else:
            move_dir = None

        now = pygame.time.get_ticks()

        # CAGE stops player movement
        if now < player_caged_until:
            move_dir = None
        else:
            # SLOW effect enforces cooldown between moves
            if now < player_slow_until:
                if now - player_last_move_time < 300:
                    move_dir = None

        moved = False
        if move_dir:
            new_pos = try_move(player_pos, move_dir)
            if new_pos != player_pos:
                player_pos = new_pos
                player_last_move_time = now
                apply_debuff_to('player', player_pos)
                moved = True
                if player_pos in coins:
                    coins.remove(player_pos)
                    score += 10
                    if not coins:
                        win = True

        # If player just moved, start the game (unfreeze)
        if moved and not game_started:
            game_started = True

        # -------------------------
        # Only update timers/AI/score after game_started True
        # -------------------------
        if not game_over and not win and game_started:
            # Score decay
            ct = pygame.time.get_ticks()
            if ct - last_score_decrease_time >= 1000:
                score -= 1
                last_score_decrease_time = ct

            # ------------------------
            # GHOST 1 (A*)
            # ------------------------
            g1_tick = GHOST_TICK
            if now < ghost1_slow_until: g1_tick += 2
            if now < ghost1_caged_until: g1_tick = 999999

            if frame_count % g1_tick == 0:
                # instrumented A*
                path1, nodes1, t1 = instrumented_paths(MAP, ghost1_pos, player_pos, ghost_id="g1")
                if len(path1) >= 2:
                    ghost1_pos = path1[1]
                    apply_debuff_to('g1', ghost1_pos)
                if ghost1_pos == player_pos:
                    game_over = True

            # ------------------------
            # GHOST 2 (A*)
            # ------------------------
            if GHOST2_ACTIVE and ghost2_pos is not None:
                g2_tick = GHOST_TICK + 1
                if now < ghost2_slow_until: g2_tick += 2
                if now < ghost2_caged_until: g2_tick = 999999

                if frame_count % g2_tick == 0:
                    dist_to_player = abs(ghost2_pos[0] - player_pos[0]) + abs(ghost2_pos[1] - player_pos[1])
                    chasing_player = dist_to_player <= CHASE_RADIUS

                    if chasing_player:
                        target = player_pos
                    else:
                        target = nearest_coin_for_ghost2(ghost2_pos)

                    if target:
                        path2, nodes2, t2 = instrumented_paths(MAP, ghost2_pos, target, ghost_id="g2")

                        if path2 and len(path2) >= 2:

                            next_step = path2[1]
                            ghost2_pos = next_step
                            apply_debuff_to('g2', ghost2_pos)

                            # Jika mengejar coin & mencapai coin → tandai visited
                            if not chasing_player and ghost2_pos in coins:
                                ghost2_visited.add(ghost2_pos)
                        if ghost2_pos == player_pos:
                            game_over = True

            # ------------------------
            # GHOST 3 (DIJKSTRA)
            # ------------------------
            if GHOST3_ACTIVE and ghost3_pos is not None:
                g3_tick = GHOST_TICK
                if now < ghost3_slow_until: g3_tick += 2
                if now < ghost3_caged_until: g3_tick = 999999

                if frame_count % g3_tick == 0:
                    path3, nodes3, t3 = instrumented_dijkstra(MAP, ghost3_pos, player_pos, ghost_id="g3")
                    if len(path3) >= 1:
                        # path3 is list of tiles to step to; path3[0] is next tile
                        ghost3_pos = path3[0]
                        apply_debuff_to('g3', ghost3_pos)
                    if ghost3_pos == player_pos:
                        game_over = True

            frame_count += 1

        # ------------------------
        # DRAW SECTION
        # ------------------------
        screen.fill((0,0,0))

        for y in range(ROWS):
            for x in range(COLS):
                rect = (x*TILE, y*TILE, TILE, TILE)
                if is_wall(MAP,x,y):
                    pygame.draw.rect(screen, WALL_COLOR, rect)
                else:
                    if (x,y) in debuff_slow:
                        pygame.draw.rect(screen, SLOW_COLOR, rect)
                    elif (x,y) in debuff_cage:
                        pygame.draw.rect(screen, CAGE_COLOR, rect)

                    if (x,y) in coins:
                        pygame.draw.circle(screen, COINS_COLOR, (x*TILE+12, y*TILE+12), 4)

        # Player
        px,py = player_pos
        pygame.draw.circle(screen, PAC_COLOR, (px*TILE+12, py*TILE+12), TILE//2-2)

        # Ghost1 (triangle)
        if ghost1_pos:
            gx,gy = ghost1_pos
            cx = gx*TILE + TILE//2
            cy = gy*TILE + TILE//2
            s  = TILE//2 - 2
            tri = [(cx,cy-s),(cx-s,cy+s),(cx+s,cy+s)]
            pygame.draw.polygon(screen, GHOST1_COLOR, tri)

        # Ghost2 (square)
        if GHOST2_ACTIVE and ghost2_pos:
            gx,gy = ghost2_pos
            pygame.draw.rect(screen, GHOST2_COLOR, (gx*TILE+4, gy*TILE+4, TILE-8, TILE-8))

        # Ghost3 (red triangle)
        if GHOST3_ACTIVE and ghost3_pos:
            gx,gy = ghost3_pos
            cx = gx*TILE + TILE//2
            cy = gy*TILE + TILE//2
            s  = TILE//2 - 2
            tri = [(cx-s,cy-s),(cx+s,cy-s),(cx,cy+s)]
            pygame.draw.polygon(screen, GHOST3_COLOR, tri)

        # HUD
        now = pygame.time.get_ticks()
        hud = [
            f"Score: {score}",
#            f"P slow: {max(0,player_slow_until-now)//1000}",
#            f"P cage: {max(0,player_caged_until-now)//1000}"
        ]
        y0 = 8
        for i, ln in enumerate(hud):
            surf = font.render(ln, True, TEXT_COLOR)
            screen.blit(surf, (8, y0 + i*18))

        if game_over:
            over = font.render("GAME OVER", True, (255,50,50))
            screen.blit(over, (WIDTH//2-80, HEIGHT//2 - 20))
            esc = font.render("ESC to quit", True, (50,255,50))
            screen.blit(esc, (WIDTH//2-esc.get_width()//2, HEIGHT//2 + 10))

        if win:
            w = font.render("YOU WIN!", True, (50,255,50))
            screen.blit(w, (WIDTH//2-80, HEIGHT//2))
            esc = font.render("ESC to quit", True, (50,255,50))
            screen.blit(esc, (WIDTH//2-esc.get_width()//2, HEIGHT//2 + 10))

        pygame.display.flip()
        clock.tick(FPS)

        if (game_over or win) and pygame.key.get_pressed()[pygame.K_ESCAPE]:
            pygame.quit()
            sys.exit()

# -------------------------------------------------
# MAIN PROGRAM
# -------------------------------------------------
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("PACMAN MENU")
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 32)

while True:
    level = show_menu(screen, font)
    run_game(level)
