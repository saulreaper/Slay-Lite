# Slay-Lite AI — Engineering Specification v2
### Handoff Document for AI Coding Agent

---

## 0. Project Contract

**One entry point, one main file, self-contained.**

```
slay_lite_ai.py      ← entire implementation (~800 lines)
slay_agent.pt        ← auto-generated checkpoint (do not commit)
requirements.txt     ← pinned deps
README.md            ← user-facing run guide
```

**Dependencies (exact versions):**
```
torch>=2.0.0
numpy>=1.24.0
pygame>=2.4.0
matplotlib>=3.7.0
```
`matplotlib` is used only to render sparkline plots onto a Pygame surface via `fig.canvas.draw()`. No display needed for headless training.

**Colab guard** — top of file:
```python
import os
HEADLESS = os.environ.get("SLAY_HEADLESS", "0") == "1"
# Set automatically when --no-gui flag is passed
```

---

## 1. Constants Block (top of file, all configurable)

```python
# Board
N            = 6          # Grid dimension (NxN). Change to 8 for larger board.
NUM_CHANNELS = 5          # Observation channels
MAX_TURNS    = 200        # Max half-turns per game before draw

# Economy
STARTING_GOLD     = 10
INCOME_PER_TILE   = 1     # Gold per owned tile per turn
PEASANT_COST      = 10
KNIGHT_COST       = 20
PEASANT_UPKEEP    = 2
KNIGHT_UPKEEP     = 6
UPGRADE_COST      = 10    # Knight_cost - Peasant_cost

# Actions
A_END_TURN  = 1
A_BUY       = 2 * N * N   # tier ∈ {1,2}, (x,y) ∈ NxN
A_MOVE      = N * N * 4   # (x,y) ∈ NxN, direction ∈ {0,1,2,3} = Up/Down/Left/Right
A_UPGRADE   = N * N
ACTION_SIZE = A_END_TURN + A_BUY + A_MOVE + A_UPGRADE  # = 253 for N=6

# Training
REPLAY_BUFFER_SIZE = 50_000
BATCH_SIZE         = 512
LEARNING_RATE      = 3e-4
GAMMA              = 0.99
GRAD_CLIP          = 0.5
ENTROPY_COEFF      = 0.01
VALUE_COEFF        = 0.5
OPPONENT_UPDATE_THRESHOLD = 0.55   # Win rate needed before freezing new opponent copy
EVAL_EVERY_N_EPOCHS       = 10
EVAL_GAMES                = 100
CHECKPOINT_EVERY          = 50     # epochs
GAMES_PER_EPOCH           = 200

# Rewards
R_TILE_CAPTURED   =   1
R_UNIT_KILLED     =  10
R_WIN             = 100
R_UNIT_STARVED    =  -5
R_UNIT_LOST       = -10
R_LOSE            = -100

# GUI
WINDOW_W          = 1280
WINDOW_H          = 800
PANEL_LEFT_W      = 280
PANEL_RIGHT_W     = 320
FPS               = 60
WATCH_SPEEDS      = [0.1, 0.25, 0.5, 1.0, 2.0]  # seconds per move in continuous watch mode
```

---

## 2. Action Encoding / Decoding

Every action is a single integer in `[0, ACTION_SIZE)`.

```python
def encode_action(action_type: str, **kwargs) -> int:
    """
    action_type = "end_turn"
        returns 0

    action_type = "buy"
        kwargs: tier: int (1 or 2), x: int, y: int
        offset = 1 + (tier-1)*N*N + x*N + y

    action_type = "move"
        kwargs: x: int, y: int, direction: int (0=Up,1=Down,2=Left,3=Right)
        offset = 1 + A_BUY + (x*N + y)*4 + direction

    action_type = "upgrade"
        kwargs: x: int, y: int
        offset = 1 + A_BUY + A_MOVE + x*N + y
    """

def decode_action(action_idx: int) -> tuple[str, dict]:
    """
    Returns (action_type, kwargs_dict).
    Inverse of encode_action.
    E.g. decode_action(0) -> ("end_turn", {})
         decode_action(5) -> ("buy", {"tier": 1, "x": 0, "y": 4})
    """
```

---

## 3. Data Structures

### 3.1 GameState (plain dataclass, no torch)

```python
@dataclass
class GameState:
    board_owner:  np.ndarray   # shape (N, N), dtype int8,  values: 0=neutral, 1=playerA, 2=playerB
    board_units:  np.ndarray   # shape (N, N), dtype int8,  values: 0=none, 1=peasant, 2=knight
    board_terr:   np.ndarray   # shape (N, N), dtype int16, flood-fill territory IDs (recomputed each step)
    gold:         list[int]    # [gold_A, gold_B]
    current_player: int        # 1 or 2
    turn_count:   int          # half-turns elapsed
    done:         bool
    winner:       int          # 0 = not done, 1 = player A, 2 = player B, -1 = draw
```

### 3.2 Transition (stored in replay buffer)

```python
@dataclass
class Transition:
    state:      np.ndarray   # shape (5, N, N), float32, the observation tensor
    action:     int
    reward:     float
    next_state: np.ndarray   # shape (5, N, N), float32
    done:       bool
    valid_mask: np.ndarray   # shape (ACTION_SIZE,), bool — valid actions from `state`
```

### 3.3 TrainingStats (shared between threads, protected by Lock)

```python
@dataclass
class TrainingStats:
    epoch:            int   = 0
    games_played:     int   = 0
    win_rate_history: list  = field(default_factory=list)   # one float per eval
    loss_history:     list  = field(default_factory=list)   # one float per update
    policy_loss_hist: list  = field(default_factory=list)
    value_loss_hist:  list  = field(default_factory=list)
    avg_game_length:  float = 0.0
    current_win_rate: float = 0.0
    last_game_replay: list  = field(default_factory=list)   # list[GameState] of last game
    elapsed_seconds:  float = 0.0
    status_message:   str   = "Idle"
```

### 3.4 ReplayBuffer

```python
class ReplayBuffer:
    def __init__(self, capacity: int = REPLAY_BUFFER_SIZE): ...
    def push(self, transition: Transition) -> None: ...
    def sample(self, batch_size: int) -> list[Transition]: ...
    def __len__(self) -> int: ...
    # Internally: collections.deque(maxlen=capacity)
```

---

## 4. GameEnv Class (full interface)

```python
class GameEnv:
    def __init__(self, n: int = N): ...

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Resets board. Places 4 tiles per player at corner clusters.
        Player A: top-left 2x2. Player B: bottom-right 2x2.
        Returns (obs_tensor, valid_mask).
        obs_tensor shape: (5, N, N), float32
        valid_mask shape: (ACTION_SIZE,), bool
        """

    def step(self, action_idx: int) -> tuple[np.ndarray, float, bool, np.ndarray]:
        """
        Applies action, runs economy, checks win condition.
        Returns (next_obs, reward, done, next_valid_mask).
        reward is from the perspective of the player who just moved.
        """

    def get_obs(self) -> np.ndarray:
        """
        Converts GameState → float32 tensor (5, N, N).
        Channel 0: tiles owned by current_player (1=yes)
        Channel 1: tiles owned by opponent (1=yes)
        Channel 2: neutral tiles (1=yes)
        Channel 3: unit tier on each tile (0/1/2), normalized to [0,1]
        Channel 4: territory ID, normalized by N*N to [0,1]
        NOTE: always from perspective of current_player, not absolute player 1/2.
        """

    def get_valid_mask(self) -> np.ndarray:
        """
        Returns bool array shape (ACTION_SIZE,).
        True = action is legal for current_player right now.
        END_TURN is always True.
        BUY: valid if current_player has enough gold AND target tile is owned or adjacent-to-owned.
        MOVE: valid if (x1,y1) has a unit owned by current_player AND destination is in-bounds and not occupied by equal/higher tier.
        UPGRADE: valid if tile has a Peasant owned by current_player AND gold >= UPGRADE_COST.
        """

    def clone(self) -> 'GameEnv':
        """Deep copy for watch/play mode without touching training state."""

    # ── Internal helpers (private, prefixed _) ────────────────────────
    def _run_economy(self) -> float:
        """
        Called at start of each player's turn.
        1. Compute income = sum(tiles owned by current_player)
        2. Add income to gold[current_player]
        3. For each territory owned by current_player:
           a. Compute territory_upkeep = peasants*PEASANT_UPKEEP + knights*KNIGHT_UPKEEP
           b. Compute territory_income = tiles in territory
           c. If territory_upkeep > territory_income → delete all units in that territory
        Returns starvation_penalty (negative float) based on units lost.
        """

    def _flood_fill(self) -> None:
        """
        BFS/DFS from each unvisited tile.
        Assigns consecutive integer IDs to board_terr.
        Must run after every step() that changes ownership.
        Tiles of different owners are never in the same territory.
        """

    def _check_split(self, changed_tile: tuple[int,int]) -> None:
        """
        After a capture at changed_tile, rerun _flood_fill.
        For any territory that was split: remove units from the smaller fragment.
        If two fragments are equal size: remove units from the one farther from the capturing unit.
        """

    def _check_win(self) -> None:
        """Sets self.state.done and self.state.winner."""
```

---

## 5. SlayNet Class

```python
class SlayNet(nn.Module):
    def __init__(self, n: int = N, action_size: int = ACTION_SIZE):
        super().__init__()
        self.conv_body = nn.Sequential(
            nn.Conv2d(NUM_CHANNELS, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.fc = nn.Linear(64 * n * n, 256)
        self.policy_head = nn.Linear(256, action_size)
        self.value_head  = nn.Linear(256, 1)

    def forward(
        self,
        x: torch.Tensor,          # shape (batch, NUM_CHANNELS, N, N)
        mask: torch.Tensor = None  # shape (batch, ACTION_SIZE), bool, True=valid
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          policy: (batch, ACTION_SIZE) — softmax probabilities, invalid actions = 0
          value:  (batch, 1)           — tanh estimate of outcome in [-1, 1]
        Masking: before softmax, set logits[~mask] = -1e9
        """

    def save(self, path: str) -> None:
        """torch.save({'model': self.state_dict(), 'n': self.n, 'action_size': self.action_size}, path)"""

    @staticmethod
    def load(path: str) -> 'SlayNet':
        """Load checkpoint. Returns SlayNet with weights restored."""
```

---

## 6. Application State Machine

The app has exactly six states. All state transitions go through a single `AppState` enum.

```
                     ┌──────────────────────────────────────┐
                     ▼                                        │
               [IDLE / MENU]                                  │
              /      |      \                                  │
    btn:Train  btn:Watch  btn:Play                            │
         │          │          │                              │
    [TRAINING]  [WATCHING]  [PLAYING]                        │
         │          │          │                              │
  pause btn    pause btn  (n/a — human                       │
         │          │     controls pace)                      │
    [PAUSED_TRAIN] [PAUSED_WATCH]                            │
         │          │                                         │
    resume btn  resume btn                                    │
         │          │                                         │
    [TRAINING]  [WATCHING]                                    │
         │                                                    │
   Stop / time limit reached ──────────────────────────────►─┘
```

```python
class AppState(Enum):
    IDLE            = "idle"
    TRAINING        = "training"
    PAUSED_TRAIN    = "paused_train"
    WATCHING        = "watching"
    PAUSED_WATCH    = "paused_watch"
    PLAYING         = "playing"
```

---

## 7. Threading Model

**Rule: Pygame must run on the main thread. Training/self-play runs on a daemon background thread.**

```python
import threading

class WorkerThread(threading.Thread):
    """
    Runs training OR self-play (watch mode) in the background.
    Communicates with GUI via shared TrainingStats + threading primitives.
    """
    def __init__(
        self,
        mode: str,                    # "train" or "watch"
        agent: SlayNet,
        opponent: SlayNet,
        stats: TrainingStats,
        stats_lock: threading.Lock,
        pause_event: threading.Event, # clear = paused, set = running
        stop_event: threading.Event,  # set = stop requested
        time_limit_seconds: float,    # 0 = no limit
        target_epochs: int,
    ): ...

    def run(self) -> None:
        """
        Training mode:
          Loop epochs until stop_event is set OR time limit exceeded OR target_epochs reached.
          At top of each epoch: pause_event.wait()  ← blocks here when paused
          After each epoch: acquire stats_lock, update stats, release.
          Every CHECKPOINT_EVERY epochs: save checkpoint.

        Watch mode:
          Play one game, step by step.
          Between each move: pause_event.wait()
          In CONTINUOUS sub-mode: also time.sleep(watch_speed)
          After game ends: wait for stop or next game signal.
        """
```

**Synchronization contract:**
- `pause_event.clear()` → worker blocks at next `pause_event.wait()`
- `pause_event.set()` → worker resumes
- `stop_event.set()` → worker exits run() cleanly after finishing current game
- `stats_lock` → held for < 5ms; never held during network forward pass or game loop

---

## 8. Training Loop (inside WorkerThread.run for mode="train")

```python
def _training_loop(self):
    buffer = ReplayBuffer(REPLAY_BUFFER_SIZE)
    optimizer = torch.optim.Adam(self.agent.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.target_epochs)
    start_time = time.time()

    for epoch in range(self.target_epochs):
        self.pause_event.wait()                  # ← PAUSE POINT
        if self.stop_event.is_set(): break
        if self.time_limit_seconds > 0:
            if time.time() - start_time > self.time_limit_seconds: break

        # 1. Collect games
        trajectories = []
        for _ in range(GAMES_PER_EPOCH):
            traj = self._play_game(self.agent, self.opponent, store_replay=(epoch % 5 == 0))
            trajectories.append(traj)
            for t in traj: buffer.push(t)

        # 2. Update network
        if len(buffer) >= BATCH_SIZE:
            loss, ploss, vloss = self._update(optimizer, buffer)
        scheduler.step()

        # 3. Eval + opponent update
        if epoch % EVAL_EVERY_N_EPOCHS == 0:
            win_rate = self._evaluate(self.agent, self.opponent, EVAL_GAMES)
            if win_rate > OPPONENT_UPDATE_THRESHOLD:
                self.opponent.load_state_dict(copy.deepcopy(self.agent.state_dict()))

        # 4. Write stats (brief lock)
        with self.stats_lock:
            self.stats.epoch = epoch
            self.stats.games_played += GAMES_PER_EPOCH
            self.stats.win_rate_history.append(win_rate if epoch % EVAL_EVERY_N_EPOCHS == 0 else self.stats.current_win_rate)
            self.stats.loss_history.append(loss)
            # ... etc

        # 5. Checkpoint
        if epoch % CHECKPOINT_EVERY == 0:
            self.agent.save("slay_agent.pt")
```

---

## 9. Dashboard — GUI Layout Spec

Window: **1280 × 800 px**. Three vertical panels + title bar.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  SLAY-LITE AI DASHBOARD                                    [v1.0]           │  ← Title bar (40px)
├──────────────┬──────────────────────────────────────┬───────────────────────┤
│              │                                      │                       │
│  CONTROLS    │          BOARD VIEW                  │    METRICS            │
│  (280px)     │          (600px center)              │    (320px)            │
│              │                                      │                       │
│ ─────────    │   [6×6 grid, tiles ~80px each]       │  Games: 0             │
│ Mode:        │                                      │  Epoch: 0 / 500       │
│ [TRAIN]      │   Blue = Player A (agent)            │  Win Rate: --         │
│ [WATCH]      │   Red  = Player B (opponent)         │  ┌──────────────────┐ │
│ [PLAY]       │   Gray = Neutral                     │  │  win rate chart  │ │
│              │   ● = Peasant  ♞ = Knight            │  │  (sparkline)     │ │
│ ─────────    │                                      │  └──────────────────┘ │
│ Train Time:  │   Gold A: 10   Gold B: 10            │                       │
│ [15 min ▼]   │   Turn: 0                            │  Loss: --             │
│              │                                      │  ┌──────────────────┐ │
│ Epochs:      │   ── Status bar ──────────────────   │  │  loss chart      │ │
│ [500    ▼]   │   "Training... epoch 12/500"         │  │  (sparkline)     │ │
│              │                                      │  └──────────────────┘ │
│ ─────────    │                                      │                       │
│ [▶ START ]   │                                      │  Avg Game Len: --     │
│ [⏸ PAUSE ]   │                                      │  Last Update: --      │
│ [⏹ STOP  ]   │                                      │                       │
│              │                                      │  ─────────────────    │
│ ─────────    │                                      │  Watch Speed:         │
│ Watch Mode:  │                                      │  [0.5s ▼]             │
│ [⏮ STEP  ]   │                                      │                       │
│ [▶ CONT. ]   │                                      │  [SAVE CHECKPOINT]    │
│              │                                      │  [LOAD CHECKPOINT]    │
│ ─────────    │                                      │                       │
│ [▶ PLAY vs   │                                      │                       │
│    AI     ]  │                                      │                       │
└──────────────┴──────────────────────────────────────┴───────────────────────┘
```

### Panel Specifications

**Left Panel — Controls (x: 0–280)**

| Widget | Type | Y position | Behavior |
|---|---|---|---|
| Mode label | Label | 60 | Static |
| TRAIN button | Toggle button | 80 | Sets mode; activates on click |
| WATCH button | Toggle button | 115 | Sets mode |
| PLAY button | Toggle button | 150 | Sets mode |
| Train Time dropdown | Dropdown | 210 | Options: 5 min, 15 min, 30 min, 1 hr, No limit |
| Epochs dropdown | Dropdown | 255 | Options: 100, 200, 500, 1000 |
| START button | Button | 310 | Starts WorkerThread; disabled during training |
| PAUSE button | Button | 350 | Calls `pause_event.clear()`; label toggles to RESUME |
| STOP button | Button | 390 | Sets `stop_event`; re-enables START |
| STEP button | Button | 450 | In PAUSED_WATCH: advance one move; calls `pause_event.set()` then immediately `pause_event.clear()` |
| CONTINUOUS button | Button | 490 | In WATCHING: sets continuous flag; PAUSE stops it |
| PLAY vs AI button | Button | 545 | Transitions to PLAYING state |

**Center Panel — Board (x: 280–880)**

Board grid is centered in the panel. For N=6: tile_size = 80px, total board = 480×480px, centered with 60px margin.

Each tile renders:
- Background color: `(70, 130, 180)` for player A, `(200, 60, 60)` for player B, `(160, 160, 160)` for neutral
- Territory outline: 2px colored border matching territory color (cycle through 8 colors by territory ID % 8)
- Unit icon: filled circle (radius 12) for Peasant, Unicode ♞ char (font size 24) for Knight
- Selected tile highlight: yellow 3px border (in PLAYING mode)

Gold/turn indicator: two text labels below the grid.
Status bar: single text line at the bottom of the panel.

**Right Panel — Metrics (x: 960–1280)**

Sparklines rendered with matplotlib `Figure(figsize=(3, 1.5), dpi=72)` → converted to Pygame surface via `pygame.image.frombuffer`.
Redraw metrics panel every 2 seconds (or immediately when stats update).

---

## 10. Human Play Mode (PLAYING state)

When the user clicks PLAY vs AI:
1. Instantiate a fresh `GameEnv` (or load current game state from last watch replay)
2. Human is Player A, trained agent is Player B
3. Input handling:
   - **Click tile with own unit** → select it (yellow highlight)
   - **Click adjacent tile with selection active** → attempt MOVE action
   - **Right-click own tile with Peasant** → UPGRADE (if affordable)
   - **Press B** → opens buy overlay (small panel showing Peasant cost / Knight cost, click tile to place)
   - **Press Enter or click END TURN button** → END_TURN action, agent responds
4. After agent moves, board re-renders. Repeat.
5. On game over: show overlay ("You win!" / "AI wins!"), offer Rematch or Back to Dashboard

---

## 11. Watch Mode — AI vs AI

Two sub-modes toggled by STEP / CONTINUOUS buttons:

**STEP mode (PAUSED_WATCH state):**
- Worker is paused before every move
- User clicks STEP → worker executes one move → worker pauses again
- Board updates after each step

**CONTINUOUS mode (WATCHING state):**
- Worker runs; sleeps `watch_speed` seconds between moves
- Selected speed from dropdown (0.1s / 0.25s / 0.5s / 1.0s / 2.0s)
- PAUSE button freezes mid-game

In both modes, the last completed game's state sequence is stored in `stats.last_game_replay` as a `list[np.ndarray]` (one obs tensor per step). The board panel shows the current step from this sequence.

---

## 12. Checkpoint Schema

```python
# Save format (torch.save):
{
    "model_state":    agent.state_dict(),         # dict
    "opponent_state": opponent.state_dict(),       # dict
    "optimizer_state": optimizer.state_dict(),     # dict
    "stats":          dataclasses.asdict(stats),   # dict
    "epoch":          epoch,                        # int
    "n":              N,                            # int
    "action_size":    ACTION_SIZE,                  # int
    "timestamp":      datetime.now().isoformat(),   # str
}
```

Auto-save path: `slay_agent.pt` (overwritten each checkpoint).
Manual save from dashboard writes `slay_agent_epoch{N}.pt`.

---

## 13. CLI Flags (argparse)

```
python slay_lite_ai.py [OPTIONS]

  --mode          {dashboard|train|play}   Default: dashboard
                  dashboard = launch full GUI
                  train     = headless training (no Pygame)
                  play      = launch directly into human vs AI

  --no-gui        Alias for --mode train. Forces HEADLESS=1.
  --epochs        INT     Target epochs. Default: 500
  --time          FLOAT   Training time limit in minutes. Default: 0 (no limit)
  --load          PATH    Load checkpoint before starting. Default: slay_agent.pt if exists
  --n             INT     Board size. Default: 6
  --watch-speed   FLOAT   Seconds per move in continuous watch. Default: 0.5
```

---

## 14. Colab Usage

```bash
# 1. Upload slay_lite_ai.py to Colab
# 2. Install deps
!pip install torch numpy pygame matplotlib

# 3. Headless training (no display needed)
!python slay_lite_ai.py --no-gui --epochs 300 --time 25

# 4. Download checkpoint
from google.colab import files
files.download('slay_agent.pt')

# 5. On local machine: run with GUI
python slay_lite_ai.py --mode dashboard --load slay_agent.pt
```

---

## 15. Implementation Order (Suggested for Coding Agent)

Build and test each section before moving to the next:

1. `constants` block + `encode_action` / `decode_action`
2. `GameState` dataclass
3. `GameEnv`: `reset()`, `get_obs()`, `_flood_fill()` only — test that flood-fill labels tiles correctly
4. `GameEnv`: `get_valid_mask()` — test that exactly legal actions return True
5. `GameEnv`: `step()` + `_run_economy()` + `_check_split()` + `_check_win()` — play 10 random games and verify no crashes
6. `SlayNet` — confirm forward pass shapes
7. `ReplayBuffer` + `compute_returns()`
8. `_play_game()` helper — runs one full game, returns list[Transition]
9. `_update()` helper — one gradient step, returns (total_loss, policy_loss, value_loss)
10. `_evaluate()` helper — returns win rate float
11. `WorkerThread` with `mode="train"` — run 10 epochs headless, confirm loss decreases
12. CLI `--no-gui` path end-to-end
13. `Dashboard` class: window init, three-panel layout (static, no interactivity yet)
14. Board rendering function
15. Sparkline rendering via matplotlib-to-surface
16. Button / dropdown widgets
17. State machine + event handling
18. `WorkerThread` wiring to GUI (pause/stop/stats)
19. Human PLAY mode
20. Watch STEP / CONTINUOUS mode
21. Save / Load from dashboard
22. Polish: status messages, error handling, Colab guard

---

## 16. Known Edge Cases (must handle)

| Case | Required Behavior |
|---|---|
| Player has gold < PEASANT_COST | BUY actions for that player = all False in valid_mask |
| All actions invalid except END_TURN | Agent forced to END_TURN |
| Territory becomes size 0 after split | Trigger win check immediately |
| Max turns reached with both players alive | `winner = -1` (draw); give reward 0 to both |
| Agent saves to `.pt` during training pause | Acquire stats_lock before writing checkpoint |
| Pygame window closed during training | Set stop_event, join worker thread, then exit |
| Loading checkpoint from different N | Raise ValueError with clear message |

---

## 17. Evaluation Metrics (for report)

After training, run automatically and print to stdout:

```
Evaluating vs random agent (500 games)...   Win rate: XX%
Evaluating vs greedy agent (500 games)...   Win rate: XX%
Average game length (last 1000 training games): XX turns
Final policy entropy: X.XX nats
Value loss convergence: X.XXXX
```

Greedy agent: always picks the action that captures the most enemy tiles this turn; otherwise END_TURN.
Random agent: picks uniformly from valid_mask.
