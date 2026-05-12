# Slay-Lite AI

An AlphaZero-style self-play deep reinforcement learning agent for the Slay-Lite board game. Two neural networks train against each other until one can challenge a human player.

---

## Requirements

Python 3.10+ recommended.

```bash
pip install torch numpy pygame matplotlib
```

Or install from the provided file:

```bash
pip install -r requirements.txt
```

---

## Running the Project

### Option 1 — Full GUI Dashboard (recommended for local use)

```bash
python slay_lite_ai.py
```

Opens the dashboard. From here you can:
- Launch training with a selected time limit and epoch count
- Pause or resume training at any time
- Watch the current model play against itself (step by step or continuous)
- Play against the current model yourself
- Save and load checkpoints

### Option 2 — Headless Training (no display, faster)

```bash
python slay_lite_ai.py --no-gui --epochs 500
```

Trains for 500 epochs and saves `slay_agent.pt` when done. Progress is printed to the terminal.

Set a time limit instead of (or alongside) epochs:

```bash
python slay_lite_ai.py --no-gui --epochs 500 --time 30
```

Stops at whichever limit is reached first — 500 epochs or 30 minutes.

### Option 3 — Jump straight into playing against the AI

```bash
python slay_lite_ai.py --mode play
```

Loads `slay_agent.pt` if it exists, otherwise starts with an untrained model. Opens the game board directly.

### Option 4 — Resume training from a checkpoint

```bash
python slay_lite_ai.py --load slay_agent_epoch200.pt --no-gui --epochs 300
```

---

## Running on Google Colab

1. Upload `slay_lite_ai.py` to Colab (Files panel → Upload)
2. Install dependencies:
   ```
   !pip install torch numpy pygame matplotlib
   ```
3. Train headlessly:
   ```
   !python slay_lite_ai.py --no-gui --epochs 300 --time 25
   ```
4. Download the checkpoint when done:
   ```python
   from google.colab import files
   files.download('slay_agent.pt')
   ```
5. Copy `slay_agent.pt` to your local folder and run with the full GUI:
   ```bash
   python slay_lite_ai.py --load slay_agent.pt
   ```

---

## Dashboard Controls

| Button | What it does |
|---|---|
| TRAIN | Selects training mode |
| WATCH | Selects AI vs AI watch mode |
| PLAY | Selects human vs AI mode |
| ▶ START | Begins the selected mode |
| ⏸ PAUSE | Pauses after the current move finishes |
| ⏹ STOP | Stops training/watching; returns to Idle |
| ⏮ STEP | (Watch mode) Advance one move at a time |
| ▶ CONT. | (Watch mode) Play continuously at selected speed |
| ▶ PLAY vs AI | Opens a fresh game for you to play |
| SAVE CHECKPOINT | Saves current weights to `slay_agent_epochN.pt` |
| LOAD CHECKPOINT | Opens a file picker to load a `.pt` file |

**Train Time dropdown:** 5 min / 15 min / 30 min / 1 hr / No limit

**Epochs dropdown:** 100 / 200 / 500 / 1000

**Watch Speed dropdown:** 0.1s / 0.25s / 0.5s / 1.0s / 2.0s per move

---

## Playing the Game (Human vs AI)

| Input | Action |
|---|---|
| Click your tile | Select unit |
| Click adjacent tile (with selection) | Move unit |
| Right-click your Peasant | Upgrade to Knight (costs 10 gold) |
| Press **B** | Open buy menu — click a tile to place a unit |
| Press **Enter** | End your turn (AI responds immediately) |

You play as **Blue (Player A)**. The AI plays as **Red (Player B)**.

---

## File Structure

```
slay_lite_ai.py        ← entire project
slay_agent.pt          ← latest checkpoint (auto-generated during training)
requirements.txt       ← dependencies
README.md              ← this file
SPEC.md                ← full engineering specification
```

---

## CLI Reference

```
python slay_lite_ai.py [OPTIONS]

  --mode       dashboard | train | play    Default: dashboard
  --no-gui                                 Headless training (same as --mode train)
  --epochs     INT                         Target epoch count. Default: 500
  --time       FLOAT                       Time limit in minutes. Default: 0 (no limit)
  --load       PATH                        Checkpoint to load. Default: slay_agent.pt
  --n          INT                         Board size (NxN). Default: 6
  --watch-speed FLOAT                      Seconds per move in watch mode. Default: 0.5
```

---

## Expected Training Times

| Hardware | 500 epochs | Notes |
|---|---|---|
| MacBook M-series | 20–40 min | Runs on CPU |
| Older Intel laptop | 45–90 min | Runs on CPU |
| Google Colab T4 GPU | 5–10 min | Use `--no-gui` |

After ~200 epochs the agent beats a random player reliably. After ~500 epochs it shows clear territorial strategy.
