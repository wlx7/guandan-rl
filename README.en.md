# Guandan AI (掼蛋) · Guandan RL

[中文](README.md) · **English** · [Download](https://github.com/wlx7/guandan-rl/releases/latest) · [Installation](#installation) · [Training](#training) · [Benchmarks](#benchmarks)

**guandan-rl** is an open-source AI for Guandan, a four-player Chinese card game played in two teams of two. Play against a pretrained model, host a table on your local network, or train your own agent with self-play reinforcement learning using Rust and PyTorch.

**Play your first hand.** Under [release assets](https://github.com/wlx7/guandan-rl/releases/latest), choose `guandan_windows.exe` for Windows or `guandan_android.apk` for Android. Launch the app, switch from 中文 to English in the top right, then choose **Open a table → Teaching mode** to see move suggestions. The model comes with the app.

![Guandan table with two pairs of partners seated opposite each other](docs/images/table.jpg)

## Playing Guandan

- **Practice** with three AI players and no timer. Compare up to five moves by expected level gain, get feedback after each play, or reveal all four hands.
- **Play over a [LAN](#lan-play)** with any mix of people and AI. Real-game mode allows 20 seconds per turn and plays a random legal move on timeout. Once you finish, you can see your partner’s hand.
- **Choose a format.** Quick games use a random level and optional scoring multipliers. Competitive matches run from level 2 through Ace, including tribute and returns. The [rules](docs/RULES.md) cover wild cards, bombs and straight flushes.
- **Manage up to eight tables.** Pause and resume from the home page. The host manages all tables and the training center. Other devices manage their own tables by default and can sign in with the host password.

Each device remembers its language setting. Phones support portrait and landscape layouts.

| Training center | Teaching mode (AI hints) |
|---|---|
| ![Training center](docs/images/train.jpg) | ![AI hints](docs/images/hint.jpg) |
| **Waiting for players on the LAN (scan to join)** | **Playing on a phone (real-game mode, 20-second timer)** |
| ![LAN](docs/images/lan.jpg) | <img src="docs/images/phone.jpg" width="260" alt="Guandan on a phone"> |

## Installation

Choose a file under **Assets** in the [latest release](https://github.com/wlx7/guandan-rl/releases/latest). Guests can join an existing table in a browser by scanning its QR code.

| Platform | What to download and run | Training |
| --- | --- | :---: |
| Windows portable | Double-click `guandan_windows.exe`. No Python installation needed. | No |
| Android | Install `guandan_android.apk`. Your phone can host the table. See the [Android guide](docs/ANDROID.md). | No |
| Windows full install | Download the four scripts listed below. | Yes |
| Linux / macOS | Download the `.whl` for your OS and CPU architecture. | Yes |

The portable build uses NumPy for inference. Close the console window to quit. Place the executable in the full installation folder to share models in `guandan_data`.

### Windows full install

1. Save `install_windows.bat`, `install_windows.ps1`, `start_windows.bat` and `train_windows.bat` together in a folder such as `D:\guandan`.
2. Double-click `install_windows.bat`. It installs [uv](https://github.com/astral-sh/uv), Python 3.12, PyTorch and guandan-rl, choosing a CUDA or CPU build based on the available hardware. Allow space in that folder for the download cache, environment and training data.
3. Run `start_windows.bat` to open `http://127.0.0.1:8000`. For LAN play, allow access on private networks in Windows Firewall.

Run the installer again to upgrade. Check `install_log.txt` for installation logs and back up any models or runs in `guandan_data` before removing the folder.

### Linux / macOS

Run these commands in a directory containing just the matching wheel for your platform.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch ./guandan_rl-*.whl
guandan serve
```

The server opens `http://127.0.0.1:8000` and listens on all interfaces for LAN play. For local access only, replace the last line with `guandan serve --host 127.0.0.1`.

### Build from source

Requires Rust and Python 3.9+. On Linux or macOS, run the following commands.

```bash
git clone https://github.com/wlx7/guandan-rl
cd guandan-rl
python3 -m venv .venv
. .venv/bin/activate
python -m pip install maturin torch
maturin build --release && python -m pip install target/wheels/*.whl
guandan serve
```

## Usage

### LAN play

1. On the host, click "Open a table", choose **real-game mode**, set the seats for your friends to "Player", and click "Start table".
2. The table shows the LAN address and a QR code (for example `http://192.168.1.8:8000/#/join`). Friends connect to the same WiFi, scan the code with their phones or open the address in a browser, then pick a seat and enter a nickname to join.
3. Cards are dealt automatically once all players have arrived. The player opposite you is your partner.

If you get disconnected, reopening the page puts you back in your old seat.

### Playing cards

- Click cards in your hand, or **press and drag** across the hand to select several in a row; **double-click** a column to select every card of that rank; right-click or "Reselect" clears the selection.
- Enter = play, Space = pass, Esc = cancel selection.
- When a hand can be played in more than one way (for example 7 7 7 plus two wild cards can be a 5-card bomb or a triple with a pair), a prompt lets you choose.

### Training

Open the "Training center", choose a model size, baseline model and number of parallel processes, and click "Start training". Training runs in a background process, so closing the browser page doesn't affect it; starting again with the same name continues from the previous progress.

- **Each training run is its own folder**, `guandan_data/runs/<name>/` (the name defaults to the start time). Inside, `model.pt` is the latest model of this run (saved automatically every 5 minutes), `model_<samples>k.pt` are hourly snapshots, and `ckpt_latest.pt` is used to resume training.
- When you open a table, the "AI model" dropdown lists entries such as "Training <name>: model.pt" directly; click "Add to model library" to copy one and give it a memorable name.
- The training center runs **one** training job at a time. The number of self-play processes and parallel games is limited automatically according to the machine's VRAM and memory.
- After you click "Stop training" the model is saved before exiting; if there is no response within 1 minute it is force-stopped, and you can also click "Force stop" manually.

For how the bundled model was trained, see the [model notes (in Chinese)](docs/MODEL.md).

You can also train without the UI, from the command line or by double-clicking `train_windows.bat`:

```bash
python -m guandan.train --name main --preset medium
```

### Command-line overview

After a full install, run `guandan serve` for the table and training center. Use `guandan serve --port 8080` to change the default port from 8000.

```bash
guandan info
guandan train -h
guandan eval rule --opponent random --deals 10 --seed 1
```

The last command pits the rule-based player against a random opponent without a checkpoint. Each of 10 deals is played twice with the teams swapped, for 20 rounds. The output shows net levels per round, win rate and paired standard errors. To evaluate your own model, replace `model.pt` below with its path.

```bash
guandan eval model.pt --opponent rule --deals 1000 --seed 1
```

Data (training records, model library) is saved in `~/guandan_data` by default; the one-click Windows install keeps it in the `guandan_data` folder of the install folder, and the portable version keeps it in the `guandan_data` folder next to the exe. You can change this with the `GUANDAN_HOME` environment variable.

## Model and search

- **Training.** Rust implements the rules, legal moves and feature encoding. PyTorch trains a Q-network through Deep Monte Carlo (DMC) self-play, with an auxiliary task that predicts the other hands. Training uses no human game records. In v1.16.0, experiments informed the weight of one feature about playing a straight flush when a smaller bomb is available. See [training notes](docs/TRAINING.md).
- **Play.** The agent observes its own cards and public actions. It samples plausible hidden hands, simulates candidate moves in the opening and middle game, and solves the sampled endgame positions exactly.
- **Checkpoint.** The name `guandan-medium.pt` is kept for compatibility. The v1.16 series uses the `large` network with about 5.56 million backbone parameters. The training center can track win rate, loss and throughput for new runs or runs initialized from a baseline. See the [model notes](docs/MODEL.md) for experiments by version.

## Benchmarks

These are historical results from project-run evaluations. A round is one deal. A match starts at level 2 and ends when one team clears Ace.

| Version | Opponent | Round win rate (rounds) | Matches won / played | Engine |
| --- | --- | ---: | ---: | --- |
| v1.16.1 | DanLM V1 | 63.5% (1,255) | 103 / 120 | [DanLM](docs/ARENA_DANLM.md) |
| v1.16.1 | DanZero V1T | 67.9% (815) | 75 / 80 | [DanLM](docs/ARENA_DANLM.md) |
| v1.11.x | DanZero | 69.8% (2,633) | 274 / 280 | [Competition referee](docs/ARENA.md) |
| v1.11.x | NJUPT (patched) | 90.7% (1,780) | 280 / 280 | [Competition referee](docs/ARENA.md) |

The two setups differ in rules, engines and agent versions. Compare results within each setup. In the DanLM evaluation on an Apple M2, v1.16.1 with search averaged about 0.6 seconds per move and its opponents about 0.01 seconds. In a separate network-only run against DanLM V1, it won 52 of 60 matches and 65.8% of 637 rounds. The [DanLM report](docs/ARENA_DANLM.md) and [competition referee report](docs/ARENA.md) include confidence intervals, seat swaps and reproduction steps. The technical reports are in Chinese.

## Project structure

Explore the [Rust rules engine](src/), [Q-network](python/guandan/model.py), [self-play training loop](python/guandan/train.py) and [duplicate evaluation](python/guandan/evaluate.py).

```
src/                 Rust rules engine (PyO3 extension guandan._core)
  cards.rs           cards, level rank, wild card, random numbers
  moves.rs           hand types (every interpretation with wild cards) and legal moves
  game.rs            whole-match state machine: dealing, tribute / return / resisting, jie feng, level-ups, passing A
  features.rs        observation encoding (only what the current player can see)
  venv.rs            batched environment (self-play and evaluation)
  endgame.rs         exact endgame solver (endgame search)
  bot.rs             rule-based AI (evaluation only, not used in training)
python/guandan/
  model.py           Q-network and model-size presets
  train.py           DMC self-play training (actor processes + GPU learner + evaluator)
  evaluate.py        head-to-head evaluation
  agents.py          inference wrapper (network + endgame search)
  server/            FastAPI + WebSocket game server and training management
  web/               front end (vanilla JS, no build step)
android/server/      table server of the Android app (Rust: rooms, HTTP/WebSocket, network inference; same protocol as the Python server)
android/app/         Android shell (full-screen WebView + foreground service)
scripts/             Windows one-click install / start / training scripts
tests/               Rust and Python tests
```

For more technical detail see the [architecture notes (in Chinese)](docs/ARCHITECTURE.md).

## Tests

Run these commands in the virtual environment used for the source build.

```bash
python -m pip install pytest httpx
cargo test --release --no-default-features   # rules engine and endgame solver
python -m pytest tests                                  # bindings, training environment, server and WebSocket games
```

## License

[MIT](LICENSE)
