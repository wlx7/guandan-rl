# 掼蛋 AI · Guandan RL

**中文** · [English](README.en.md) · [下载最新版](https://github.com/wlx7/guandan-rl/releases/latest) · [安装](#安装) · [训练](#训练) · [对战评测](#对战评测)

**guandan-rl** 是一个开源的四人掼蛋 AI 项目，内置用自对弈强化学习训练的模型。你可以跟三个 AI 练牌，和朋友在同一 Wi-Fi 下组队，也可以用 Rust 规则引擎和 PyTorch 训练自己的模型。

**先打一局**　从[发布页](https://github.com/wlx7/guandan-rl/releases/latest)的 **Assets** 下载 Windows 免安装版 `guandan_windows.exe` 或安卓版 `guandan_android.apk`。启动后点「开一桌」→「教学模式」，就能边打边看 AI 的出牌建议，无需先训练。

![掼蛋牌桌，玩家与对家组队对战](docs/images/table.jpg)

## 玩法

- **练牌**　教学模式不限时。轮到你时，可比较最多五种出法的期望升级数，出牌后看 AI 点评，也可以查看所有人的手牌。
- **组队**　[局域网联机](#局域网联机)支持真人与 AI 混坐。实战模式每手限时 20 秒，超时随机出一手合法牌。自己出完后可以看队友的牌。
- **赛制**　快速对局随机选级牌，单副结算，可选只算升级、标准倍数或全炸翻倍。竞技模式从 2 打到过 A，含进贡、还贡、抗贡和接风。逢人配、钢板、同花顺等判定见[规则说明](docs/RULES.md)。
- **牌桌管理**　最多同时开 8 桌，支持暂停和续玩。房主管理所有牌桌和训练中心，其他设备默认只管理自己开的桌，可用房主密码登录。

首页右上角可切换中文和英文，每台设备分别记住语言。手机支持横竖屏。

| 训练中心 | 教学模式（AI 提示） |
|---|---|
| ![训练中心](docs/images/train.jpg) | ![AI 提示](docs/images/hint.jpg) |
| **局域网等人（扫码加入）** | **手机上打牌（实战模式 20 秒计时）** |
| ![局域网](docs/images/lan.jpg) | <img src="docs/images/phone.jpg" width="260" alt="手机实战牌桌"> |

## 安装

在[最新版本](https://github.com/wlx7/guandan-rl/releases/latest)的 **Assets** 中按平台选文件。只想加入朋友的牌桌时，扫码后在浏览器打开牌桌即可，无需安装。

| 平台 | 下载与启动 | 训练 |
| --- | --- | :---: |
| Windows 免安装版 | 双击 `guandan_windows.exe`，无需安装 Python | 否 |
| Android | 安装 `guandan_android.apk`，手机可以直接当主机。见[安卓版说明](docs/ANDROID.md) | 否 |
| Windows 完整版 | 下载下方四个脚本，先安装再启动 | 是 |
| Linux / macOS | 下载与系统和处理器匹配的 `.whl`，按下方命令安装 | 是 |

Windows 免安装版用 NumPy 运行模型，关闭控制台窗口即可退出。把程序放进完整版的安装目录，可以共用 `guandan_data` 里的模型。

### Windows 完整版

1. 将 `install_windows.bat`、`install_windows.ps1`、`start_windows.bat` 和 `train_windows.bat` 放进同一文件夹，例如 `D:\guandan`。
2. 双击 `install_windows.bat`。脚本会安装 [uv](https://github.com/astral-sh/uv)、Python 3.12、PyTorch 和本项目，并根据 NVIDIA 显卡情况选择 CUDA 或 CPU 版。安装缓存、虚拟环境和训练数据都在该目录，请预留足够空间。
3. 双击 `start_windows.bat`，浏览器会打开 `http://127.0.0.1:8000`。如需联机，请允许程序通过 Windows 防火墙访问专用网络。

再次运行安装脚本可升级。安装日志保存在 `install_log.txt`，卸载前请先备份 `guandan_data` 中需要保留的模型和训练记录。

### Linux / macOS

将对应平台的一个 wheel 文件放在当前目录。下面的命令使用独立的 Python 环境。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch ./guandan_rl-*.whl
guandan serve
```

默认打开 `http://127.0.0.1:8000`，并监听所有网卡供局域网加入。只在本机使用时，把最后一行换成 `guandan serve --host 127.0.0.1`。

### 从源码构建

需要 Rust 和 Python 3.9+。以下以 Linux / macOS 为例。

```bash
git clone https://github.com/wlx7/guandan-rl
cd guandan-rl
python3 -m venv .venv
. .venv/bin/activate
python -m pip install maturin torch
maturin build --release && python -m pip install target/wheels/*.whl
guandan serve
```

## 使用

### 局域网联机

1. 主机上点“开一桌”，选**实战模式**，把要给朋友坐的座位设为“玩家”，点“开桌”。
2. 牌桌会显示局域网地址和二维码（例如 `http://192.168.1.8:8000/#/join`）。朋友连上同一个 WiFi，用手机扫码或在浏览器打开这个地址，选座位、填昵称即可加入。
3. 所有玩家到齐后自动发牌。对家是你的队友。

断线后重新打开页面会自动回到原来的座位。

### 出牌操作

- 点选手牌，或在手牌上**按住拖动**连续选择；**双击**一列选中同点数的所有牌；右键或“重选”清空。
- 回车 = 出牌，空格 = 不出，Esc = 取消选择。
- 一手牌有多种打法时（例如 7 7 7 + 两张逢人配，可以当 5 张炸弹也可以当三带二），会弹出让你选择。

### 训练

打开“训练中心”，选择模型大小、基准模型和并行进程数，点“开始训练”。训练在后台进程中进行，关掉浏览器页面不影响；用同一个名称再次开始会从上次的进度继续。

- **每个训练是一个独立的文件夹** `guandan_data/runs/<名称>/`（名称默认是开始时间）。里面的 `model.pt` 是这个训练最新的模型（每 5 分钟自动保存），`model_<样本数>k.pt` 是每小时的快照，`ckpt_latest.pt` 用于继续训练。
- 开桌时“AI 模型”下拉框里会直接列出「训练 <名称>：model.pt」等文件；点“加入模型库”可以复制一份并起个好记的名字。
- 训练中心一次只能运行一个训练任务。自对弈进程数和并行对局数会按本机显存、内存自动限制。
- 点“停止训练”后会先保存模型再退出；1 分钟内没有响应会自动强制结束，也可以手动点“强制结束”。

随包模型的训练情况见 [模型说明](docs/MODEL.md)。

也可以不开界面，直接用命令行或双击 `train_windows.bat`：

```bash
python -m guandan.train --name main --preset medium
```

### 命令行一览

完整版安装后，运行 `guandan serve` 启动牌桌和训练中心。默认端口为 8000，可用 `guandan serve --port 8080` 更改。

```bash
guandan info
guandan train -h
guandan eval rule --opponent random --deals 10 --seed 1
```

最后一条命令让规则 AI 对战随机出牌的对手，无需模型文件。10 副牌各打两次，双方交换座位，共 20 小局。输出包括平均每小局净升级数、胜率和配对标准误。要测试自己的模型，将 `model.pt` 换成实际文件路径。

```bash
guandan eval model.pt --opponent rule --deals 1000 --seed 1
```

数据（训练记录、模型库）默认保存在 `~/guandan_data`，Windows 一键安装版保存在安装文件夹的 `guandan_data`，免安装版保存在 exe 旁边的 `guandan_data`，可用环境变量 `GUANDAN_HOME` 修改。

## 模型与搜索

- **训练**　Rust 负责规则、合法出牌与特征编码，PyTorch 用深度蒙特卡洛（DMC）自对弈训练 Q 网络。训练不使用人类牌谱，另有预测其他三家手牌的辅助任务。v1.16.0 对一个涉及小炸弹和同花顺取舍的特征权重做了实验校准。见[训练方法](docs/TRAINING.md)。
- **推理**　AI 只根据自己的手牌和公开记录决策。它对其他三家的可能手牌进行抽样，在开局和中盘推演候选出法，残局对抽样得到的牌局精确求解。
- **随包模型**　`guandan-medium.pt` 为兼容旧设置保留了文件名。v1.16 系列实际使用 `large` 网络，主干约 556 万参数。训练中心可从零开始或接着基准模型训练，查看胜率、损失和速度曲线。不同版本的模型对比与搜索实验见[模型说明](docs/MODEL.md)。

## 对战评测

以下是项目在两个评测环境中记录的历史结果。一小局指一副牌，一场从 2 打到一方过 A。表中胜率按小局计算，整场单独列出。

| 本项目版本 | 对手 | 小局胜率（小局数） | 胜场 / 总场次 | 测评环境 |
| --- | --- | ---: | ---: | --- |
| v1.16.1 | DanLM V1 | 63.5% (1,255) | 103 / 120 | [DanLM](docs/ARENA_DANLM.md) |
| v1.16.1 | DanZero V1T | 67.9% (815) | 75 / 80 | [DanLM](docs/ARENA_DANLM.md) |
| v1.11.x | DanZero | 69.8% (2,633) | 274 / 280 | [全国赛离线裁判](docs/ARENA.md) |
| v1.11.x | 南邮掼蛋 AI（修复版） | 90.7% (1,780) | 280 / 280 | [全国赛离线裁判](docs/ARENA.md) |

两组实验的引擎、规则细节和参测版本不同，结果只适用于各自的设置。以 DanLM V1 为例，v1.16.1 在 Apple M2 上开启搜索时平均每步约 0.6 秒，对手约 0.01 秒。仅用网络的另一组实验赢了 52/60 场，小局胜率为 65.8%（637 小局）。置信区间、换座方法和复现步骤见 [DanLM 报告](docs/ARENA_DANLM.md)与[全国赛裁判报告](docs/ARENA.md)。

## 项目结构

从[规则引擎](src/)入手了解合法出牌，或直接查看 [Q 网络](python/guandan/model.py)、[自对弈训练](python/guandan/train.py)和[复式评估](python/guandan/evaluate.py)的实现。

```
src/                 Rust 规则引擎（PyO3 扩展 guandan._core）
  cards.rs           牌、级牌、逢人配、随机数
  moves.rs           牌型识别（含逢人配的所有解释）与合法出牌生成
  game.rs            整场比赛状态机：发牌、进贡还贡抗贡、接风、升级、过 A
  features.rs        观测编码（只用当前玩家可见的信息）
  venv.rs            批量环境（自对弈与评估）
  endgame.rs         残局精确求解（残局搜索）
  bot.rs             规则 AI（只用于评估，不参与训练）
python/guandan/
  model.py           Q 网络与模型大小预设
  train.py           DMC 自对弈训练（多进程 actor + GPU learner + 评估进程）
  evaluate.py        对战评估
  agents.py          推理封装（网络 + 残局搜索）
  server/            FastAPI + WebSocket 对战服务器与训练管理
  web/               前端（原生 JS，无需构建）
android/server/      安卓版的牌桌服务器（Rust：房间逻辑、HTTP/WebSocket、网络推理，与 Python 版协议相同）
android/app/         安卓外壳（全屏 WebView + 前台服务）
scripts/             Windows 一键安装 / 启动 / 训练脚本
tests/               Rust 与 Python 测试
```

更多技术细节见 [架构说明](docs/ARCHITECTURE.md)。

## 测试

在完成源码构建的虚拟环境中运行以下命令。

```bash
python -m pip install pytest httpx
cargo test --release --no-default-features   # 规则引擎
python -m pytest tests                                  # 绑定、训练环境、服务器与 WebSocket 对局
```

## 许可

[MIT](LICENSE)
