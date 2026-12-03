# 与 DanLM（Botzone 掼蛋榜第一）的对战测评（2026-12）

[ARENA.md](ARENA.md) 测的是 v1.11 对 DanZero 和南邮掼蛋 AI；当时最强的 DanLM 只有 macOS ARM 的编译文件，在 Linux 上跑不了，没有测到。这次在 Apple M2 上补上：本项目随包 AI **v1.16.1**（网络 + 全阶段搜索）对 **DanLM V1** 和 **DanZero V1T**，每局都从 2 打到某方过 A。

## 结论

| 我方 vs | 整局数 | 整局胜率（95% 区间） | 小局数 | 小局胜率（95% 区间） | 平均每小局升级 | 双下次数（我方 : 对方） |
|---|---|---|---|---|---|---|
| **DanLM V1**（Botzone 掼蛋榜第一） | 120 | **103 / 120 = 85.8%**（78.5–91.0%） | 1,255 | **63.5%**（60.8–66.1%） | **+0.84 ± 0.08** | 481 : 168 |
| DanLM V1，我方只用神经网络（不搜索） | 60 | 52 / 60 = 86.7%（75.8–93.1%） | 637 | 65.8%（62.0–69.4%） | +0.80 ± 0.10 | 221 : 86 |
| **DanZero V1T**（DanLM 作者的增强版 DanZero） | 80 | **75 / 80 = 93.8%**（86.2–97.3%） | 815 | **67.9%**（64.6–71.0%） | **+1.14 ± 0.09** | 352 : 66 |

- 对目前能找到的最强掼蛋 AI，我方是**明显优势**：小局胜率区间的下限也在 60% 以上，整局约 6 局赢 5 局。
- **优势来自神经网络本身，不是多算出来的。** 只用网络时，我方每步约 0.01 秒，与 DanLM 的计算量相当，成绩与开搜索时在误差范围内相同。这和 ARENA.md 对 DanZero 的结论一致。
- 座位没有明显影响：对 DanLM 时，我方坐 0/2 号位小局胜率 64.3%，坐 1/3 号位 62.7%。
- **排序一致**：DanLM 论文里 DanLM 强于 V1T，这里我方对 V1T 的优势（+1.14）也大于对 DanLM 的优势（+0.84）。

**与公开数字对照**（只能粗略比较，因为 DanLM 公布的是随机级别的单小局胜率）：

| 对局 | 小局胜率 | 整局胜率 | 来源 |
|---|---|---|---|
| 本项目 v1.16.1 vs DanLM | 63.5% | 85.8% | 本测评 |
| 本项目 v1.16.1 vs DanZero V1T | 67.9% | 93.8% | 本测评 |
| 本项目 v1.11 vs DanZero | 69.8% | 97.9% | ARENA.md |
| DanLM vs DanZero V1T | 59.6% | 74.9% | DanLM README |
| DanLM vs DanZero | 65.1% | 97.5% | DanLM README |

大致的强弱顺序是：本项目 > DanLM > DanZero V1T > DanZero。本项目领先 DanLM 的幅度，与 DanLM 领先原版 DanZero 的幅度相当。

## 对手

| 对手 | 文件（[dashidhy/DanLM](https://github.com/dashidhy/DanLM)） | 说明 |
|---|---|---|
| DanLM V1 | `ckpts/DanLM_v1/dansformer_v1_best_eval.pt` | 因果 Transformer，直接读原始出牌序列并加入下一步预测作辅助训练，2026-04 起是 Botzone 掼蛋榜第一。进贡和还贡由模型决定。 |
| DanZero V1T | `ckpts/DanZero_v3_rep_v1t/best_eval_001.pt` | DanLM 作者复现并加强的 DanZero：964 维手工特征，进贡和还贡由模型决定，修了原版的 bug，对原版 DanZero 的小局胜率为 62.1%。这里加载的是未量化的完整 V1T，不是 README 里用的 int8 ONNX 版。 |

两个对手都用 DanLM 自带的 `create_agent` 加载，按其默认设置贪心出牌，没有做任何改动。

**没有测到的**：FableDan 和 DanKS 只开源了训练代码，不提供权重；DanZero+ 的 PPO 权重未公开；GS2、SDMC 没有公开模型。商业产品里，网易《欢乐掼蛋》、边锋等平台的 AI，以及鼎调会 AI 考级系统，都没有接口，也没有公开测评。OpenGuanDan（2026）报告，参测 AI 对高水平人类都没超过 50% 胜率。目前没有任何掼蛋 AI 公开宣称战胜职业选手。

## 方法

- **裁判**：DanLM 自带的引擎（`danzero.engine`，`GuanDanRound` + 进贡还贡 + 级别进程，与 DanLM 的 `scripts/evaluate_game.py` 相同）。一局从 2 打到某方过 A；打 A 失败 3 次就回到 2。
- **双副本（duplicate）**：每个种子打两局，双方交换座位；局内第 k 小局的发牌只由种子和 k 决定，所以每对整局的第一小局是严格相同的牌（我方在第一小局的平均升级：对 DanLM +0.95，对 V1T +0.97）。
- **规模和硬件**：Apple M2（8 核），4 个对局进程并行，每个进程的搜索用 2 个线程。全部 260 局约 4.3 小时。开搜索时，我方每步平均约 0.6 秒（四个进程同时抢 CPU）；对手每步约 10 毫秒。
- **我方如何接入**：我方作为 DanLM 的一个 `EvalAgent` 入座（`packaging/arena/danlm_arena.py`），拿到的信息和 DanLM 给它包装的比赛机器人完全一样：自己的手牌、公开的出牌、进贡记录、各家剩余张数。内部直接复用 `our_client.Player`：用公开信息在本项目引擎里重建牌局，其他三家用大小正确的占位牌，与 ARENA.md 相同。
  - DanLM 用顺子、连对、钢板的**最大**点数命名牌型，全国赛裁判用**最小**点数；适配器先把它换算成裁判的写法。

## 对我方不利的因素

- **规则差异**：两个引擎的规则细节略有不同。约 0.2% 的决策里，我方想出的牌 DanLM 不允许，只能改出它允许的牌里评分最高的一手。约 1.3% 的"玩家 × 小局"里，DanLM 接受了一手按本项目规则管不上的牌，比如某些单张压级牌的情况，导致重建的牌局对不上，这些小局剩下的部分改用不看出牌历史的简化方式出牌。DanLM 是在自己的规则下训练的，不受这些影响。

  | 对手 | 决策数 | 改出允许的最佳牌 | 牌局对不上的"玩家 × 小局" |
  |---|---|---|---|
  | DanLM | 42,444 | 65 | 34 / 2,510 |
  | DanZero V1T | 27,582 | 22 | 20 / 1,630 |
  | DanLM（只用网络） | 21,866 | 12 | 12 / 1,274 |

- **进贡**：我方进贡时直接选第一张允许的牌（都是同一点数，只是花色不同），对手由模型决定。
- **双贡还贡**：两家依次还贡，后还的一家看不到先还的那张。

## 复现

需要 Apple Silicon 的 Mac、Python 3.12（DanLM 的编译文件只支持 cp312-darwin-arm64）和 Rust。

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch numpy onnxruntime maturin websocket-client
# macOS 27 的 dyld 不接受 strip 后 LINKEDIT 未对齐的 dylib，所以构建时不 strip
CARGO_PROFILE_RELEASE_STRIP=none maturin build --release && pip install target/wheels/*.whl
git clone --depth 1 https://github.com/dashidhy/DanLM.git ext/DanLM

cd ext/DanLM
A=../../packaging/arena/danlm_arena.py
PYTHONPATH=. python $A --opp danlm --pairs 60 --workers 4 --threads 2 --out ../../results/danlm
PYTHONPATH=. python $A --opp v1t   --pairs 40 --workers 4 --threads 2 --out ../../results/v1t
PYTHONPATH=. python $A --opp danlm --pairs 30 --workers 4 --no-search --out ../../results/danlm_net
python ../../packaging/arena/danlm_summarize.py ../../results/danlm ../../results/v1t ../../results/danlm_net
```

`--pairs N` 表示 N 个种子，每个种子换座位各打一局，共 2N 局。汇总数据见 [arena/summary_danlm.json](arena/summary_danlm.json)。

## English summary

On an Apple M2 (DanLM ships macOS-ARM binaries only), our bundled AI v1.16.1 played complete matches (level 2 through A, seat-swapped duplicate seeds) refereed by DanLM's own engine. Against **DanLM V1** (#1 on the Botzone GuanDan ranking) it won **103 of 120 matches (85.8%)** and **63.5% of 1,255 rounds** (+0.84 ± 0.08 levels per round); with its network alone (no search, ~0.01 s per move), 52 of 60 matches and 65.8% of rounds, so the edge comes from the network rather than from extra computation. Against **DanZero V1T** (DanLM's strengthened DanZero) it won **75 of 80 matches (93.8%)** and **67.9% of rounds** (+1.14 levels per round). Rule differences between the two engines (about 0.2% of our decisions, plus about 1.3% of player-rounds desynchronised) can only have hurt our side.
