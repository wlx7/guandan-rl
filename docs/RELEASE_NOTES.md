## 掼蛋 AI

纯自对弈强化学习训练的掼蛋 AI，带训练中心与局域网对战。

### Windows 免安装版（只打牌）

下载 `guandan_windows.exe`，双击就能打牌、局域网联机，什么都不用装。不能训练。第一次运行如果提示“Windows 已保护你的电脑”，点“更多信息 → 仍要运行”；防火墙询问时勾选“专用网络”。

### 安卓手机（只打牌）

下载 `guandan_android.apk` 在手机上安装（按提示允许浏览器安装应用）。打开就能和 AI 打牌；手机本身就是局域网主机，同一 WiFi 的朋友扫牌桌上的二维码用浏览器加入，不用装 App。不能训练。

### Windows 一键安装（可以训练）

1. 下载下面的 `install_windows.bat`、`install_windows.ps1`、`start_windows.bat`、`train_windows.bat`，放进同一个文件夹。
2. 双击 `install_windows.bat`：自动安装 Python 3.12、CUDA 版 PyTorch（自动匹配显卡驱动）和本程序。
3. 双击 `start_windows.bat` 打开界面。局域网里的朋友用手机扫牌桌上的二维码即可加入。

Linux / macOS：下载对应平台的 `.whl`，`pip install torch guandan_rl-*.whl`，然后运行 `guandan serve`。

### v1.16.2

- **修复：五张同花色的连牌不再当普通顺子出**。以前引擎允许把方块 45678 这样的天然同花顺报成普通顺子，而不少规则（例如 [Pagat](https://www.pagat.com/climbing/guan_dan.html)）规定顺子不能全是同一花色，严格的裁判程序会判这手牌非法。现在它只能算同花顺，AI 和真人出牌都一样。用了逢人配的不变，仍然两种都可以。
- **修复：漏掉的合法顺子**。拼出来的五张恰好同一花色、手里又有别的花色可以换时，以前只给出同花色的那一种，现在会换一张，凑成普通顺子。
- **影响很小**：旧版自己打 1,320 局，这种选项出现 14 次，真正打出来 1 次；新版是 0 次。6,000 局随机对局（约 75 万次出牌选择）里，新旧引擎给出的出法只有 20 处不同，全是这个问题。没有另外测强度。
- 模型文件和搜索设置不变，自己训练的模型照常能用。

**English.** Five natural cards of one suit are now only a straight flush; the engine used to accept them as a plain straight too, which stricter referees reject. Hands with a wild card keep both readings. When the generated straight happened to be all one suit although the hand held another suit for one of its ranks, the legal mixed-suit straight was missing; it is now offered. This is rare: in 1,320 self-play rounds the old engine offered such a play 14 times and the AI made it once (now never), and over 6,000 random rounds (about 750,000 decisions) the old and new move lists differ in 20 places, all of them this case. Strength was not measured separately. The model file and search settings are unchanged.

### v1.16.1

- **搜索时多抽样几种牌局**：AI 推测其他三家手牌时抽样的“可能的牌局”数翻倍，开局、中盘、残局分别从 16 / 20 / 28 种增加到 **32 / 40 / 48 种**；“深度思考”模式也一样。模型文件和 v1.16.0 相同。
- **验收**（从未参与筛选的新牌，同一个网络，对 v1.16.0 默认 AI）：3,600 副复式牌每局多赢 **+0.027 ± 0.016 级**（胜率 50.72%）；320 场从 2 打过 A、含进还贡的完整比赛赢 **165 场（51.6% ± 2.8%）**，小局胜率 51.30%。连同调参时的两组新牌，合计 9,900 副每局多赢 **+0.035 ± 0.010 级**。
- **代价**：每步平均多想约一半的时间（电脑上 4 线程平均 172 → 258 ms，最长约 1.7 秒）。安卓 App 原来开局和中盘只抽 14 / 16 种，这次和电脑版统一，手机上思考会比以前慢一些。
- **试过但没有采用的**，都量过：抽样四倍不再多赢（+0.044 ± 0.015，和翻倍一样，思考时间是 2.5 倍）；放宽搜索门槛和原来的深度思考设置都没有收益；对 47 类出法做的“习惯扫描”没有找到值得修正的坏习惯（最好的一类每局只差约 0.006 级）。数据见 [模型说明](https://github.com/wlx7/guandan-rl/blob/main/docs/MODEL.md) 和 [训练说明](https://github.com/wlx7/guandan-rl/blob/main/docs/TRAINING.md)。
- 新工具：`scripts/habit_scan.py`（对照实验扫描出牌习惯）；`evaluate.py --endgame fast:设置=值` 和 `full_match.py --endgame / --opponent-endgame` 可以直接比较搜索设置。

**English.** The search now samples twice as many hidden-hand worlds: 32 / 40 / 48 (was 16 / 20 / 28) in the opening, mid-game and endgame, in both play modes; the model file is unchanged. On unseen deals the default AI beats the **v1.16.0** default AI (same network) by **+0.027 ± 0.016** levels per round over 3,600 duplicate deals and wins **165 / 320** full tribute matches 2→A (51.30% of rounds); together with the two tuning sets, **+0.035 ± 0.010** over 9,900 deals. Thinking takes about 1.5× as long (mean 258 ms instead of 172 ms per move with 4 threads); the Android app, which used fewer worlds than the desktop before, now matches it and thinks a little longer on phones. Four times the worlds gained no more (+0.044 ± 0.015, same as twice), wider search gates and the old deep-mode settings gained nothing, and a habit scan over 47 classes of moves (`scripts/habit_scan.py`) found no habit worth correcting (the best class was worth about 0.006 levels per round).

### v1.16.0

- **网络看得见手里的同花顺**（[issue #2](https://github.com/wlx7/guandan-rl/issues/2)）：以前的模型只在打出同花顺的那一刻认得它，留在手里的同花顺和普通顺子估值一样，该出炸弹时常常先把同花顺交掉、留着四张或五张的小炸弹。
  - 状态和候选出牌都加了同花顺特征（手里的天然同花顺、逢人配能补成的同花顺、这一手拆掉几个），从 v1.15.0 的权重出发再自对弈 9.8 亿样本（累计约 221 亿），并重新训练了四手估值头（未见验证集 MSE −28.8%）。
  - **有小炸弹能出时先出小炸弹、把同花顺留着**：两种炸弹都能出时出同花顺的比例从 48% 降到 27%。这一条靠自对弈学不会，是按对照实验校准了一个输入的权重（估值下调约 0.3 级），其余权重不动；这是模型里唯一不是自己学出来的数值。
  - 留着天然同花顺现在比留同点数的杂色顺子多值 0.16 级（以前是 0）。
- **验收**（从未参与筛选的新牌）：
  - 对 **v1.15.0 默认 AI**（双方都开默认搜索）：6,300 副复式牌（12,600 局，`--seed 20266101..20266109`）每局多赢 **+0.051 ± 0.013 级**（4.1 倍标准误），胜率 **50.83% ± 0.31%**；
  - 对 **v1.15.0 默认 AI** 的完整比赛：306 场从 2 打过 A、含进还贡的比赛（3,788 局，`--seed 20267101..20267109`）赢 **170 / 306 场（55.56% ± 2.84%）**，小局胜率 51.21%；
  - 不开搜索的网络对 v1.15.0 的网络：40,000 副复式牌每局多赢 **+0.045 ± 0.005 级**（胜率 50.74% ± 0.12%）。
- **没有照 issue 改的地方**，都量过：让网络少拆同花顺并不多赢（轻轻拦是 0，拦得越狠输得越多），所以拆法没有动，同花顺最后被打出来的比例也没有上升；规则 AI 拆同花顺加罚会让它每局输 0.186 级，所以规则 AI 没有改。数据见 [模型说明](https://github.com/wlx7/guandan-rl/blob/main/docs/MODEL.md) 和 [训练说明](https://github.com/wlx7/guandan-rl/blob/main/docs/TRAINING.md)。
- 搜索设置不变；电脑版、Windows 免安装版、安卓 App 同步换上新模型（13 MB）。旧模型和自己训练的模型照常能用，想让它们用上同花顺特征，继续训练时加 `--add-sf`。

**English.** The network now sees straight flushes that are still in the hand ([issue #2](https://github.com/wlx7/guandan-rl/issues/2)). State and action features gained straight-flush inputs (natural ones, ones the wild cards can complete, how many a move breaks); the v1.15.0 network continued self-play for 980 million decisions with them (22.1 billion in total), and the 4-hand value head was retrained (−28.8% validation MSE). Spending a straight flush while a 4- or 5-card bomb would do — the one straight-flush habit that measurably lost points — is corrected by calibrating the weights of a single input from an intervention experiment (about −0.3 levels; all other weights untouched; the only value in the model that was not learned by self-play): when both are legal the straight flush is now chosen 27% of the time instead of 48%. On unseen deals the default AI beats the **v1.15.0** default AI by **+0.051 ± 0.013** levels per round (4.1 standard errors; 50.83% ± 0.31% of rounds; 6,300 duplicate deals) and wins **170 / 306 (55.6%)** full tribute matches 2→A; the raw network gains **+0.045 ± 0.005** over the v1.15.0 network (40,000 duplicate deals). Breaking straight flushes with ordinary plays was tested and is not a mistake (discouraging it gains nothing, forbidding it loses 0.14 levels per round), so it was left alone, and a rule-bot penalty for it was rejected (−0.186 levels per round). Search settings are unchanged; older and self-trained models keep working (`--add-sf` lets them pick up the new inputs).

### v1.15.0

- **覆盖整局 108 张牌的全阶段搜索引擎（开局四手全信息残差子博弈 + 二阶段减半残局与中盘提速）**：在保持 211 亿样本主干网络（`lstm` / `state_mlp` / `head` / `belief` 全部 20 个权重张量逐字节零改动）的前提下，将在线搜索推进到此前完全空白的**开局与前中盘（57～108 张，占整局超 52% 的决策）**，并同步加深中盘与残局搜索：
  - **级牌与逢人配对齐的四手全信息残差估值头（`OracleValueHead`）+ 12 步开局子博弈搜索**：传统截断搜索在开局失败（输 1.5 级/局），是因为单手不完全信息 `Q` 在截断处看不到其余三家底牌交互且存在跨座位偏差，而跑满 60 步到底的单世界方差又高达 `SD = 1.65` 级。v1.15.0 在冻结的 211 亿主干上训练了一个级牌与逢人配对齐的四手全信息残差估值头（`OracleValueHead`，读取其余三家的 15 桶级牌对齐 `strength_thermo`、逢人配张数及炸弹/控牌统计，经 1,000 万帧自对弈训练并融合最后 4 个快照为 Model Soup，未见验证集 MSE 从 `2.3893` 降至 **`1.6235`，大幅削减 `-32.05%`**），在 `57～108` 张的胶着决策（前两名估值差 ≤ 0.08 级）经 `2×16 → 16` 世界 SMC 历史似然重采样后向前推演 12 步，并用第 12、13 步异队成对对称的 `OracleValueHead` 叶估值收尾（彻底消除跨座位乐观偏差；96 世界真值标尺下单世界方差降低 **4.5 倍**，显著分差局面方向准确率从全推演的 31.6% 跃升至 **78.9%**）。
  - **二阶段 Sequential Halving 候选减半 + 中盘与残局同步加深**：在残局与中盘推演中引入两阶段候选减半（先在前半数世界筛出 `net_choice` 与最优挑战者，再在剩余世界集中评估），并将中盘全阶段开启 `2×` SMC 似然过滤、精确求解收尾从 18 张推前到 **20 张**（`20` 世界，`top_k = 4 → 3`），默认残局搜索从“26 张、24 世界”推前到 **“28 张、28 世界”**（深度模式 30 张、32 世界）。
- **独立未见牌局最终验收（从未参与研发筛选的全新种子）**：
  - 直接对打 **v1.14.0 默认 AI**：4,000 副未见复式牌（8,000 局，`--seed 20264001..20264004, 20264031..20264034`）每局再多赢 **+0.053 ± 0.016 级**（**3.41 倍标准误**，单局头游胜率 **51.21% ± 0.38%，3.15 倍标准误**；其中首轮 2,000 副为 **+0.062 ± 0.022 级**、胜率 **51.52%**）；
  - 直接对打 **v1.14.0 默认 AI 完整竞技赛**：300 场从 2 打过 A、含进还贡的完整比赛（3,511 局，`--seed 20264010`）赢 **162 / 300 场（54.00% ± 2.34%，小局胜率 52.09%）**；
  - 对不搜索的随包纯网络（v1.12.0）：2,000 副未见复式牌（4,000 局，`--seed 20264021..20264024`）每局多赢 **+0.226 ± 0.022 级**（**10.51 倍标准误**，单局胜率 **52.95% ± 0.53%**）。
- 纯 Rust `FastNet` 实现 `LayerNorm + GELU` 与级牌对齐特征提取（跨全部 13 个级牌与 PyTorch 最大误差仅 `3.16e-6` 级）；电脑版、Windows 免安装版、安卓 App 同步升级（随包模型含 `fp16` 残差估值头共 13 MB，旧版无该头的模型仍 100% 兼容）。

**English.** Extending online search across all 108 cards of a Guandan round while keeping all 20 tensors of the 21.1B-sample backbone bit-for-bit unchanged: (1) **12-ply opening & early-midgame (`57..108` cards) subgame search backed by a level- & wild-aligned 4-hand residual value head (`OracleValueHead`)** trained on 10M self-play frames and averaged across 4 snapshots (cutting unseen validation MSE by **32.05%**, from 2.3893 to 1.6235; evaluated on consecutive opposing-team plies 12 & 13 to cancel cross-seat optimism bias, cutting per-world variance 4.5× and lifting sign accuracy on significant close opening decisions from 31.6% to 78.9%); (2) **Two-Stage Sequential Halving** across endgame and mid-game search, enabling 2× SMC filtering throughout the mid-game, pushing the exact minimax leaf cutoff from 18 to **20 cards** (`20` worlds), and expanding default endgame search from 26 cards / 24 worlds to **28 cards / 28 worlds**. On untouched holdout deals, v1.15.0 beats **v1.14.0** by **+0.053 ± 0.016** levels/round (**3.41σ**, 51.21% ± 0.38% round wins across 4,000 duplicate deals = 8,000 rounds; **162 / 300 = 54.0%** full tribute matches 2→A), and gains **+0.226 ± 0.022** levels/round (**10.51σ**, 52.95% round wins) over the raw v1.12.0 network.

### v1.14.0

- **无需重头训练网络，在线多阶段推理引擎再破平台期**：在同一份 211 亿样本随包模型（`guandan-medium.pt`，11 MB）上，新增纯 Rust 零依赖增量推理与反事实信念重采样引擎（`src/fastnet.rs`），在 **v1.13.0 之上再次大幅提升棋力**：
  - **纯 Rust 增量 LSTM 中盘与还贡推演搜索 + 残局求解器收尾**：利用二值特征稀疏加法、ReLU 稀疏激活跳过与运行时 AVX2+FMA / NEON 指令加速，在根节点只算一次四家历史前缀，推演中按座次懒更新 `T=1` 单步 LSTM（跳过约 40% 被迫唯一出牌，已出完玩家零开销），并在剩 18 张牌时直接切换精确 Alpha-Beta 求解收尾。CPU 推演比免安装版 NumPy 快 **50 倍**（单次触发仅约 240 毫秒，仅在约 8.6% 前两名估值差 ≤ 0.08 级的胶着步触发，整局平均每步仅多约 20 毫秒），使**中盘与还贡全回合信念推演首次在电脑版、Windows 免安装版和安卓 App 上全部默认实时开启**。
  - **根缓存 SMC 历史动作似然重采样**：利用公开出牌历史在所有抽样世界严格不变的性质，在根节点一次性预计算历史 LSTM 与公共状态特征，并行评估各抽样世界中其余三家最近 6 步真实出牌/不出的策略似然并系统重采样（`2×24 → 24` 世界），自动筛除“有大牌或炸弹却反常不出/拆牌”的失真手牌组合。
  - **同点数跨花色炸弹保留相关性校准**（`bomb_gamma = 0.25`）：修正玩家实战不轻易拆四张炸弹带来的跨花色正相关性，560 个真实残局局面隐藏 4+ 张炸弹召回率从 59.9% 提升至 **67.1%**（准确率保持 78.0%）。
- **独立未见牌局最终验收**：
  - 直接对打刚发布的 **v1.13.0 默认 AI**：2,000 副未见复式牌（4,000 局，`--seed 20262001`）每局再多赢 **+0.087 ± 0.015 级**（6.0 倍标准误，单局胜率 **51.15% ± 0.36%**）；300 场带进还贡打过 A 的完整竞技赛赢 **158 场（52.67% ± 2.35%）**；
  - 对不搜索的随包纯网络（v1.12.0）：2,000 副未见复式牌（`--seed 20262003`）每局多赢 **+0.190 ± 0.015 级**（12.6 倍标准误，单局胜率 **51.82% ± 0.35%**，增益超过 100 亿样本双 4090 自对弈训练）；
  - 直接对打 **v1.12.1 默认 AI**：2,000 副未见复式牌（`--seed 20262004`）每局多赢 **+0.135 ± 0.015 级**（9.1 倍标准误，单局胜率 **51.40% ± 0.36%**）。
- 同时完成并记录了近优动作软采样（负向 −0.035 级/局）与 1.25 万多世界精确/推演状态热启动蒸馏及 2048 维残差头探针实验（证明固定深度单步网络已触及贝叶斯泛化下界），详见 docs/MODEL.md 与 docs/TRAINING.md。
- 电脑版、Windows 免安装版（单步推理同步提速 3.2 倍）、安卓 App 同步升级；随包模型体积不变（11 MB）。

**English.** A second major jump on top of v1.13.0—without retraining the 21.1B-sample bundled network—powered by a new dependency-free pure-Rust inference & incremental-LSTM engine (`src/fastnet.rs`): (1) **online mid-game & tribute-return belief rollout with exact 18-card minimax leaf cutoffs**, using binary-input sparse accumulation, ReLU-sparse hidden layers, runtime AVX2+FMA, and lazy per-seat `T=1` LSTM updates (~50× faster than portable NumPy rollouts: ~240 ms when triggered on the ~8.6% close decisions within 0.08 levels, ~20 ms/turn average), now live by default across Python, portable `.exe`, and Android; (2) **root-cached SMC action-likelihood world resampling** (`2×24 → 24` worlds, scoring the other seats' last 6 plays while precomputing public history LSTM states once at the root); (3) **cross-suit same-rank bomb correlation** (`bomb_gamma = 0.25`, lifting hidden 4+ bomb recall from 59.9% to 67.1%). On untouched holdout deals, v1.14.0 beats **v1.13.0** by **+0.087 ± 0.015** levels/round (51.15% round wins; 158 / 300 = 52.7% full tribute matches), beats **v1.12.1** by **+0.135 ± 0.015** levels/round, and gains **+0.190 ± 0.015** levels/round (51.82% round wins) over the raw v1.12.0 network.

### v1.13.0

- **突破训练平台期，实战棋力显著增强**：在同一个 211 亿样本随包模型上，全面重构了手牌信念抽样与残局精确搜索引擎：
  - **更准的手牌推断**（`Game::determinize_belief`）：完整使用手牌预测头的 324 维双张概率（修复此前单值期望导致对手同花色对子与炸弹被严重低估的偏差），加入 Sinkhorn 双向边际校准、按剩余张数比例缩放的保底权重，以及进贡上限 / 抗贡大王硬约束，残局“报单”命中率从 52.3% 提升到 **68.2%**。
  - **残局求解提速数十倍、搜索提前到剩 26 张（深度模式 30 张）**：无堆分配招法生成、按已出完名次收紧精确上下界剪枝、花色等价 Zobrist 置换表、被迫“不出”快进与按网络 Q 值候选剪枝，单步耗时仅约 20 毫秒（深度模式约 40 毫秒）。
  - **修复残局平局选牌偏差并融合网络先验**：修复此前多个候选同分时 `max_by` 偏向最后一项（高点数或炸弹）的问题，改为融合网络 Q 值打破平局并抑制完全信息乐观偏差；竞技模式下精确区分“庄家过 A 直接赢整场”。
- **独立新牌实测**：对不搜索的随包网络，默认模式每局 **+0.083 ± 0.006 级**（胜率 50.65%，4,000 副复式牌），深度模式每局 **+0.104 ± 0.008 级**（胜率 51.02%，3,000 副复式牌），搜索收益约为旧版的 3 倍；直接与 **v1.12.1 默认 AI** 对打，每局多赢 **+0.056 ± 0.007 级**（3,000 副复式牌），带进还贡打过 A 的完整比赛 512 场赢 **281 场（54.9% ± 1.8%，小局胜率 51.4%）**。
- 电脑版、Windows 免安装版、安卓 App 同步升级；随包模型体积不变（11 MB）。

**English.** Breaking past the self-play training plateau on the same 21.1B-sample network via a rebuilt belief-posterior sampler and exact endgame solver: (1) `determinize_belief` uses all 324 two-copy belief logits with Sinkhorn-Knopp marginal calibration, capacity-scaled floors, exact two-copy Bayes correlation, and hard tribute / anti-tribute deductions (1-card-left hit rate rises from 52.3% to 68.2%); (2) zero-allocation move generation, tight placement-bound alpha-beta cutoffs, suit-canonical Zobrist hashing, and Q-guided root pruning speed up the solver by an order of magnitude so default play now searches from 26 cards left (deep mode: 30 cards) in ~20–40 ms; (3) PIMC values are regularized with the network's Q values (fixing a tie-breaking bias toward high-index bombs). On unseen duplicate deals, v1.13.0 gains **+0.083 ± 0.006** levels/round (deep: **+0.104 ± 0.008**) over the raw network, beats **v1.12.1** head-to-head by **+0.056 ± 0.007** levels/round, and wins **281 / 512 (54.9%)** full matches with tribute through level A.

### v1.12.1

- 修正“开一桌”页面的提示：已经有牌桌在打时，以前会错误地提示“开新桌会结束它”。其实从 v1.7.2 起可以同时开几桌，新开一桌不影响原来的牌桌；现在提示改为“已有 N 桌在进行，新开一桌不影响它们（最多同时 8 桌）”，开满 8 桌时提示先关掉不用的牌桌。
- AI 和模型与 v1.12.0 相同。

**English.** The new-table page no longer claims that opening a table ends the one in progress (several tables have run side by side since v1.7.2); it now shows how many tables are open. The AI and the model are unchanged.

### v1.12.0

- **随包模型变强**：AI 现在能记住整局的出牌顺序（最近 96 手，原来只记 24 手，一小局平均 82 手）。在 v1.11 模型上又自对弈 20 亿局面，3 万副从未用过的复式牌上对 v1.11 每局多赢 **0.067 级**，单局胜率 **51.6%**。对照实验证明是“记得更久”本身带来的：同样多练 6 亿局面，只记 24 手的对照组比记 96 手的少赢 0.033 级。
- 电脑版、免安装版、安卓 App 都已内置；模型大小不变（11 MB）。
- 训练程序新增几个实验选项（`--hist-len`、`--oracle`、`--arch tf --distill` 等），默认不开，记录见 docs/TRAINING.md。

**English.** The bundled network now reads the last 96 moves of the round instead of 24 (a round has about 82 including passes) and trained on for 2 billion more self-play decisions: +0.067 levels per round against v1.11 on 30,000 unseen duplicate deals (51.6% of rounds). A control run with the old 24-move window and the same extra training was 0.033 levels per round weaker. Same size (11 MB) in all builds.

### v1.11.2

- “开一桌”页面默认改为**实战模式 + 快速对局**（仍可切回教学模式或竞技模式）。
- AI 和模型与 v1.11.1 相同。

### v1.11.1

- **自己出完后看队友的牌**：实战模式里，队友的手牌现在显示在你自己手牌原来的位置，大小和排列跟自己的手牌一样（可以一键理牌、换排序，但点不动），外面有一圈虚线框，下方标着“正在查看队友 XX 的手牌”。
- **手机横屏的“开一桌”页面不再拥挤**：左边设置、右边座位；每项设置一行，只显示当前选中那一项的说明。
- “AI 思考方式”的第二项改名为“深度残局搜索”，说明与 v1.11.0 的实际行为一致；安卓版和免安装版现在也能选。
- AI 和模型与 v1.11.0 相同。

**English.** After you go out in a real game, your partner's hand is shown where your own hand was, in the same layout, clearly marked. The "new table" page is no longer cramped on landscape phones. The second AI thinking mode is now called "Deep endgame search" and is also available in the Android and portable builds. The AI and the model are unchanged.

### v1.11.0

- **随包模型明显变强**：在 v1.10.5 的基础上又自对弈约 99 亿局面（总计 191 亿），并改进了训练时的探索方式（少走完全随机的牌，多在网络认为最好的几手里试）。在 3 万副从未用过的复式牌上，对 v1.10.5 每局多赢 **0.161 级**，单局胜率 **52.96%**；对 v1.9.0 每局多赢 0.661 级（胜率 60.4%），对规则 AI 胜率 92.9%。打完整比赛（从 2 打到过 A），2,048 场里赢 **58.3%**。
- **新增残局搜索**：一局快结束时（四家手里合计剩 20 张以内），AI 会按网络对别家手牌的判断抽样多种可能的牌局，在每一种里把所有出法精确算到本局结束，选平均最好的一手。实测每局再多赢约 0.02～0.03 级（主要是升级更多），每步最多多想零点几秒。电脑版、免安装版和安卓版都已加入，无需设置。
- **“深度思考”换成更强的残局搜索**（剩 24 张时开始、抽样更多牌局）。原来的推演搜索在现在的网络上反而每局输 1.5 级以上，已不再用于对局。
- 模型大小和格式不变（仍是 large，11 MB）；安卓模型文件多带了约 0.5 MB 的手牌预测权重，供残局搜索使用。

**English.** The bundled model continued from v1.10.5 for about 9.9 billion more self-play decisions (19.1 billion in total) with a better exploration scheme; on 30,000 unseen duplicate deals it gains +0.161 levels per round against v1.10.5 (52.96% of rounds) and wins 58.3% of 2,048 complete matches. New exact endgame search: with at most 20 cards left the AI samples deals of the hidden cards from the network's belief and solves every move exactly to the end of the round (+0.02 to +0.03 levels per round). Deep-think mode now uses a larger endgame search instead of the old play-out search, which loses to the plain network. See docs/MODEL.md.

### v1.10.5

- **新的训练方法，随包模型继续变强**：训练时每一手牌的学习目标不再只看“这一局最后的结果”，而是掺入同一个玩家稍后几手时网络自己的估值（TD(λ)，λ = 0.9），目标的噪声小了很多。用它从 v1.10.2 再练 12 亿局面，在 3 万副从未用过的复式牌上对 v1.10.2 每局多赢 **0.058 级**；和用原方法练了同样多局面的模型直接对打，每局多赢 0.026 级——同样的训练量，进步将近多一倍。对 v1.9.0 每局多赢 0.514 级。
- 这一版多赢的主要是级数（赢的时候升得更多），单局胜率只略高（50.7%）；完整比赛 2,049 场赢 51.3%。
- 训练版新增 `--td-lambda`（默认 1，即原来的方法）。模型大小和速度不变。

**English.** Training targets can now be TD(λ) returns (`--td-lambda`): each decision's target mixes the round outcome with the network's own value at the same player's later decisions, which is far less noisy. Continued from v1.10.2 for 1.2 billion decisions with λ = 0.9, the bundled model gains +0.058 levels per round against v1.10.2 on 30,000 unseen duplicate deals, and +0.026 against a model trained equally long the old way. See docs/TRAINING.md.

### v1.10.4

手机横屏：牌桌上的提示（“接风”“某某出完了”等）移到你出的牌的左边、手牌上方那一行的空位，不再挡住任何牌。v1.10.3 里它们仍会压住你刚出的牌。

On landscape phones, notices now appear to the left of your own play, in the row above your hand, where no cards are drawn.

### v1.10.3

手机横屏牌桌不再那么挤：

- 上方三位玩家那一排和顶栏之间留出了空隙（屏幕越高留得越多，很矮的屏幕保持原样）。
- “头游 / 二游 / 三游”的标记改到头像旁边、原来显示剩余张数的位置，不再盖住头像和顶栏的按钮。
- 牌桌中间的提示改成小字，最多同时显示两条（位置在 v1.10.4 又调整过）。

On landscape phones the row of players sits a little below the top bar, the finishing badges stand beside the avatars instead of over them, and notices take a single line.

### v1.10.2

- **随包模型又变强了**：同一个网络继续自对弈到 79 亿局面，仍取最后 4 个快照的平均。在 3 万副从未用过的复式牌上对 v1.10.1：每局多赢 **0.070 级**（胜率 51.0%），完整比赛（从 2 打到过 A）赢 53.3%（2,048 场）。对 v1.9.0 每局多赢 0.485 级，对规则 AI 胜率 92.4%。
- 模型大小和速度不变（11 MB），电脑版、免安装版、安卓 App 都已内置。

**English.** The bundled network trained on to 7.93 billion self-play decisions, again averaged over its last four snapshots. On 30,000 unseen duplicate deals it gains +0.070 levels per round against v1.10.1 and wins 53.3% of 2,048 full matches. Same size and speed. See docs/MODEL.md.

### v1.10.1

- **随包模型继续变强**：接着 v1.10.0 的网络再自对弈 15 亿局面（共 53 亿），仍取最后 4 个快照的平均。在 3 万副从未用过的复式牌上对 v1.10.0：每局多赢 **0.057 级，胜率 51.3%**；完整比赛（从 2 打到过 A）赢 52.7%（2,048 场）。对 v1.9.0 每局多赢 0.408 级（v1.10.0 为 0.344），对规则 AI 胜率 91.8%。
- 模型大小和速度与 v1.10.0 相同（11 MB），电脑版、免安装版、安卓 App 都已内置。

**English.** The bundled network trained on for another 1.5 billion self-play decisions (5.28 billion in total), again averaged over its last four snapshots. On 30,000 unseen duplicate deals it gains +0.057 levels per round against v1.10.0 (51.3% of rounds) and wins 52.7% of 2,048 full matches. Same size and speed as v1.10.0. See docs/MODEL.md.

### v1.10.0

- **随包模型大幅变强**：把 v1.9.0 的网络加宽成 large（参数约 2.2 倍），用云端显卡自对弈 37 亿局面，再把最后 4 个快照取平均。在 3 万副从未用过的复式牌上对 v1.9.0：每局多赢 **0.344 级，胜率 55.1%**；从 2 打到过 A 的完整比赛里赢 **70.6%**（2,049 场）。对规则 AI 胜率 91.4%。作为对比，v1.9.0 对上一版只多赢 0.048 级。
- 电脑版、免安装版、安卓 App 都内置这个模型。模型文件从 5 MB 变成 11 MB，每步计算量约为原来的 2 倍，手机上依然很快。文件名仍是 guandan-medium.pt（兼容已有设置）。
- 训练细节和测试方法见 docs/MODEL.md。

**English.** The bundled network is now the large size: v1.9.0 widened (Net2Net), trained on 3.74 billion self-play decisions and averaged over its last four snapshots. On 30,000 unseen duplicate deals it gains +0.344 levels per round against v1.9.0 (55.1% of rounds); it wins 70.6% of 2,049 full matches (from level 2 through A, with tribute). See docs/MODEL.md.

### v1.9.1

手机横屏首页的标题和“开一桌”按钮现在位于屏幕中央略偏下。语言切换保留在右上角，多张牌桌可以向下滚动查看。

On landscape phones, the home screen centers the title and table button below the language switch. Long table lists scroll vertically.

### v1.9.0

- Windows 和安卓内置同一份新模型。训练时从同一副牌分出两条路径，比较两种出法的实际终局，微调原有网络的动作评分。
- 在独立的 30,000 副复式牌上对 v1.8.2 打了 60,000 局，新版胜率 **50.695%**（按副牌估计的 95% 区间 50.42%～50.97%），平均每局多赢 0.0477 级。完整打过 A 的测试为 513 胜 / 1,024 场。
- 训练版新增 `python -m guandan.train_pairs`。模型参数量和移动端推理次数与 v1.8.2 相同。

**English.** Windows and Android ship the same fine-tuned network. On 30,000 new duplicate deals it won 50.695% of rounds against v1.8.2. See [model evaluation and training details](https://github.com/wlx7/guandan-rl/blob/v1.9.0/docs/MODEL.md).

### v1.8.2

- 手机横屏明牌（教学模式“明牌”或观战）：三家的手牌改成在顶上一排下面单独占一行，左边西家、中间北家、右边东家，不再挤在各自头像下面、和出的牌叠在一起；你自己出的牌放在这一行下面，手牌区相应略缩小。电脑和竖屏不变。

**English:** On landscape phones, open hands (teaching mode "Show hands", or watching) get a row of their own under the players instead of piling up under each seat and over their plays.

### v1.8.1

- 手机横屏时，“等待玩家加入”界面（局域网网址、座位、二维码）一屏完整显示：以前标题和网址会被顶栏挡住，二维码和按钮被截掉。
- 计分“全炸翻倍”的上限从 64 倍提高到 256 倍。按 AI 对局统计，每局常有 6～9 个炸弹，原来约 2/3 的牌局都顶到 64 倍，倍数几乎没有区分度；现在顶格的牌局约占四分之一。“标准倍数”（封顶 16 倍）不变。

**English:** The "waiting for players" screen (LAN address, seats, QR code) now fits on a landscape phone. The cap of the "every bomb doubles" scoring is raised from 64× to 256× (about two thirds of deals used to hit 64×).

### v1.8.0

- **英文界面**：首页右上角点“中文 / English”切换，默认中文，每台设备分别记住。牌桌、开桌、训练中心、规则说明、AI 提示与点评、服务器的提示信息、牌型名称都有英文；电脑版、免安装版、安卓 App 都一样（安卓通知栏也跟着切换）。
- 新增英文 README（README.en.md）。

**English:** The interface can now be switched to English with the "中文 / English" button at the top right of the home page (Chinese stays the default; each device remembers its choice). Tables, setup, the training center, the rules, AI hints and reviews, server messages and combination names are all translated, in the Windows, portable and Android versions alike (including the Android notification). See README.en.md.

### v1.7.11

- **安卓 App**（`guandan_android.apk`）：手机上装好就能打，横屏全屏。规则、AI、教学提示与点评、快速对局 / 竞技模式、计分倍数、多桌、权限都和电脑版一样，界面也是同一套；手机本身当局域网主机，朋友扫码用浏览器加入。切到后台时牌局照常（有人在就由 AI 托管你的座位，没人就暂停），通知栏显示局域网地址并可一键退出；后台 10 分钟没人打牌会自动退出省电。说明见 docs/ANDROID.md。
- 牌桌服务器为此用 Rust 重写了一份（神经网络推理也在其中，与电脑版结果一致），电脑版不受影响。

### v1.7.10

- 修复：“某某 出完了：头游”这类提示会出现两次。有人加入、暂停或准备时服务器会重发当前局面，网页把它当成新动作又提示了一次；现在每个动作带编号，只提示一次。
- 手机横屏：提示移到牌桌正中、字更小，不再挡住左边的玩家；右边玩家出的牌不再盖住他的剩余张数和名次标记。

### v1.7.9

- 安装程序连 GitHub 更稳：强制使用 TLS 1.2，连不上或下载中断时自动重试几次。实在连不上时会明确提示“这次装的是文件夹里已有的版本”，完成提示里也会写出装的是哪个版本。

### v1.7.8

- 手机横屏全屏时（屏幕左右有摄像头挖孔留白），左右两家打出的牌和“不出”不再压住他们的剩余张数：出牌区按头像和张数的实际位置紧挨着摆放。
- 头游 / 二游等标签在手机上缩小，右边那家的标签放在头像内侧，不再超出屏幕。

### v1.7.7

按真实手机（Chrome 横屏，可用区域 741×281，全屏 837×386）逐个画面检查后的修正：

- 打开记牌器时，记牌器不再盖住顶栏的 ⏸ 暂停按钮。
- 每局结算窗口在手机横屏上排成两列，“下一局 / 结束牌局 / 离开”不用滚动就能看到。
- 暂停提示改成一行，不再被顶部的级牌牌匾挡住。
- 教学模式的“AI 建议”在手机横屏上是一个紧凑的列表，不再超出屏幕顶部（点一条，对应的牌会在手牌里选中）。
- 手机横屏的首页不再被大标题和扑克牌图案占满，牌桌列表紧跟在按钮下面；开桌页的“开桌”按钮一直浮在右下角，不用滚到底。

### v1.7.6

- **手机横屏出牌不再压住按钮**：带地址栏的手机浏览器里，牌桌只剩不到 300 像素高，别人出的一大手牌（比如顺子、钢板）会压在“出牌”按钮上。现在在横屏手机上，“不出 / 提示 / 出牌”和倒计时放在手牌下面工具条的中间（同花顺快选移到右边），上方三家的出牌区再大也碰不到按钮；轮到你时，你上一手出的牌也继续显示在手牌上方。很矮的屏幕上别人出的牌也稍微缩小了一点。
- 手机打开牌桌时会把屏幕的实际可用尺寸告诉主机（只在本机内存里保留最近 40 条），方便按真实手机调整布局。

### v1.7.5

- **更新不用先关游戏**：双击 `install_windows.bat` 时，如果游戏开着，安装程序会先把它关掉，装完自动重新打开（以前游戏开着时安装会因为文件被占用而失败）。如果有训练正在进行，会提示先在训练中心停止训练。
- 注意：这个改进在新的 `install_windows.ps1` 里，已经装好的电脑要从 Release 下载新的 `install_windows.ps1` 替换一次（或者先关掉游戏再运行旧的安装程序更新）。

### v1.7.4

- 修复：快速对局随机抽到“打 A”时，结算界面会错误地显示“过 A，赢下整场”。快速对局每副都是独立的，现在按普通的一局显示（双上 / 赢了这一局），积分不变。

### v1.7.3

- **权限**：运行游戏的电脑是“房主”，可以管理所有牌桌（暂停、继续、结束、关闭）、使用训练中心、整理模型。用手机等其他设备打开的是“普通玩家”：可以加入、观战，可以自己开桌，但只能管理自己开的牌桌；坐在桌上可以暂停，不能结束别人的牌桌；训练中心默认不能用。这些限制在服务端检查，不只是隐藏按钮。
- **房主密码**：首页底部“权限设置”里可以设一个房主密码，其他设备在首页点“房主登录”输入后，也能像房主一样管理。修改或清除密码会让已登录的设备全部退出。还可以设置是否允许其他设备开桌、使用训练中心。

### v1.7.2

- **随打随停**：离开牌桌，或者手机切到后台、锁屏几秒，牌局就自动暂停，回来后从原处接着打。实战模式不会再因为你不在而超时乱出牌。几个真人一起打时，有人离开不影响别人：轮到他时由 AI 替他出牌（托管），他回来后接着打。牌桌顶栏新增 ⏸，可以随时手动暂停，点“继续”恢复。
- **同时开几桌**：“开一桌”不再关掉原来的牌桌，最多可以同时开 8 桌（比如你和 AI 练一桌，家人用手机打另一桌）。首页列出所有牌桌的模式、玩家、进度和状态（进行中 / 等人 / 已暂停），可以回到座位、加入或观战。在主机这台电脑上还能暂停、继续或关闭任意一桌。每桌的二维码只加入这一桌。
- **打完一局可以结束牌局**：每局结算时有“下一局 / 结束牌局 / 离开”三个按钮。“结束牌局”把这张桌彻底关掉，桌上的人都回到首页；“离开”只是暂停，进度保留，之后从首页“回到座位”接着打。牌局中途点“离开”时也可以直接结束。

### v1.7.1

- **在已有模型上训练更大的模型**：训练中心选了基准模型后，再选比它更大的“模型大小”（例如 medium → large），会先把基准模型“加宽”：每层复制已有的神经元并把它们的输出权重随机拆分，多出的一层先设成直通。加宽后的大模型开局打法和原模型完全一样（误差小于万分之一），然后在此基础上继续自对弈，不用从零练起。命令行：`--base 模型.pt --preset large`。
- 免安装版实际大小约 32 MB。

### v1.7.0

- **新增免安装版 `guandan_windows.exe`**：一个约 32 MB 的文件，双击就能打牌和局域网联机，不用装 Python、PyTorch 等依赖。它用 numpy 运行神经网络（和 PyTorch 的结果误差在百万分之一以内，出牌完全一样），所以不能训练、也没有实验性的“推演搜索”；训练仍用一键安装版。把 exe 放进安装文件夹（如 `D:\guandan`），可以直接用那里的模型。
- 没装 PyTorch 时（免安装版或只装了程序），训练中心会说明只能对战，不再报错。

### v1.6.9

- **修复手机上选不上牌**：快速依次点同一列里的两张牌（比如一对），浏览器会把它当成“双击整列”，结果两张牌一起被取消。现在只有在同一张牌上连点两下才算双击整列。
- **手机牌桌更清爽**：手机上不再在每手出牌下面显示“单张 8”“对子 9”之类的牌型说明；AI 座位只显示头像和剩余张数，不再多一行名字，别人出的牌离头像更近、不挤在一起。
- **头游 / 二游标签不再闪**：标签只在玩家出完牌那一刻盖章一次，之后别人出牌时保持不动。

### v1.6.8

- **这台电脑可以只做主机**：开桌时“这台电脑”选“只做主机”，电脑只运行 AI 和显示牌桌，玩家座位留给手机等其他设备扫码入座；只有一个真人时，可以只用手机和三个 AI 打（电脑屏幕上看不到任何人的手牌）。
- **花色改用矢量图形绘制**：手机浏览器会把 ♠♥♣♦ 显示成大小不一的表情字体，叠在一列的牌上会被下一张遮住；现在花色和点数一样大小可控，始终完整显示在每张牌露出的那一条里。
- **选中的牌改成蓝色**，和金色的逢人配区分开；逢人配的“配”字紧跟在点数花色后面，不再盖住花色。
- **小屏手机（带浏览器地址栏时）显示更清楚**：手牌高度会给牌桌留出足够空间，别人出的牌不再和按钮、你自己的出牌叠在一起；牌型名称叠在出的牌下部；开记牌器时级牌牌匾移到左边，记牌器不再盖住它；横屏时工具条保持一行。

### v1.6.7

- 底部工具条（一键理牌 / 同花顺 / 记牌器等）移到手牌下方单独一行，不再盖住牌面的花色。

### v1.6.6

- **手机横屏看清谁出了什么牌**：其他三家排成牌桌顶部的一排，每家打出的牌就紧挨在他的头像和名字旁边（西家在右侧、北家在右侧、东家在左侧），不再和别家的牌叠在一起；你自己出的牌显示在手牌正上方，轮到你时换成出牌按钮。
- **记牌器在手机上改成顶栏右侧的一行**，不再盖住别人的出牌。
- **新增“全屏”按钮（⛶）**：手机浏览器里点一下隐藏地址栏，牌桌更大（Android 上会顺便锁定横屏）。

### v1.6.5（界面参照欢乐斗地主的掼蛋）

- **手牌改成“站立”排列**：每个点数（或理好的组合）一列，各列底部对齐、向上叠放，每张被压住的牌都露出一条写着点数和花色的“牌头”，列与列之间尽量不重叠，手机上每张牌都是够大的点击区域。
- **选中的牌变成金色，不再上移**，不会再挡住上面的牌。
- **出牌按钮浮在牌桌上**（手牌正上方），轮到你时自动出现；工具条压在手牌底边：左边“一键理牌 / 恢复”，中间“同花顺 ♠♥♣♦”，右边“理牌（把选中的牌放成一列）/ 重选 / 记牌器 / 明牌”。
- **同花顺快选**：点花色一键选出该花色的同花顺（会用上逢人配），再点换下一个；没有的花色是灰的。
- 出的牌显示得更大；手机横屏时顶栏和按钮更紧凑，牌桌留出更多空间。

### v1.6.4

- **手牌能看清花色**：叠在一列里的牌，露出的那一条同时显示点数和花色。
- **手机上牌更大、更好点**：横屏手机上手牌高度从约 49 像素加大到约 85 像素；竖屏时手牌自动分成两行。
- **一键理牌 / 恢复**：把天王炸、炸弹、同花顺、钢板、三连对、顺子、三带二、三张、对子、单张各放一列，列底标出牌型；双击一列可整列选中，再点“恢复”回到按点数排列。
- **记牌器**：可开关，显示其他三家手里还剩的每个点数的张数（级牌高亮），设置会被记住。

### v1.6.3

- **模型列表更清爽**：选择模型时按“内置 / 模型库 / 训练”分组，每个训练只列出最新模型（各阶段快照仍保留，可在训练中心“加入模型库”）。
- **可以改名和隐藏**：训练中心里每个训练有“改名”“隐藏”按钮，“基准模型”下方的“整理模型列表”可以一次整理所有模型。只改显示名称、不删除文件，隐藏的随时可以恢复。
- 训练中心默认收起已隐藏的训练（正在训练的总会显示）。

### v1.6.2

- **更强的随包模型**：自动调参（每轮几组设置对比、保留明显更好的）又练了 4.5 小时，累计约 17.7 亿样本。只用网络时对规则 AI 每局胜率 **89.1%**（+2.25 级/局），直接对 v1.6.1 随包模型每局多赢 **0.28 级**（胜率 54.9%），均为 2000 副牌复式对局。
- **显卡训练默认批大小改为 4096**（原来 2048）：对比实验中每局多赢 0.10 ± 0.03 级。
- **学习率默认自动**：从头训练 2e-4；选了基准模型、在已有模型上继续训练时 5e-5。继续训练强模型时，小学习率每局多赢约 0.10 级。
- 训练日志开头会显示实际使用的学习率。

### v1.6.1

- **更强的随包模型**：在 v1.6.0 随包模型上把“预测手牌”辅助任务的权重调到 1.0，再自对弈 2.75 小时（累计约 12 亿样本）。只用网络时对规则 AI 每局胜率 **87.5%**（+2.09 级/局），直接对 v1.6.0 随包模型每局多赢 **0.35 级**（胜率 56.7%），均为 2000 副牌复式对局。
- **训练默认辅助任务权重改为 1.0**（原来 0.25）：从同一模型出发各练 1.5 小时，权重 1.0 的模型直接对打每局多赢 0.15 ± 0.03 级。
- 推演搜索（实验）改为“只有在同一批模拟里明显更好（超过 2 个标准误差）时才推翻网络的选择”，比之前稳得多，但对强模型仍然不如只用网络，所以对战依旧默认只用网络。

### v1.6 新增（实验功能，效果正在测试）

- 训练新增 `--ntp`：辅助任务，让网络根据出牌历史预测下一手出牌（参考 DanLM 的“预测下一个 token”）。
- 推演搜索新增“按网络推断采样手牌”：用辅助任务学到的手牌预测来推测对手手牌，比平均分配更接近真实手牌（重合度 56% 对 49%）。

### v1.5 新增

- **更强的随包模型（v1.5.1）**：在 v1.4.1 模型上加“预测手牌”辅助任务再练 2 小时。只用网络时对规则 AI 每局胜率 **83.7%**（+1.91 级/局），对 v1.4.1 模型胜率 58.2%（+0.46 级/局）。
- **安装不再占用 C 盘（v1.5.1）**：Python、下载缓存、虚拟环境和训练数据全部放在安装文件夹里，可以把整个文件夹放在 D 盘等任意位置。
- **训练默认加上辅助任务**（`--aux 0.25`）：训练时让网络同时预测其他三家的手牌（对战时不用）。从同一个模型出发各练 2 小时，加辅助任务的模型对普通训练每局多赢 0.39 级（胜率 57.4%），对规则 AI 胜率 83.2%（普通训练 80.4%）。训练中心“更多参数”里可以调。
- **对战默认只用神经网络出牌**：随包模型练强以后，推演搜索反而让它变弱（对规则 AI +1.27 对 +1.52 级/局），“推演搜索”改为实验选项。
- 训练名称如果是 Windows 的保留名（aux、con、nul 等）会自动加上后缀，避免文件夹无法读取。

### v1.4 新增

- **更强的随包模型（v1.4.1）**：继续纯自对弈 3 小时（累计约 6.56 亿样本）。只用网络时对规则 AI 每局胜率 **78.8%**（平均每局 +1.61 级），直接对 v1.3 模型胜率 60.6%（+0.58 级/局），对 v1.1 模型 73%（+1.33 级/局），均为 2000 副牌复式对局。
- 训练新增 `--aux`（实验）：辅助任务，训练时让网络同时预测其他三家的手牌，参考开源掼蛋 AI DanLM / DanKS 的做法；对战时不使用这个输出。
- 模型文件读取更宽容（新版本多出的输出头会被忽略）。

### v1.3 新增

- **更强的随包模型**：在原模型基础上继续纯自对弈训练（累计约 3.14 亿样本）。只用网络时，对规则 AI 每局胜率从 60.7% 提高到 **71.5%**（平均每局 +0.53 → **+1.19** 级），直接对 v1.1 随包模型胜率 65%（复式对局 2000 局）。
- **深度思考更强**：推演时采样的“可能的世界”从 12 个增加到 24 个。在旧模型上实测，对规则 AI 从 +0.50（只用网络）提高到 +0.93 级/局，胜率 68.8%。
- 训练默认回到纯自对弈（ε=0.02）：2+2 小时的对比实验中，纯自对弈明显好于对手池训练（直接对打每局多赢 0.34 级），对手池改为可选项。
- 训练中心的评估记录显示误差范围（±），说明复式评估的含义。

### v1.2

- 对手池训练（可选）、复式评估（每副牌打两遍、交换座位，每次评估用同一批牌）。
- 计分倍数只在快速对局中可选，AI 的打法不受倍数影响。
- `guandan eval` 改为复式对局，可以给双方分别开启推演搜索。

### v1.1 新增

- **AI 深度思考（推演搜索）**：出牌前随机推测对手手牌，把网络认为最好的几手在多个可能的牌局里推演下去，按平均结果出牌。整个过程不用人工规则。
- **计分倍数**：只算升级 / 标准倍数 / 全炸翻倍三种计分可选，牌桌显示实时倍数，结算显示底分 × 倍数。

### 内容

- 完整掼蛋规则：逢人配、钢板、三连对、同花顺、天王炸、进贡 / 还贡 / 抗贡、接风、双上升三级、过 A、打 A 三次不过退回 2
- Rust 规则引擎 + PyTorch 深度蒙特卡洛自对弈训练，模型大小可选（推荐 medium：2.46M 参数，fp16 约 5 MB）
- 训练中心：从零或从基准模型训练，复式评估的胜率曲线（对规则 AI / 基准模型 / 随机）；同一时间只运行一个训练，自对弈进程数按显存和内存自动限制，停止无响应时自动强制结束
- 教学模式（AI 提示、出牌点评、明牌）与实战模式（20 秒限时，超时随机出牌，出完可看队友牌）
- 快速对局（随机级牌）与竞技模式（打到 A）
- `guandan-medium.pt`：随包模型，GPU 自对弈约 8.8 亿样本，只用网络时对规则 AI 每局胜率 83.7%（见 docs/MODEL.md）
