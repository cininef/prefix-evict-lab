# 下一阶段计划：对齐 NVIDIA 三个实习岗位

写于 2026-11-30。M0–M6 已完成（见 `ROADMAP.md`、`README.md`）。这份文档回答一个问题：
**这个项目接下来做什么，才能同时证明三个 JD 要的能力，并且贴近当下真实的推理/训练架构。**

## 1. 三个岗位要什么

| 岗位 | 核心要求（摘要） | 点名的技术 |
|---|---|---|
| **A. Deep Learning Scientist Intern, LLM/Multimodal/Agentic AI** (JR2027548) | 训练/后训练/评测基础模型；RL 做 agentic reasoning、tool use、coding；做数据集和评测 benchmark；快速原型和严格评测 | PyTorch, NeMo, Megatron-LM, RLHF/RLVR/GRPO, vLLM, TensorRT-LLM |
| **B. AI and Quant DevTech Engineering Intern** (JR2030517) | 并行算法、GPU 架构、从算法到 kernel 到系统的全栈 profiling；C/C++；发表/博客 | CUDA, C/C++, TensorRT, TensorRT-LLM, cuTile |
| **C. Research & Engineering Intern, Agentic Systems Intelligence** (JR2028260) | agent 架构、多 agent、tool use、memory、编排；评测框架和环境；**跨软硬件栈协同设计并给出可测量的提升** | CUDA, TRT-LLM, SGLang, vLLM, Python + C/C++ 或 Rust |

三个 JD 的交集：**推理系统（vLLM/SGLang/TRT-LLM）+ GPU 动手 + agent/RL 工作负载 + 严格评测**。
我们的项目正好站在"agent 工作负载 × 推理系统 KV cache"的交叉点上，这是优势。

注意：三个岗位都写着 "applications accepted at least until November 29, 2026"。
**投递不要等项目做完**，现有 M0–M6 已经足够写进简历；后面的里程碑是面试时讲的增量。

## 2. 现在的项目能证明什么、缺什么

| 能力 | 现状 | 缺口 |
|---|---|---|
| 推理系统原理（paged KV、prefix cache、eviction） | 强：自己实现 + 与 HF 逐 token 一致 + 延迟模型验证到 ±4% | 没接入真正的 serving 引擎 |
| 严格实验方法 | 强：多 seed、配对比较、oracle 上界、负结果都记录了 | — |
| agent 工作负载 | 中：合成 agent / fork / tool pause、真实 RAG 检索 | 没有**真实 agent 日志**，没有 **RL rollout** 工作负载 |
| GPU / CUDA | **弱**：只在 Apple MPS 和 CPU 上跑过 | 没有 CUDA、没有 kernel、没有 Nsight profiling |
| C/C++ | **无** | 所有代码都是 Python |
| 开源影响力 | 无 | 没有给 vLLM/SGLang 提过 PR |
| 博客/发表 | README + 中文讲解 | 没有对外的技术博客 |

结论：**最大的短板是 GPU/CUDA/C++，第二是"接入真实系统"，第三是 agent/RL 的真实工作负载。**

## 3. 当下的 modern 架构（项目要对齐的现实）

这一节是讲解，也是后面每个里程碑的"为什么"。标 *待核实* 的地方动手前先读源码确认。

1. **vLLM V1 的 prefix caching**：按 block 内容做链式哈希（和我们 Belady 用的 chained prefix id 是同一个思路），
   空闲 block 放在一个 free queue 里按 LRU 淘汰。没有树，只有哈希表。
2. **SGLang 的 RadixAttention**：压缩 radix tree，默认 LRU 淘汰叶子，和我们"只淘汰无引用叶子"的约束一致。
   是否已支持可插拔淘汰策略 *待核实*，这决定了 M10 的改动量。
3. **TensorRT-LLM**：支持 KV cache reuse，并提供带优先级/保留时长的淘汰提示 API（retention config，*待核实具体接口*）。
   这恰好是"上层（agent runtime）告诉下层哪些 KV 值钱"的接口——M11 的协同设计思路在工业界已有雏形。
4. **NVIDIA Dynamo**：分布式推理框架。两件事和我们直接相关：
   - **KV-aware router**：多副本时把请求路由到已经缓存了它前缀的那台机器；
   - **KV Block Manager (KVBM)**：把 KV 分层放在 GPU 显存 → CPU 内存 → 本地 SSD → 远端存储。
   多层之后，"淘汰"变成"降级"（evict 变成 offload），淘汰策略的问题变成**放置策略**问题。
5. **RL 后训练的 rollout**：GRPO 一个 prompt 采 G 个回答；agentic RL（multi-turn tool use）里每条轨迹又是多轮。
   veRL、NeMo-RL 等框架用 vLLM/SGLang 做 rollout 引擎。两个关键事实：
   - 同一个 prompt 的 G 个样本共享整段 prompt 前缀 → prefix cache 天然命中；
   - **每次参数更新后，旧的 KV 全部失效**（KV 是权重的函数），所以缓存的生命周期是一个训练 step。
   这是一个和 serving 完全不同、但我们的框架可以直接研究的工作负载。

## 4. 里程碑（M7–M12）

按"性价比 × 对 JD 的覆盖"排序。每个都写了：对应哪个 JD、做什么、做完的标准、面试怎么讲。

### M7 RL rollout 工作负载（本地，现在就做）→ A, C
- 新 trace：P 个 prompt × G 个样本，多轮 tool use，每个 step 结束清空缓存（权重更新）。
  变量：G、轮数、tool 输出长度、同一 step 内并发的轨迹数。
- 问题：在 rollout 里 LRU/LFU/ARCAged 的排名还成立吗？G 个兄弟轨迹的"共享 prompt"在缓存压力下会被淘汰吗？
  调度顺序（先把一个 prompt 的 G 个样本跑完 vs 交错）对命中率的影响有多大？
- 完成标准：10 seeds、含 Belady 上界、TTFT 换算；一段关于"调度顺序 vs 淘汰策略谁更重要"的结论（类比 RAG 里"文档顺序比策略重要"）。
- 面试讲法："我量化了 GRPO 式 agentic rollout 中 prefix cache 的价值，以及 rollout 调度对它的影响。"

### M8 上 CUDA GPU + Nsight profiling → B, C（2026-11-30 完成，RTX 3090，约 $0.10）
- 结果见 README 第 15–17 条：在 CUDA 上 6/6 逐 token 一致；floor 19.6 ms；短 prefill 只有 17% 的时间 GPU 在计算（launch-bound）；gather 固定 2.55 ms（也是 launch 开销）；policy 之间的 TTFT 差距缩小到 4% 以内。
- Vast 容器主机屏蔽了 ncu 计数器（ERR_NVGPUCTRPERM），M9 需要另找允许的主机或 VM 实例。

原计划：
- 租一张云 GPU（L4/A10G 即可，几美元），引擎跑在 CUDA 上，fp16/bf16。
- 用 Nsight Systems 看 prefill 的时间线：kernel launch、gather、attention、matmul 各占多少；
  验证 MPS 上的 "38 ms dispatch floor" 在 CUDA 上变成多少；加 CUDA Graphs 后 floor 再降多少。
- 重新拟合延迟模型，看 M6 的结论（ARCAged 在每个尺寸都快于 LRU）在 GPU 上是否仍成立。
- 面试讲法：roofline，compute-bound vs memory-bound vs launch-bound，用 profile 数据说话。

### M9 写 kernel：消掉 gather → B, C
- 现在命中的 KV 是先 gather 成连续张量再做 attention（多一次显存拷贝）。
- 第一步：用 Triton 写 paged KV gather/scatter kernel，测带宽，和理论显存带宽比（roofline）。
- 第二步：换成直接读 block table 的 paged attention（FlashInfer 的 paged prefill，或自己写一个简化版 CUDA C++ kernel），彻底去掉 gather。
- 顺带把 radix cache 核心用 C++ 重写 + pybind11（B 要求 C/C++ 流利），对比 Python 版的每请求开销。
- 面试讲法：从 profile 发现瓶颈 → 写 kernel → 量化收益 → 回到端到端 TTFT。

### M10 接入真实 serving 引擎，提交上游 PR → A, B, C（三个都点名了 vLLM/SGLang/TRT-LLM）
- 先读 SGLang radix cache 和 vLLM block pool 的淘汰代码，选改动更干净的一个。
- 把 ARCAged 实现进去，用它自带的 serving benchmark 跑我们的 agent trace，对比 LRU。
- 目标是一个可合并的 PR（哪怕只是"让淘汰策略可插拔"）。这是 JD C 里 "substantial open-source contributions" 最直接的证据。

### M11 agent runtime 与 KV cache 协同设计 → C（核心）, A
- 现在的策略只看访问历史。agent 框架其实知道更多：这个 session 还活着吗？正在等哪个 tool、大概多久？刚 fork 了几个子 agent？
- 设计一个 hint 接口（类比 TRT-LLM 的 retention 提示），策略利用 hint 淘汰；目标是缩小和 Belady 的 5–13 点差距。
- 同时采**真实 agent trace**：用开源模型 + vLLM 跑一个 coding agent（例如 SWE-bench Lite 子集），记录每次调用的 prompt token、时间戳和 tool 等待。
- 完成标准：真实 trace 上 hint 策略 vs ARCAged vs Belady，含消融（哪个 hint 最值钱）。

### M12 分层 KV + 对外博客 → B, C
- 加一层 CPU 内存：淘汰变成降级，命中 CPU 层要付 PCIe 拷贝代价（延迟模型加一项）；对比 Dynamo KVBM 的思路。
- 写一篇英文技术博客（B 要求 publish/blog）：从 M1 到 M11 的主线 + 负结果。

## 5. 建议顺序与时间

| 顺序 | 里程碑 | 花费 | 理由 |
|---|---|---|---|
| 1 | M7 rollout 工作负载 | 本地，约 1 周 | 立刻能做；直接命中 A 的 GRPO/RL 和 C 的 RL 环境 |
| 2 | M8 CUDA + Nsight | 云 GPU，几美元，约 1 周 | 补最大短板；后面 M9/M10 都需要 GPU |
| 3 | M10 上游 PR | 需 GPU | 三个 JD 都点名；信号最强 |
| 4 | M9 kernel + C++ | 需 GPU | B 最看重 |
| 5 | M11 协同设计 + 真实 agent trace | 需 GPU | C 的核心叙事，也是研究上最有新意的部分 |
| 6 | M12 分层 + 博客 | — | 收尾 |

## 6. 不要夸大的地方（延续 ROADMAP 的规矩）

- rollout trace 是合成的，参数要尽量从公开的 RL 配置（G、轮数、长度）取，并写明出处。
- MPS 的结论不能直接说成 GPU 的结论，M8 之前所有 TTFT 都标设备。
- 第 3 节里标"待核实"的系统细节，动手前读源码确认，不确认就不写进 README。
