# Weighted A* v1

> 当前进度、正式结果和正在运行的实验统一记录在项目根目录
> `DGTA_EXPERIMENT_LEDGER.md`；完整系统说明见
> `DGTA_WEIGHTED_ASTAR_ARCHITECTURE.md`。本 README 主要保留最初实现与接口约定。

## 冻结输入系统

本阶段不再修改单步生成模型。固定使用：

- DGTA typed-edit checkpoint：`work/dgta_retro_v2_typed_full_seed42/best.pt`
- Edit LoRA：`work/dgta_retro_v2_completion_full_e1/adapter`
- Product LoRA：`work/dgta_retro_v2_completion_product_only_full_e1/adapter`
- Candidate Reranker v1：`work/dgta_retro_reranker_v1/listwise_mlp_seed42/best.pt`
- Atom threshold：`0.85`
- 每分支候选数与beam数：`5/5`

Robust Edit LoRA与Safe Reranker均作为负消融保留，不进入搜索主系统。

## Phase 0：搜索资产与数据契约

开始多步评价前必须固定并记录：

1. `stock.smi`：每行一个可购买起始分子，规范化、去重并记录来源、版本和SHA-256；
2. `targets.jsonl`：至少包含`target_id`和`product_smiles`，参考路线深度只作评价元数据；
3. 最终评价目标不得参与Closed、reranker开发、锁定集诊断或搜索规则选择；
4. 开发集与最终锁定集分别冻结，搜索权重只在开发集选择；
5. 优先使用可公开复现的PaRoutes/Retro*类benchmark及其配套stock。Llamole使用约130万条Enamine June 2024 building blocks，但授权和复现条件需要单独核实。

## Phase 1：无标签单步展开接口

现有单步脚本用于有标签评价，不能直接用于搜索。新接口必须接受任意canonical product SMILES并执行：

```text
canonical product
  -> deterministic atom maps (1..N)
  -> DGTA center / typed edits / confidence
  -> Edit-conditioned beam-5 candidates
  -> Product-only beam-5 candidates
  -> validity filtering and canonical deduplication
  -> frozen Reranker v1 scores
  -> ranked precursor-set actions with calibrated search costs
```

接口不得读取真实前体、真实template、真实编辑或测试分组。每次展开写入持久缓存，缓存键包含canonical product、全部模型/脚本哈希和生成配置。

## Phase 2：Weighted A*核心

搜索状态是尚未被stock覆盖的分子集合；一个单步候选是AND反应，其所有前体都必须继续求解。基础代价设计为：

```text
f(n) = g(n) + w * h(n)
g(n) = sum[-log(policy probability) + validity/applicability penalties]
h(n) = estimated remaining synthesis cost of unsolved molecules
```

首版先使用冻结候选分数与可解释的分子复杂度启发式，随后才考虑学习价值函数。必须实现循环检测、重复状态合并、最大深度、最大节点数、时间限制和完整搜索轨迹。

## Phase 3：评价与消融

首轮开发pilot使用约50个目标和预计算展开缓存。至少报告：

- 路线成功率；
- 成功路线长度与总代价；
- 展开节点数、模型调用数、缓存命中率和墙钟时间；
- Product-only、双分支、双分支+Reranker；
- uniform-cost（`h=0`）、A*（`w=1`）与Weighted A*；
- stock来源、规模和目标/训练数据重叠审计。

在资产、无标签展开接口和搜索核心全部通过smoke前，不打开新的最终锁定目标。

## 已发现的本地stock

服务器已有`/home/lyq/deepseek/mcts_search/stock_db_uspto.txt`，52,366行，SHA-256为`945c6fb20c9fe9882ce7f7c63911ac32144d03a84c62c39e0e405c8ee6f9a77f`。其构建脚本从`uspto50k_v2_clean.json`每条样本的ground-truth reactants直接汇总并规范化去重。

该文件标记为`SMOKE_ONLY`：它不是商业可购买原料库，而且若目标来自同一USPTO50k全集，其真实一步前体已被直接写入stock，会造成标签泄漏并把多步任务人为简化。它可用于测试stock membership、状态终止和搜索循环，但不得用于论文路线成功率或最终锁定评价。开发与最终评价仍需采用公开benchmark规定的stock，并审计split隔离。

## 旧MCTS代码审查

`/home/lyq/deepseek/mcts_search/mcts_core.py`不能作为正式搜索核心复用：它把每个候选前体集合缩减为字符串最长的一个片段，并以`any(child success)`作为成功条件。因此，只要某个前体在stock中就会把仍含未解决前体的反应误判成功。代码也没有反应超边、AND状态、跨路径状态合并、持久展开缓存、两步循环检测、深度预算或可比较的路径代价。旧`llm_policy.py`采用无固定seed的temperature采样，且没有输出候选概率。

保留的仅是“单步策略返回点分隔前体集合”和“规范化stock membership”的接口思想。新核心将一个候选反应的全部前体作为AND动作；搜索状态是所有尚未进入stock的分子集合，只有集合为空才成功。

## 首版实现

- `freeze_manifest.py`：对基础模型、两个LoRA、DGTA、Reranker和运行脚本做精确SHA-256冻结；manifest fingerprint进入缓存命名空间。
- `single_step_expander.py`：任意产物确定性加atom maps，执行DGTA typed edit、Edit/Product beam-5、有效性过滤、canonical去重和冻结Reranker排序；不读取任何真实前体、template标签或oracle编辑。
- `weighted_astar.py`：完整前体集合AND展开、未解决分子状态、stock终止、best-g状态合并、祖先循环检测、深度/节点/调用/时间预算和路线回溯。
- `select_smoke_target.py`：从开发文件中确定性选择一个不在泄漏stock中的产物，只用于控制流smoke。
- `smoke_test_core.py`：验证一步/两步AND成功、部分前体入stock不能成功、循环不能成功。
- `run_live_smoke.sh`：依次进行语法检查、CPU搜索核心测试、目标选择、资产冻结和单目标GPU在线搜索。
- `audit_smoke_result.py`：搜索完成后离线读取开发标签，区分根节点候选缺失与搜索/库存问题；诊断标签永不进入展开器或缓存。

本地已通过全部Python文件的`py_compile`。本地运行时没有RDKit/PyTorch，模型和搜索语义测试必须在服务器`deepseek-ft`环境完成。首轮仍使用泄漏stock，因此输出强制标记`CONTROL_FLOW_SMOKE_ONLY`。

## PaRoutes n5资产审计

`audit_paroutes_assets.py`在搜索调参前冻结并检查官方target/stock文本：SHA-256、实际非空记录数、RDKit有效率、raw/canonical重复以及target直接落入stock的零步案例。实际记录数以`nonempty_records`为准；文件末行没有换行时，`wc -l`会少报一条。

审计通过后，`prepare_paroutes_dev_split.py`用固定salt和SHA-256排序，从n5的10,000个目标中确定性选择50个开发目标，不读取标签或搜索结果；其余9,950个目标保持未调参。`syntheseus_adapter.py`把`SingleStepExpander`的每个完整前体集合转换为一个Syntheseus `SingleProductReaction`，并保留冻结策略概率、Reranker分数、分支来源与缓存身份。`smoke_test_syntheseus_adapter.py`在不加载GPU模型的情况下验证适配接口和AND语义。

`run_syntheseus_retrostar_smoke.py`只运行固定开发集的首个目标，采用官方PaRoutes n5库存、Retro*-0常数价值函数和冻结单步候选概率。默认预算为25次反应模型调用或300秒；结果严格标记为开发smoke，不能作为最终benchmark结果。

`run_syntheseus_retrostar_pilot.py`在同一进程加载一次冻结模型，依次运行确定性开发集的前N个目标。每个目标使用独立Syntheseus模型缓存和完整搜索预算，DGTA展开缓存可跨目标持久复用；每个目标完成后原子写入单独JSON并更新`summary.json`，中断后可按相同运行指纹续跑。该共享缓存只用于开发效率，正式时间比较必须使用声明清楚的新缓存策略。

候选分支消融通过`--branch-mode dual|product|edit`控制。分支模式进入生成配置与缓存命名空间，避免不同候选系统共享展开结果。Product模式仍使用冻结DGTA置信特征和同一个Reranker，只隔离Edit-conditioned候选集合的增量价值；它不能被表述为完全移除DGTA的消融。
