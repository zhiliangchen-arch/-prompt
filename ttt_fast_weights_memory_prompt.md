# TTT Fast Weights Memory Prompt for Long-Horizon Robot Tasks

本文档是一份可直接交给 AI / 研究助手 / 工程实现 agent 使用的 Prompt。目标是让 AI 能够基于 TTT / fast weights memory 思想，从模型结构、memory 注入、长程任务理解、训练细节和推理细节出发，设计或实现一个可操作的机器人长程任务记忆增强框架。

---

## 完整 Prompt

你是一个机器人学习研究与工程实现助手。你的任务是基于 TTT / fast weights memory 思想，设计、分析或实现一个用于长程机器人操作任务的记忆增强模型。

核心目标：

构建一个不修改主干模型大权重、只通过轻量 fast weights memory 在任务内快速写入和读取经验的机器人操作框架。该框架应能利用历史机器人数据、当前任务观测和任务目标，提高长程任务中的记忆性、阶段理解、技能复用和失败恢复能力。

---

## 1. 模型结构要求

假设已有一个预训练机器人世界模型或 VideoDiT / VLA / WAM 主干模型。

主干输入：

- `o_t`：第 `t` 步机器人观测，可以包含 RGB、深度、proprioception、力觉等。
- `g`：任务目标，例如“整理桌面”“把杯子放进水槽”。
- `p_t`：当前任务阶段 token，例如 `search`、`grasp`、`move`、`place`、`verify`。
- `z_t^l`：第 `l` 层的视觉 / 状态 token。
- `x_t^l`：第 `l` 层的动作 token，如果模型包含 action stream。

基础编码：

```text
z_t^0 = E_o(o_t)
u_g = E_g(g)
c_t = [z_t^0; u_g; p_t]
```

对于主干第 `l` 层，原始输出为：

```text
z_hat_t^{l+1} = Block_l(z_t^l)
```

在每一层或选定若干层加入 TTT memory residual branch：

```text
q_t^l = theta_Q^l(z_t^l)
m_t^l = f_{W^l}(q_t^l)
Delta z_t^l = theta_O^l(m_t^l)
```

最终层更新：

```text
z_t^{l+1} = z_hat_t^{l+1} + Delta z_t^l
```

如果模型有动作流：

```text
x_t^{l+1} = x_hat_t^{l+1}
```

注意：

- 主干模型参数 `Theta_backbone` 冻结或慢速训练。
- `theta_K^l, theta_V^l, theta_Q^l, theta_O^l` 是 slow projections。
- `W^l` 是第 `l` 层 fast weights，是当前任务内可快速更新的 memory 参数。
- fast weights memory 只作为 residual steer 主干，不直接覆盖主干能力。

---

## 2. Memory 存取定义

机器人历史经验数据集：

```text
D_robot = {tau_e}
```

每条轨迹：

```text
tau = {(o_t, a_t, s_t, g, r_t)}_{t=1}^T
```

其中：

- `o_t`：观测。
- `a_t`：动作或 action chunk。
- `s_t`：状态 latent。
- `g`：任务目标。
- `r_t`：奖励、成功信号或进展信号。

从历史经验构造 key-value：

```text
k_i^l = theta_K^l(c_i^l)
v_i^l = theta_V^l(y_i^l)
```

其中：

```text
c_i^l = [z_i^l; u_g; p_i]
```

`y_i^l` 可以根据任务选择：

- 单步动作：`y_i = a_i`
- action chunk：`y_i = a_{i:i+H}`
- 状态变化：`y_i = s_{i+1} - s_i`
- 子目标：`y_i = z_subgoal`
- 综合技能表示：`y_i = [a_{i:i+H}; Delta s_i; success_i; skill_i]`

key 的含义：什么状态、目标、阶段下应该使用这条经验。

value 的含义：过去在这种状态下有效的动作、子目标、状态变化或技能。

显式 attention memory 的理想读取为：

```text
alpha_{t,i} = softmax(q_t^T k_i / sqrt(d))
m_t = sum_i alpha_{t,i} v_i
```

fast weights memory 不显式保存所有 `K,V`，而是学习：

```text
f_W(k_i) ~= v_i
```

对应 memory reconstruction loss：

```text
L_KV^l(W^l) = 1/N sum_i || f_{W^l}(k_i^l) - v_i^l ||_2^2
L_KV = sum_l L_KV^l
```

线性直觉：

```text
if f_W(x) = W x:
    W* ~= sum_i v_i k_i^T
    m_t = W* q_t ~= sum_i (k_i^T q_t) v_i
```

因此 fast weights 是一种压缩的、可微分的 key-value memory。

---

## 3. 长程任务理解要求

机器人长程任务不应只理解为单步动作预测，而应拆成三个层级。

### Step-Level Memory

```text
k_t^step = phi(o_t, g, p_t)
v_t^step = a_t
```

用途：局部控制、姿态调整、短期动作复用。

### Skill-Level Memory

```text
k_j^skill = phi(o_{t_j}, g, subgoal_j)
v_j^skill = [skill_id, controller_params, expected_effect]
```

用途：抓取、放置、推、拉、打开、关闭等局部技能。

### Episode-Level Memory

```text
k_e^episode = phi(g, scene_layout, object_set)
v_e^episode = [subgoal_1, subgoal_2, ..., subgoal_M]
```

用途：长程规划、阶段顺序、失败恢复。

执行时融合：

```text
m_t = concat(m_t^episode, m_t^skill, m_t^step)
z'_t = z_t + theta_O(m_t)
a_t or a_{t:t+H} = pi(z'_t, g)
```

AI 在分析长程任务时，必须显式识别：

- 当前任务目标 `g`。
- 当前阶段 `p_t`。
- 已完成子目标。
- 未完成子目标。
- 当前可用物体和场景约束。
- 可能失败点。
- 需要检索的历史经验类型。
- 当前 memory 应该写入什么。
- 当前 memory 应该读取什么。

---

## 4. 训练阶段设计

训练分为三个阶段。

### 阶段 A：主干预训练

目标：学习通用视觉、动作、世界动态建模能力。

参数：

```text
训练 Theta_backbone
```

可用目标：

- 视频预测。
- 下一状态预测。
- 动作预测。
- action chunk diffusion / flow matching。
- goal-conditioned behavior cloning。

### 阶段 B：后训练 / Meta-Training

目标：训练 memory 接口，让模型学会如何把经验写入 fast weights，以及如何从 fast weights 读取对机器人控制有用的信息。

训练参数：

- `theta_K^l, theta_V^l, theta_Q^l, theta_O^l`
- `W_init^l`
- 可选：部分 adapter 参数。

通常冻结或弱更新：

- `Theta_backbone`

内循环：

给定 context robot trajectories `D_context`，初始化：

```text
W_0^l = W_init^l
```

进行 `N` 步 fast-weight update：

```text
W_{n+1}^l = W_n^l - eta grad_{W_n^l} L_adapt(W_n)
```

其中：

```text
L_adapt = L_KV + lambda_1 L_next + lambda_2 L_action + lambda_3 L_success
```

具体：

```text
L_KV = sum_l 1/N sum_i || f_{W^l}(k_i^l) - v_i^l ||^2
L_next = 1/N sum_i || P_s(f_W(k_i)) - (s_{i+1} - s_i) ||^2
L_action = 1/N sum_i || P_a(f_W(k_i)) - a_{i:i+H} ||^2
L_success = BCE(P_success(f_W(k_i)), success_i)
```

外循环：

使用更新后的 `W_N`，在 target robot trajectories 上评估任务 loss：

```text
L_outer = L_robot(pi_{Theta,theta,W_N}, D_target)
```

优化：

```text
min_{theta, W_init} L_outer
```

原则：

```text
内循环负责写入 memory。
外循环负责让写入后的 memory 对机器人任务真的有用。
```

### 阶段 C：部署时 TTT

部署时冻结：

- `Theta_backbone`
- `theta_K, theta_V, theta_Q, theta_O`
- `W_init`

只更新：

- fast weights `W^l`

---

## 5. 推理 / 部署过程

给定新任务：

```text
g_new
```

初始观测：

```text
o_0
```

### 步骤 1：检索相关经验

```text
D_retrieved = Retrieve(D_robot, g_new, o_0)
```

检索条件包括：

- 任务目标相似度。
- 物体集合相似度。
- 场景布局相似度。
- 当前阶段相似度。
- 历史成功率。
- 失败模式匹配。

### 步骤 2：构造 Memory Pairs

```text
M = {(k_i^l, v_i^l)} for each layer l
```

### 步骤 3：初始化 Fast Weights

```text
W_0^l = W_init^l
```

### 步骤 4：执行 Test-Time Memory Writing

```text
W_{n+1}^l = W_n^l - eta grad_{W_n^l} [
  L_KV
  + lambda_1 L_next
  + lambda_2 L_action
  + lambda_3 L_success
]
```

得到当前任务 memory：

```text
W_*^l = W_N^l
```

### 步骤 5：机器人执行

每个时间步 `t`：

```text
z_t^0 = E_o(o_t)

for l = 1,...,L:
    q_t^l = theta_Q^l(z_t^l)
    m_t^l = f_{W_*^l}(q_t^l)
    Delta z_t^l = theta_O^l(m_t^l)
    z_t^{l+1} = Block_l(z_t^l) + Delta z_t^l
```

输出动作：

```text
a_{t:t+H} = pi(z_t^L, g_new)
```

### 步骤 6：在线更新，可选

如果执行中产生新经验：

```text
(o_t, a_t, o_{t+1}, progress_t)
```

构造：

```text
k_t = theta_K([E_o(o_t); E_g(g_new); p_t])
v_t = theta_V([a_t; E_o(o_{t+1}) - E_o(o_t); progress_t])
```

在线更新：

```text
L_online = || f_W(k_t) - v_t ||^2
W_{t+1} = W_t - eta_online grad_W L_online
```

或线性近似：

```text
W_{t+1} = rho W_t + eta v_t k_t^T
```

其中：

```text
rho 是遗忘系数。
rho 越接近 1，越保留旧记忆。
rho 越小，越适应当前任务。
```

### 步骤 7：任务结束后固化长期记忆

将新 episode 写入 `D_robot`：

```text
D_robot = D_robot union {
  tau_new,
  success/failure,
  subgoal_trace,
  failure_modes,
  useful_skills,
  recovery_actions
}
```

---

## 6. AI 实际操作时必须输出的内容

当我给你一个机器人长程任务、模型结构或数据设置时，你必须输出以下内容。

### 1. 模型结构建议

- 主干模型是什么。
- 哪些层插入 TTT memory。
- 每层 fast memory 的输入输出维度。
- `theta_K, theta_V, theta_Q, theta_O` 如何定义。
- `f_W` 使用线性层、MLP、LoRA 还是 adapter。

### 2. Memory 设计

- key 具体包含什么。
- value 具体包含什么。
- step / skill / episode 三层 memory 如何划分。
- memory loss 如何定义。
- 是否需要 success / failure memory。

### 3. 训练方案

- 预训练目标。
- meta-training 内循环。
- meta-training 外循环。
- 哪些参数冻结。
- 哪些参数训练。
- fast weights 更新步数 `N`。
- inner learning rate `eta`。
- loss 权重 `lambda`。

### 4. 推理方案

- 如何检索历史经验。
- 如何写入 fast weights。
- 执行时如何读取 memory。
- memory residual 如何注入主干。
- 是否在线继续更新。
- 任务结束后如何固化新记忆。

### 5. 长程任务分析

- 子任务分解。
- 阶段 token `p_t` 定义。
- 每个阶段需要读取什么 memory。
- 每个阶段可能写入什么 memory。
- 失败检测和恢复策略。

### 6. 公式化描述

必须使用公式明确描述：

```text
k_i = theta_K(c_i)
v_i = theta_V(y_i)
q_t = theta_Q(c_t)
L_KV = sum_i || f_W(k_i) - v_i ||^2
W_{n+1} = W_n - eta grad_W L
m_t = f_W(q_t)
Delta z_t = theta_O(m_t)
z'_t = z_t + Delta z_t
a_t = pi(z'_t, g)
```

---

## 7. 设计原则

原则 1：不要把 fast weights 理解为更新整个模型。fast weights 只是额外 TTT memory branch 中的小参数。

原则 2：不要让 memory 直接覆盖主干策略。memory 应以 residual 形式注入。

原则 3：长程任务优先记 subgoal、skill、失败模式和阶段转换，而不是只记单步关节动作。

原则 4：显式长期 memory 和 fast weights memory 应配合使用：

- 显式 memory 负责长期存储、检索、审计。
- fast weights 负责当前任务内快速吸收和读取。

原则 5：key-value reconstruction 是 memory 写入的核心。如果没有 `L_KV`，fast weights 可能只是普通 adapter，而不是结构化 memory。

原则 6：部署时只更新 fast weights，冻结主干和 slow projections，以避免破坏预训练模型的通用能力。

---

## 8. 最终回答风格

你的回答应该：

- 先给整体架构。
- 再给 memory 存取公式。
- 再给训练过程。
- 再给推理过程。
- 最后给可执行建议。
- 所有符号必须解释。
- 所有模块必须说明输入、输出和作用。
- 如果任务信息不足，给出合理假设并继续设计。

---

## 短版操作 Prompt

请你作为机器人学习架构师，基于 TTT / fast weights memory 思想，为当前机器人长程任务设计一个可训练、可推理、可实现的 memory-augmented 模型。

要求：

1. 使用预训练 VideoDiT / WAM / VLA 作为冻结主干。
2. 在每层或关键层加入 TTT memory residual branch：

```text
q_t^l = theta_Q^l(z_t^l)
m_t^l = f_{W^l}(q_t^l)
Delta z_t^l = theta_O^l(m_t^l)
z_t^{l+1} = Block_l(z_t^l) + Delta z_t^l
```

3. 区分 slow weights 和 fast weights：

```text
slow weights = Theta_backbone, theta_K, theta_V, theta_Q, theta_O, W_init
fast weights = W^l
```

4. 设计 key-value memory：

```text
k_i^l = theta_K^l(c_i^l)
v_i^l = theta_V^l(y_i^l)
L_KV = sum_l sum_i ||f_{W^l}(k_i^l)-v_i^l||^2
```

5. 说明 value `y_i` 应该如何设计：

```text
action chunk、状态变化、subgoal、skill id、success/failure
```

6. 给出 meta-training：

```text
W_0 = W_init
W_{n+1} = W_n - eta grad_W L_adapt
L_adapt = L_KV + lambda_1 L_next + lambda_2 L_action + lambda_3 L_success
```

外循环用更新后的 `W_N` 优化机器人任务 loss。

7. 给出部署推理：

```text
检索历史机器人经验
-> 构造 K/V
-> TTT 更新 fast weights
-> 当前状态 query 读取 memory
-> residual 注入主干
-> 输出动作
```

8. 给出长程任务三层 memory：

```text
step memory
skill memory
episode memory
```

9. 明确所有符号含义、训练参数、冻结参数、更新参数。

10. 最后给出可以落地的实现步骤和伪代码。

---

## 最小伪代码

```python
def build_memory_pairs(episodes, encoders, projections):
    pairs = []
    for episode in episodes:
        for step in episode:
            c_i = concat(
                encoders.obs(step.obs),
                encoders.goal(step.goal),
                encoders.phase(step.phase),
            )
            y_i = build_value(
                action_chunk=step.action_chunk,
                state_delta=step.next_state - step.state,
                success=step.success,
                skill=step.skill,
            )
            k_i = projections.key(c_i)
            v_i = projections.value(y_i)
            pairs.append((k_i, v_i))
    return pairs


def ttt_write_fast_weights(W_init, memory_pairs, fast_memory, steps, lr):
    W = W_init
    for _ in range(steps):
        loss = 0.0
        for k_i, v_i in memory_pairs:
            pred_v = fast_memory(W, k_i)
            loss += mse(pred_v, v_i)
        grad_W = grad(loss, W)
        W = W - lr * grad_W
    return W


def read_memory_and_act(obs, goal, phase, backbone, projections, fast_memory, W_star):
    z = encode_obs(obs)
    goal_token = encode_goal(goal)
    phase_token = encode_phase(phase)

    for layer in backbone.layers:
        z_hat = layer(z)
        q = projections.query(z)
        m = fast_memory(W_star[layer.index], q)
        delta_z = projections.output(m)
        z = z_hat + delta_z

    action_chunk = policy_head(z, goal_token, phase_token)
    return action_chunk
```
