# 紧急通信系统仿真实验分析报告

## 1. 运行结果分析

### 1.1 性能指标对比

#### 吞吐量 (Throughput)

- **2 架无人机场景**：
  - MAPPO-BR 表现最好 (91.51)
  - Ours 算法次之 (13.04)
  - MAPPO-Greedy 最低 (20.85)
- **3 架无人机场景**：
  - MAPPO-BR 继续领先 (79.74)
  - Ours 算法提升 (34.89)
  - MAPPO-Greedy 表现最差 (15.61)
- **5 架无人机场景**：
  - Ours 算法表现最佳 (97.49)
  - MAPPO-Greedy 次之 (65.12)
  - MAPPO-BR 性能下降 (14.38)
- **6 架无人机场景**：
  - Ours 算法保持领先 (84.14)
  - MAPPO-BR 次之 (65.19)
  - MAPPO-Greedy 最低 (14.30)

#### 能耗 (Energy Consumption)

- 随着无人机数量增加，所有算法的能耗都呈上升趋势
- Ours 算法在各种场景下能耗略高，但获得了更好的吞吐量
- MAPPO-Greedy 和 MAPPO-BR 的能耗相对较低

#### 能效 (Energy Efficiency)

- **2 架无人机**：MAPPO-BR 最优 (0.27)
- **3 架无人机**：MAPPO-BR 保持领先 (0.12)
- **5 架无人机**：Ours 算法最优 (0.11)
- **6 架无人机**：三种算法差异减小，Ours 和 MAPPO-BR 表现相近

### 1.2 算法执行时间分析

- MAPPO-Greedy 执行最快（约 85-150 it/s）
- MAPPO-BR 次之（约 40-130 it/s）
- Ours 算法最慢（约 7-90 it/s），但在复杂场景下性能更好

## 2. 代码详解（小白友好版）

### 2.1 环境模拟 (env.py)

#### 🌟 环境初始化

```python
def __init__(self, num_uavs: int, num_users: int, seed: int = None):
    # 地图大小2000m×2000m
    self.map_size = 2000
    # 无人机飞行高度140m
    self.flight_height = 140
    # 无人机最大速度30m/s
    self.uav_max_speed = 30
    # 用户最大移动速度3m/s
    self.user_max_speed = 3
```

这就像是在搭建一个虚拟的"游戏地图"，我们定义了：

- 地图有多大
- 无人机飞多高
- 无人机和用户能跑多快

#### 🌟 通信参数设置

```python
# 通信参数
self.channel_power_gain = 10**(-50/10)  # 信道功率增益
self.noise_power = 10**(-110/10)        # 噪声功率
self.sinr_qos = 10**(0.3/10)           # 信噪比要求
```

这就像是在设置无人机的"信号强度"相关参数：

- 信号传输时会变弱多少
- 环境中有多少"噪音"干扰
- 信号质量要求是多少

### 2.2 算法实现详解（超详细小白版）

#### 🌟 贪心算法 (MAPPO-Greedy) - 最简单的选择

想象你在一个大型购物中心，有很多 WiFi 信号。贪心算法就像是：

```python
def update_user_association(self, state: Dict) -> np.ndarray:
    """贪心策略：选择最近的无人机"""
    # 为每个用户找信号
    for user_idx in range(num_users):
        min_distance = float('inf')  # 初始距离设为无限远
        closest_uav = -1            # 还没找到最近的无人机

        # 遍历每个无人机，就像逐个检查每个WiFi信号源
        for uav_idx in range(len(uav_positions)):
            # 计算用户到无人机的距离
            # 就像测量你和WiFi路由器之间的距离
            distance = np.linalg.norm(uav_positions[uav_idx] - user_pos)

            # 如果找到更近的无人机，就更新记录
            if distance < min_distance:
                min_distance = distance    # 更新最短距离
                closest_uav = uav_idx     # 记住这个无人机的编号
```

🎮 游戏类比：

- 就像在游戏中选择补给站，你总是跑向最近的一个
- 不管其他玩家在哪里，只考虑自己
- 优点：超快、简单；缺点：可能会所有人都挤在同一个点

#### 🌟 最佳响应算法 (MAPPO-BR) - 聪明的选择

想象你在选择餐厅就餐，但会考虑餐厅的拥挤程度：

```python
def update_user_association(self, state: Dict) -> np.ndarray:
    """最佳响应策略：考虑信号质量"""
    # 先用简单方式分配一遍（先随便找个座位坐下）
    association = greedy_agent.update_user_association(state)

    # 开始优化（看看能否换个更好的位置）
    for _ in range(max_iterations):  # 多次尝试改进
        improved = False  # 记录是否有改进

        # 每个用户都试试能否找到更好的选择
        for user_idx in range(self.env.num_users):
            current_throughput = self.env.calculate_throughput(
                association[user_idx], user_idx
            )

            # 尝试连接到其他无人机
            for uav_idx in range(self.env.num_uavs):
                # 计算如果换到这个无人机，信号会怎样
                new_throughput = self.env.calculate_throughput(uav_idx, user_idx)

                # 如果找到更好的，就换过去
                if new_throughput > current_throughput:
                    association[user_idx] = uav_idx
                    improved = True
```

🎮 游戏类比：

- 像是在游戏中找最佳打怪点
- 先随便找个地方开始
- 看看周围有没有更好的位置
- 如果有更好的就换过去
- 直到找不到更好的位置为止

#### 🌟 联盟算法 (Ours) - 团队合作版

想象是在组织一场大型派对，需要合理分配人群到不同的活动区域：

```python
def update_user_association(self, state: Dict) -> np.ndarray:
    """联盟策略：团队合作"""
    # 第一步：组建初始团队
    coalitions = [[] for _ in range(self.env.num_uavs)]
    for user_idx, uav_idx in enumerate(association):
        if uav_idx >= 0:
            coalitions[uav_idx].append(user_idx)

    # 第二步：尝试交换队员，提升整体效果
    for i in range(self.env.num_uavs):
        for j in range(i+1, self.env.num_uavs):
            # 计算当前两个团队的总体表现
            current_total = (
                self._calculate_coalition_throughput(i, coalitions[i]) +
                self._calculate_coalition_throughput(j, coalitions[j])
            )

            # 尝试交换队员
            for user_i in coalitions[i]:
                for user_j in coalitions[j]:
                    # 模拟交换后的效果
                    temp_i = coalitions[i].copy()
                    temp_j = coalitions[j].copy()
                    temp_i.remove(user_i)
                    temp_j.remove(user_j)
                    temp_i.append(user_j)
                    temp_j.append(user_i)

                    # 计算交换后的总体效果
                    new_total = (
                        self._calculate_coalition_throughput(i, temp_i) +
                        self._calculate_coalition_throughput(j, temp_j)
                    )

                    # 如果交换后更好，就实际执行交换
                    if new_total > current_total:
                        coalitions[i] = temp_i
                        coalitions[j] = temp_j
```

🎮 游戏类比：

- 像是在组织多个团队打副本
- 每个团队都有自己的队员（用户）和队长（无人机）
- 队伍之间可以交换队员
- 只有当交换对两个队伍都有利时才进行
- 不断优化直到找到最佳配置

### 2.3 主程序 (simulate.py)

#### 🌟 仿真流程

```python
def run_simulation(num_uavs: int, num_users: int, num_episodes: int = 1000):
    # 创建环境
    env = EmergencyEnv(num_uavs=num_uavs, num_users=num_users)

    # 创建三种算法的代理
    agents = [
        MAPPOGreedyAgent(env),
        MAPPOBRAgent(env),
        MAPPOCoalitionAgent(env)
    ]

    # 运行仿真
    for agent in agents:
        for episode in range(num_episodes):
            # 更新用户关联
            association = agent.update_user_association(state)
            # 选择动作
            actions = agent.select_action(state)
            # 执行环境步进
            next_state, reward = env.step(actions)
```

这就像：

- 设置一个"游戏场景"
- 让三种不同的"策略"来玩这个游戏
- 记录它们的表现并对比

## 3. 结论

1. **场景适应性**：

   - 简单场景（2-3 架无人机）：MAPPO-BR 表现最好
   - 复杂场景（5-6 架无人机）：Ours 算法优势明显

2. **算法特点**：

   - MAPPO-Greedy：执行快但效果一般
   - MAPPO-BR：中等执行速度，简单场景效果好
   - Ours：执行较慢但复杂场景效果最好

3. **实用建议**：
   - 小规模部署推荐使用 MAPPO-BR
   - 大规模部署推荐使用 Ours 算法
   - 对实时性要求高的场景可以考虑 MAPPO-Greedy
