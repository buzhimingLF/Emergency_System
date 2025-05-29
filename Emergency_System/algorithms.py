import numpy as np
from typing import List, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from env import EmergencyEnv

class MultiUAVAgent:
    """
    多无人机代理基类
    实现不同的用户关联策略
    """
    def __init__(self, env: EmergencyEnv):
        self.env = env
        self.name = "BaseAgent"
    
    def select_action(self, state: Dict) -> np.ndarray:
        """选择无人机动作"""
        # 默认实现：无人机不移动
        return np.zeros((self.env.num_uavs, 3))
    
    def update_user_association(self, state: Dict) -> np.ndarray:
        """更新用户关联"""
        # 基类中不实现具体策略
        pass


class MAPPOGreedyAgent(MultiUAVAgent):
    """
    MAPPO-Greedy算法
    用户选择最近的无人机进行关联
    """
    def __init__(self, env: EmergencyEnv):
        super().__init__(env)
        self.name = "MAPPO-Greedy"
        
        # MAPPO策略网络
        self.actor_net = ActorNetwork(input_dim=6, output_dim=3, hidden_dim=64)
        self.critic_net = CriticNetwork(input_dim=6, output_dim=1, hidden_dim=64)
        self.actor_optimizer = optim.Adam(self.actor_net.parameters(), lr=0.0003)
        self.critic_optimizer = optim.Adam(self.critic_net.parameters(), lr=0.0003)
        
        # 经验缓冲区
        self.buffer = {
            'states': [],
            'actions': [],
            'rewards': [],
            'next_states': [],
            'log_probs': [],
            'values': []
        }
    
    def update_user_association(self, state: Dict) -> np.ndarray:
        """
        贪婪策略：用户选择最近的无人机
        """
        uav_positions = state['uav_positions']
        user_positions = state['user_positions']
        num_users = len(user_positions)
        
        # 初始化用户关联
        association = np.full(num_users, -1)
        
        # 计算每个用户到每个无人机的距离
        for user_idx in range(num_users):
            min_distance = float('inf')
            closest_uav = -1
            
            for uav_idx in range(len(uav_positions)):
                # 计算用户到无人机的2D距离
                user_pos = np.append(user_positions[user_idx], 0)  # 用户在地面，z=0
                distance = np.linalg.norm(uav_positions[uav_idx] - user_pos)
                
                if distance < min_distance:
                    min_distance = distance
                    closest_uav = uav_idx
            
            # 关联到最近的无人机
            association[user_idx] = closest_uav
        
        return association
    
    def select_action(self, state: Dict) -> np.ndarray:
        """使用MAPPO策略选择无人机动作"""
        uav_positions = state['uav_positions']
        user_positions = state['user_positions']
        user_association = state['user_association']
        
        actions = np.zeros((self.env.num_uavs, 3))
        log_probs_list = []
        values_list = []
        
        for uav_idx in range(self.env.num_uavs):
            # 获取关联到该无人机的用户
            associated_users = np.where(user_association == uav_idx)[0]
            
            if len(associated_users) > 0:
                # 计算关联用户的中心位置
                center_x = np.mean(user_positions[associated_users, 0])
                center_y = np.mean(user_positions[associated_users, 1])
                
                # 构建状态特征：[uav_x, uav_y, uav_z, center_x, center_y, num_users]
                features = np.array([
                    uav_positions[uav_idx, 0],
                    uav_positions[uav_idx, 1],
                    uav_positions[uav_idx, 2],
                    center_x,
                    center_y,
                    len(associated_users)
                ])
                
                # 转换为张量
                state_tensor = torch.FloatTensor(features)
                
                # 获取动作分布和值函数
                mu, sigma = self.actor_net(state_tensor)
                value = self.critic_net(state_tensor)
                
                # 从动作分布中采样
                action_dist = torch.distributions.Normal(mu, sigma)
                action = action_dist.sample()
                log_prob = action_dist.log_prob(action).sum()
                
                # 保存动作、对数概率和值函数
                actions[uav_idx, :2] = action.detach().numpy()[:2]  # 只使用x和y方向的动作
                log_probs_list.append(log_prob.reshape(1))  # 不 detach
                values_list.append(value.reshape(1))  # 不 detach
            else:
                # 对于没有关联用户的无人机，添加零值
                log_probs_list.append(torch.zeros(1))  # 使用1维零张量
                values_list.append(torch.zeros(1))  # 使用1维零张量
        
        # 保存到缓冲区
        self.buffer['states'].append(state)
        self.buffer['actions'].append(actions)
        self.buffer['log_probs'].append(torch.cat(log_probs_list))  # 使用cat而不是stack
        self.buffer['values'].append(torch.cat(values_list))  # 使用cat而不是stack
        
        return actions
    
    def train(self, next_state, reward, done):
        """训练MAPPO策略"""
        # 保存奖励和下一个状态
        self.buffer['rewards'].append(reward)
        self.buffer['next_states'].append(next_state)
        
        # 如果回合结束，进行策略更新
        if done:
            self._update_policy()
            self._clear_buffer()
    
    def _update_policy(self):
        """更新MAPPO策略"""
        # 如果缓冲区为空，不进行更新
        if len(self.buffer['states']) == 0:
            return
        
        # 计算折扣回报和优势函数
        gamma = 0.99  # 折扣因子
        lambda_ = 0.95  # GAE参数
        
        # 获取所有值函数估计和对数概率
        values = torch.stack([v.mean() for v in self.buffer['values']])  # 对每个时间步取平均
        log_probs = torch.stack([lp.mean() for lp in self.buffer['log_probs']])  # 对每个时间步取平均
        
        # 获取所有奖励并确保长度一致
        rewards = torch.FloatTensor(self.buffer['rewards'][:len(values)])  # 截断到与values相同长度
        
        # 计算折扣回报
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + gamma * R
            returns.insert(0, R)
        returns = torch.FloatTensor(returns)
        
        # 标准化回报
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        # 计算优势函数
        advantages = returns - values.detach()
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 确保维度匹配
        min_length = min(len(log_probs), len(advantages))
        log_probs = log_probs[:min_length]
        advantages = advantages[:min_length]
        values = values[:min_length]
        returns = returns[:min_length]
        
        # 策略梯度更新
        if len(log_probs) > 0 and len(advantages) > 0:
            # 策略损失
            policy_loss = -(log_probs * advantages).mean()
            
            # 值函数损失
            value_loss = F.mse_loss(values, returns)
            
            # 梯度清零
            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            
            # 反向传播
            policy_loss.backward()
            value_loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.actor_net.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.critic_net.parameters(), 0.5)
            
            # 更新参数
            self.actor_optimizer.step()
            self.critic_optimizer.step()
    
    def _clear_buffer(self):
        """清空经验缓冲区"""
        for key in self.buffer:
            self.buffer[key] = []


class MAPPOBRAgent(MultiUAVAgent):
    """
    MAPPO-BR算法
    基于最佳响应博弈的用户关联
    """
    def __init__(self, env: EmergencyEnv):
        super().__init__(env)
        self.name = "MAPPO-BR"
        
        # MAPPO策略网络（与MAPPOGreedyAgent相同）
        self.actor_net = ActorNetwork(input_dim=6, output_dim=3, hidden_dim=64)
        self.critic_net = CriticNetwork(input_dim=6, output_dim=1, hidden_dim=64)
        self.actor_optimizer = optim.Adam(self.actor_net.parameters(), lr=0.0003)
        self.critic_optimizer = optim.Adam(self.critic_net.parameters(), lr=0.0003)
        
        # 经验缓冲区
        self.buffer = {
            'states': [],
            'actions': [],
            'rewards': [],
            'next_states': [],
            'log_probs': [],
            'values': []
        }
    
    def update_user_association(self, state: Dict) -> np.ndarray:
        """
        最佳响应博弈策略
        迭代优化用户关联，最大化吞吐量
        """
        # 初始化用户关联（使用贪婪策略作为初始值）
        greedy_agent = MAPPOGreedyAgent(self.env)
        association = greedy_agent.update_user_association(state)
        
        # 保存当前环境状态
        original_association = self.env.user_association.copy()
        
        # 设置初始关联
        self.env.update_user_association(association)
        
        # 迭代优化
        max_iterations = 10
        for _ in range(max_iterations):
            improved = False
            
            # 对每个用户进行最佳响应
            for user_idx in range(self.env.num_users):
                current_uav = association[user_idx]
                best_uav = current_uav
                max_throughput = self.env.calculate_throughput(current_uav, user_idx) if current_uav >= 0 else 0
                
                # 尝试关联到每个无人机
                for uav_idx in range(self.env.num_uavs):
                    if uav_idx == current_uav:
                        continue
                    
                    # 临时更改关联
                    association[user_idx] = uav_idx
                    self.env.update_user_association(association)
                    
                    # 计算新的吞吐量
                    new_throughput = self.env.calculate_throughput(uav_idx, user_idx)
                    
                    # 如果吞吐量更高，更新最佳无人机
                    if new_throughput > max_throughput:
                        max_throughput = new_throughput
                        best_uav = uav_idx
                        improved = True
                
                # 恢复到最佳关联
                association[user_idx] = best_uav
                self.env.update_user_association(association)
            
            # 如果没有改进，停止迭代
            if not improved:
                break
        
        # 恢复环境状态
        self.env.update_user_association(original_association)
        
        return association
    
    def select_action(self, state: Dict) -> np.ndarray:
        """使用MAPPO策略选择无人机动作（与MAPPOGreedyAgent相同）"""
        uav_positions = state['uav_positions']
        user_positions = state['user_positions']
        user_association = state['user_association']
        
        actions = np.zeros((self.env.num_uavs, 3))
        log_probs = []
        values = []
        
        for uav_idx in range(self.env.num_uavs):
            # 获取关联到该无人机的用户
            associated_users = np.where(user_association == uav_idx)[0]
            
            if len(associated_users) > 0:
                # 计算关联用户的中心位置
                center_x = np.mean(user_positions[associated_users, 0])
                center_y = np.mean(user_positions[associated_users, 1])
                
                # 构建状态特征：[uav_x, uav_y, uav_z, center_x, center_y, num_users]
                features = np.array([
                    uav_positions[uav_idx, 0],
                    uav_positions[uav_idx, 1],
                    uav_positions[uav_idx, 2],
                    center_x,
                    center_y,
                    len(associated_users)
                ])
                
                # 转换为张量
                state_tensor = torch.FloatTensor(features)
                
                # 获取动作分布和值函数
                mu, sigma = self.actor_net(state_tensor)
                value = self.critic_net(state_tensor)
                
                # 从动作分布中采样
                action_dist = torch.distributions.Normal(mu, sigma)
                action = action_dist.sample()
                log_prob = action_dist.log_prob(action).sum()
                
                # 保存动作、对数概率和值函数
                actions[uav_idx, :2] = action.detach().numpy()[:2]  # 只使用x和y方向的动作
                log_probs.append(log_prob.detach())
                values.append(value.detach())
            
        # 保存到缓冲区
        self.buffer['states'].append(state)
        self.buffer['actions'].append(actions)
        self.buffer['log_probs'].append(log_probs)
        self.buffer['values'].append(values)
        
        return actions
    
    def train(self, next_state, reward, done):
        """训练MAPPO策略（与MAPPOGreedyAgent相同）"""
        # 保存奖励和下一个状态
        self.buffer['rewards'].append(reward)
        self.buffer['next_states'].append(next_state)
        
        # 如果回合结束，进行策略更新
        if done:
            self._update_policy()
            self._clear_buffer()
    
    def _update_policy(self):
        """更新MAPPO策略"""
        # 如果缓冲区为空，不进行更新
        if len(self.buffer['states']) == 0:
            return
        
        # 计算折扣回报和优势函数
        gamma = 0.99  # 折扣因子
        lambda_ = 0.95  # GAE参数
        
        # 获取所有值函数估计
        values = []
        for vals in self.buffer['values']:
            for val in vals:
                values.append(val)
        values = torch.stack(values) if values else torch.tensor([])
        
        # 获取所有奖励
        rewards = torch.FloatTensor(self.buffer['rewards'])
        
        # 计算折扣回报
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + gamma * R
            returns.insert(0, R)
        returns = torch.FloatTensor(returns)
        
        # 标准化回报
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        # 计算优势函数
        advantages = returns - values.detach()
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 获取所有动作和对数概率
        log_probs = []
        for lps in self.buffer['log_probs']:
            for lp in lps:
                log_probs.append(lp)
        log_probs = torch.stack(log_probs) if log_probs else torch.tensor([])
        
        # 确保维度匹配
        min_length = min(len(log_probs), len(advantages))
        log_probs = log_probs[:min_length]
        advantages = advantages[:min_length]
        values = values[:min_length]
        returns = returns[:min_length]
        
        # 策略梯度更新
        if len(log_probs) > 0 and len(advantages) > 0:
            # 策略损失
            policy_loss = -(log_probs * advantages).mean()
            
            # 值函数损失
            value_loss = F.mse_loss(values, returns)
            
            # 梯度清零
            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            
            # 反向传播
            policy_loss.backward()
            value_loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.actor_net.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.critic_net.parameters(), 0.5)
            
            # 更新参数
            self.actor_optimizer.step()
            self.critic_optimizer.step()
    
    def _clear_buffer(self):
        """清空经验缓冲区"""
        for key in self.buffer:
            self.buffer[key] = []


class MAPPOCoalitionAgent(MultiUAVAgent):
    """
    论文算法：基于联盟的分布式博弈+MAPPO
    """
    def __init__(self, env: EmergencyEnv):
        super().__init__(env)
        self.name = "Ours"
        
        # MAPPO策略网络（与其他代理相同）
        self.actor_net = ActorNetwork(input_dim=6, output_dim=3, hidden_dim=64)
        self.critic_net = CriticNetwork(input_dim=6, output_dim=1, hidden_dim=64)
        self.actor_optimizer = optim.Adam(self.actor_net.parameters(), lr=0.0003)
        self.critic_optimizer = optim.Adam(self.critic_net.parameters(), lr=0.0003)
        
        # 经验缓冲区
        self.buffer = {
            'states': [],
            'actions': [],
            'rewards': [],
            'next_states': [],
            'log_probs': [],
            'values': []
        }
    
    def update_user_association(self, state: Dict) -> np.ndarray:
        """
        基于联盟的分布式博弈策略
        用户跨联盟交换，基于总吞吐量提升
        """
        # 初始化用户关联（使用最佳响应博弈策略作为初始值）
        br_agent = MAPPOBRAgent(self.env)
        association = br_agent.update_user_association(state)
        
        # 保存当前环境状态
        original_association = self.env.user_association.copy()
        
        # 设置初始关联
        self.env.update_user_association(association)
        
        # 初始化联盟（每个无人机及其关联的用户形成一个联盟）
        coalitions = [[] for _ in range(self.env.num_uavs)]
        for user_idx, uav_idx in enumerate(association):
            if uav_idx >= 0:
                coalitions[uav_idx].append(user_idx)
        
        # 迭代优化
        max_iterations = 10
        for _ in range(max_iterations):
            improved = False
            
            # 尝试用户跨联盟交换
            for i in range(self.env.num_uavs):
                for j in range(i+1, self.env.num_uavs):
                    # 如果任一联盟为空，跳过
                    if not coalitions[i] or not coalitions[j]:
                        continue
                    
                    # 计算当前联盟的总吞吐量
                    current_throughput_i = self._calculate_coalition_throughput(i, coalitions[i])
                    current_throughput_j = self._calculate_coalition_throughput(j, coalitions[j])
                    current_total = current_throughput_i + current_throughput_j
                    
                    # 尝试交换用户
                    for user_i_idx in range(len(coalitions[i])):
                        for user_j_idx in range(len(coalitions[j])):
                            # 临时交换用户
                            user_i = coalitions[i][user_i_idx]
                            user_j = coalitions[j][user_j_idx]
                            
                            # 交换关联
                            temp_association = association.copy()
                            temp_association[user_i] = j
                            temp_association[user_j] = i
                            self.env.update_user_association(temp_association)
                            
                            # 创建临时联盟进行评估
                            temp_coalitions_i = coalitions[i].copy()
                            temp_coalitions_j = coalitions[j].copy()
                            
                            # 更新临时联盟
                            temp_coalitions_i[user_i_idx] = user_j
                            temp_coalitions_j[user_j_idx] = user_i
                            
                            new_throughput_i = self._calculate_coalition_throughput(i, temp_coalitions_i)
                            new_throughput_j = self._calculate_coalition_throughput(j, temp_coalitions_j)
                            new_total = new_throughput_i + new_throughput_j
                            
                            # 如果总吞吐量提高，接受交换
                            if new_total > current_total:
                                association = temp_association.copy()
                                # 更新实际联盟
                                temp_i = coalitions[i][user_i_idx]
                                coalitions[i][user_i_idx] = coalitions[j][user_j_idx]
                                coalitions[j][user_j_idx] = temp_i
                                self.env.update_user_association(association)
                                improved = True
            
            # 如果没有改进，停止迭代
            if not improved:
                break
        
        # 恢复环境状态
        self.env.update_user_association(original_association)
        
        return association
    
    def _calculate_coalition_throughput(self, uav_idx: int, user_indices: List[int]) -> float:
        """计算联盟的总吞吐量"""
        total_throughput = 0
        for user_idx in user_indices:
            total_throughput += self.env.calculate_throughput(uav_idx, user_idx)
        return total_throughput
    
    def select_action(self, state: Dict) -> np.ndarray:
        """使用MAPPO策略选择无人机动作（与其他代理相同）"""
        uav_positions = state['uav_positions']
        user_positions = state['user_positions']
        user_association = state['user_association']
        
        actions = np.zeros((self.env.num_uavs, 3))
        log_probs = []
        values = []
        
        for uav_idx in range(self.env.num_uavs):
            # 获取关联到该无人机的用户
            associated_users = np.where(user_association == uav_idx)[0]
            
            if len(associated_users) > 0:
                # 计算关联用户的中心位置
                center_x = np.mean(user_positions[associated_users, 0])
                center_y = np.mean(user_positions[associated_users, 1])
                
                # 构建状态特征：[uav_x, uav_y, uav_z, center_x, center_y, num_users]
                features = np.array([
                    uav_positions[uav_idx, 0],
                    uav_positions[uav_idx, 1],
                    uav_positions[uav_idx, 2],
                    center_x,
                    center_y,
                    len(associated_users)
                ])
                
                # 转换为张量
                state_tensor = torch.FloatTensor(features)
                
                # 获取动作分布和值函数
                mu, sigma = self.actor_net(state_tensor)
                value = self.critic_net(state_tensor)
                
                # 从动作分布中采样
                action_dist = torch.distributions.Normal(mu, sigma)
                action = action_dist.sample()
                log_prob = action_dist.log_prob(action).sum()
                
                # 保存动作、对数概率和值函数
                actions[uav_idx, :2] = action.detach().numpy()[:2]  # 只使用x和y方向的动作
                log_probs.append(log_prob.detach())
                values.append(value.detach())
            
        # 保存到缓冲区
        self.buffer['states'].append(state)
        self.buffer['actions'].append(actions)
        self.buffer['log_probs'].append(log_probs)
        self.buffer['values'].append(values)
        
        return actions
    
    def train(self, next_state, reward, done):
        """训练MAPPO策略（与其他代理相同）"""
        # 保存奖励和下一个状态
        self.buffer['rewards'].append(reward)
        self.buffer['next_states'].append(next_state)
        
        # 如果回合结束，进行策略更新
        if done:
            self._update_policy()
            self._clear_buffer()
    
    def _update_policy(self):
        """更新MAPPO策略"""
        # 如果缓冲区为空，不进行更新
        if len(self.buffer['states']) == 0:
            return
        
        # 计算折扣回报和优势函数
        gamma = 0.99  # 折扣因子
        lambda_ = 0.95  # GAE参数
        
        # 获取所有值函数估计
        values = []
        for vals in self.buffer['values']:
            for val in vals:
                values.append(val)
        values = torch.stack(values) if values else torch.tensor([])
        
        # 获取所有奖励
        rewards = torch.FloatTensor(self.buffer['rewards'])
        
        # 计算折扣回报
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + gamma * R
            returns.insert(0, R)
        returns = torch.FloatTensor(returns)
        
        # 标准化回报
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        # 计算优势函数
        advantages = returns - values.detach()
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 获取所有动作和对数概率
        log_probs = []
        for lps in self.buffer['log_probs']:
            for lp in lps:
                log_probs.append(lp)
        log_probs = torch.stack(log_probs) if log_probs else torch.tensor([])
        
        # 确保维度匹配
        min_length = min(len(log_probs), len(advantages))
        log_probs = log_probs[:min_length]
        advantages = advantages[:min_length]
        values = values[:min_length]
        returns = returns[:min_length]
        
        # 策略梯度更新
        if len(log_probs) > 0 and len(advantages) > 0:
            # 策略损失
            policy_loss = -(log_probs * advantages).mean()
            
            # 值函数损失
            value_loss = F.mse_loss(values, returns)
            
            # 梯度清零
            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            
            # 反向传播
            policy_loss.backward()
            value_loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.actor_net.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.critic_net.parameters(), 0.5)
            
            # 更新参数
            self.actor_optimizer.step()
            self.critic_optimizer.step()
    
    def _clear_buffer(self):
        """清空经验缓冲区"""
        for key in self.buffer:
            self.buffer[key] = []


# 神经网络模型定义
class ActorNetwork(nn.Module):
    """Actor网络，输出动作均值和标准差"""
    def __init__(self, input_dim, output_dim, hidden_dim):
        super(ActorNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mu_head = nn.Linear(hidden_dim, output_dim)
        self.sigma_head = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mu = self.mu_head(x)
        sigma = F.softplus(self.sigma_head(x)) + 0.001  # 确保标准差为正
        return mu, sigma


class CriticNetwork(nn.Module):
    """Critic网络，输出值函数"""
    def __init__(self, input_dim, output_dim, hidden_dim):
        super(CriticNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.value_head = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        value = self.value_head(x)
        return value 