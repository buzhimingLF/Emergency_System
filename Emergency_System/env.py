import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple

class EmergencyEnv:
    """
    紧急通信系统环境类
    实现动态用户移动、无人机碰撞检测、吞吐量计算和能耗计算
    """
    def __init__(self, num_uavs: int, num_users: int, seed: int = None):
        # 表4-1参数设置
        self.map_size = 2000  # 地图大小2000m×2000m
        self.flight_height = 140  # 飞行高度140m
        self.uav_max_speed = 30  # 无人机最大速度30m/s
        self.user_max_speed = 3  # 用户最大移动速度3m/s
        
        # 表4-1通信参数
        self.channel_power_gain = 10**(-50/10)  # 信道功率增益-50dBm
        self.noise_power = 10**(-110/10)  # 噪声功率-110dBm
        self.sensing_requirement = 10**(-3/10)  # 感知要求-3dB
        self.sinr_qos = 10**(0.3/10)  # 信噪比QoS要求0.3dB
        
        # 表4-1 LOS参数
        self.los_param_c = 10  # LOS参数C=10
        self.los_param_d = 0.6  # LOS参数D=0.6
        
        # 表4-1能耗参数
        self.hovering_profile_power = 112.2  # 空中基站悬停时叶片的剖面功率P₀ (W)
        self.hovering_induced_power = 10.5  # 空中基站悬停时叶片的诱导功率P₁ (W)
        self.blade_tip_speed = 60  # 空中基站旋翼叶片的叶尖速度Utip (m/s)
        self.hovering_induced_velocity = 2.486  # 空中基站悬停时旋翼叶片的平均诱导速度V₀ (m/s)
        
        # 其他环境参数
        self.collision_threshold = 50  # 无人机碰撞阈值50m
        self.num_uavs = num_uavs
        self.num_users = num_users
        self.rng = np.random.RandomState(seed)
        
        # 状态变量
        self.uav_positions = None  # 无人机位置 [num_uavs, 3]
        self.user_positions = None  # 用户位置 [num_users, 2]
        self.user_association = None  # 用户关联 [num_users]
        self.uav_velocities = None  # 无人机速度 [num_uavs, 3]
        
        # 初始化环境
        self.reset()
    
    def reset(self):
        """重置环境状态"""
        # 随机初始化无人机位置
        self.uav_positions = np.zeros((self.num_uavs, 3))
        for i in range(self.num_uavs):
            self.uav_positions[i, 0] = self.rng.uniform(0, self.map_size)  # x坐标
            self.uav_positions[i, 1] = self.rng.uniform(0, self.map_size)  # y坐标
            self.uav_positions[i, 2] = self.flight_height  # z坐标(高度)
        
        # 初始化无人机速度
        self.uav_velocities = np.zeros((self.num_uavs, 3))
        
        # 随机初始化用户位置
        self.user_positions = np.zeros((self.num_users, 2))
        for i in range(self.num_users):
            self.user_positions[i, 0] = self.rng.uniform(0, self.map_size)  # x坐标
            self.user_positions[i, 1] = self.rng.uniform(0, self.map_size)  # y坐标
        
        # 初始化用户关联（默认为-1，表示未关联）
        self.user_association = np.full(self.num_users, -1)
        
        return self._get_state()
    
    def step(self, actions: np.ndarray):
        """
        执行环境步进
        
        Args:
            actions: 无人机动作，形状为[num_uavs, 3]，表示每个无人机的速度向量
            
        Returns:
            state: 环境状态
            reward: 奖励值
            done: 是否结束
            info: 额外信息
        """
        # 更新无人机位置
        for i in range(self.num_uavs):
            # 限制无人机速度
            speed = np.linalg.norm(actions[i])
            if speed > self.uav_max_speed:
                actions[i] = actions[i] * self.uav_max_speed / speed
            
            # 保存速度向量用于能耗计算
            if not hasattr(self, 'uav_velocities'):
                self.uav_velocities = np.zeros_like(actions)
            self.uav_velocities[i] = actions[i]
            
            # 更新位置
            self.uav_positions[i, :2] += actions[i, :2]
            
            # 确保无人机在地图范围内
            self.uav_positions[i, 0] = np.clip(self.uav_positions[i, 0], 0, self.map_size)
            self.uav_positions[i, 1] = np.clip(self.uav_positions[i, 1], 0, self.map_size)
        
        # 更新用户位置（随机移动）
        for i in range(self.num_users):
            # 随机方向
            angle = self.rng.uniform(0, 2 * np.pi)
            # 随机速度（不超过最大速度）
            speed = self.rng.uniform(0, self.user_max_speed)
            # 更新位置
            self.user_positions[i, 0] += speed * np.cos(angle)
            self.user_positions[i, 1] += speed * np.sin(angle)
            
            # 确保用户在地图范围内
            self.user_positions[i, 0] = np.clip(self.user_positions[i, 0], 0, self.map_size)
            self.user_positions[i, 1] = np.clip(self.user_positions[i, 1], 0, self.map_size)
        
        # 计算奖励
        reward = self._calculate_reward()
        
        # 获取当前状态
        state = self._get_state()
        
        # 额外信息
        info = {
            'throughput': self.calculate_total_throughput(),
            'energy_consumption': self.calculate_energy_consumption(),
            'energy_efficiency': self.calculate_energy_efficiency(),
            'collision': self.check_collision()
        }
        
        return state, reward, False, info
    
    def _get_state(self):
        """获取环境状态"""
        return {
            'uav_positions': self.uav_positions.copy(),
            'user_positions': self.user_positions.copy(),
            'user_association': self.user_association.copy()
        }
    
    def _calculate_reward(self):
        """计算奖励值"""
        # 计算总吞吐量
        throughput = self.calculate_total_throughput()
        
        # 计算能耗
        energy = self.calculate_energy_consumption()
        
        # 计算碰撞惩罚
        collision_penalty = 0
        if self.check_collision():
            collision_penalty = -100  # 碰撞惩罚
        
        # 奖励 = 吞吐量 - 能耗权重 * 能耗 - 碰撞惩罚
        energy_weight = 0.01  # 能耗权重
        reward = throughput - energy_weight * energy - collision_penalty
        
        return reward
    
    def calculate_distance(self, uav_idx: int, user_idx: int) -> float:
        """计算无人机与用户之间的欧氏距离"""
        uav_pos = self.uav_positions[uav_idx]
        user_pos = np.append(self.user_positions[user_idx], 0)  # 用户在地面，z=0
        return np.linalg.norm(uav_pos - user_pos)
    
    def calculate_channel_gain(self, uav_idx: int, user_idx: int) -> float:
        """
        计算信道增益
        基于式4-6，考虑信道功率增益和噪声功率
        """
        distance = self.calculate_distance(uav_idx, user_idx)
        # 计算路径损耗
        path_loss = 20 * np.log10(distance) + 20 * np.log10(4 * np.pi / 0.125)
        
        # 计算LOS概率
        theta = np.arctan(self.flight_height / np.linalg.norm(
            self.uav_positions[uav_idx, :2] - self.user_positions[user_idx]
        ))
        p_los = 1 / (1 + self.los_param_c * np.exp(-self.los_param_d * (theta - self.los_param_c)))
        
        # 计算信道增益
        channel_gain = p_los * self.channel_power_gain / (10 ** (path_loss / 10))
        return channel_gain
    
    def calculate_sinr(self, uav_idx: int, user_idx: int) -> float:
        """计算信噪比"""
        # 目标信号功率
        signal_power = self.calculate_channel_gain(uav_idx, user_idx)
        
        # 干扰功率（来自其他无人机）
        interference = 0
        for i in range(self.num_uavs):
            if i != uav_idx:
                interference += self.calculate_channel_gain(i, user_idx)
        
        # 计算SINR
        sinr = signal_power / (interference + self.noise_power)
        return sinr
    
    def calculate_throughput(self, uav_idx: int, user_idx: int) -> float:
        """
        计算单个用户的吞吐量
        基于式4-6，使用Shannon公式
        """
        bandwidth = 20e6  # 带宽20MHz
        sinr = self.calculate_sinr(uav_idx, user_idx)
        throughput = bandwidth * np.log2(1 + sinr)
        return throughput
    
    def calculate_total_throughput(self) -> float:
        """计算系统总吞吐量"""
        total_throughput = 0
        for user_idx in range(self.num_users):
            uav_idx = self.user_association[user_idx]
            if uav_idx >= 0:  # 如果用户已关联无人机
                total_throughput += self.calculate_throughput(uav_idx, user_idx)
        return total_throughput
    
    def calculate_energy_consumption(self) -> float:
        """
        计算能耗
        基于式4-9，使用表4-1中的参数
        """
        total_energy = 0
        for i in range(self.num_uavs):
            # 获取无人机速度
            velocity = np.linalg.norm(self.uav_velocities[i]) if hasattr(self, 'uav_velocities') else 0
            
            # 计算功率 (基于表4-1参数)
            # 悬停功率 = 剖面功率 + 诱导功率
            hovering_power = self.hovering_profile_power + self.hovering_induced_power
            
            # 飞行功率 = 悬停功率 * (1 + 3*v²/U_tip²)
            # 这是一个简化的能耗模型，基于论文中的公式
            flight_power = hovering_power * (1 + 3 * (velocity**2) / (self.blade_tip_speed**2))
            
            total_energy += flight_power
        
        return total_energy
    
    def calculate_energy_efficiency(self) -> float:
        """计算能效（吞吐量/能耗）"""
        throughput = self.calculate_total_throughput()
        energy = self.calculate_energy_consumption()
        if energy == 0:
            return 0
        return throughput / energy
    
    def check_collision(self) -> bool:
        """检测无人机之间是否有碰撞"""
        for i in range(self.num_uavs):
            for j in range(i+1, self.num_uavs):
                distance = np.linalg.norm(self.uav_positions[i] - self.uav_positions[j])
                if distance < self.collision_threshold:
                    return True
        return False
    
    def update_user_association(self, association: np.ndarray):
        """更新用户关联"""
        self.user_association = association.copy()
    
    def visualize(self, save_path: str = None):
        """可视化当前环境状态"""
        plt.figure(figsize=(10, 10))
        
        # 绘制地图边界
        plt.plot([0, 0, self.map_size, self.map_size, 0], 
                [0, self.map_size, self.map_size, 0, 0], 'k-')
        
        # 绘制无人机位置
        uav_x = self.uav_positions[:, 0]
        uav_y = self.uav_positions[:, 1]
        plt.scatter(uav_x, uav_y, c='red', marker='^', s=100, label='UAVs')
        
        # 绘制用户位置
        user_x = self.user_positions[:, 0]
        user_y = self.user_positions[:, 1]
        plt.scatter(user_x, user_y, c='blue', marker='o', s=50, label='Users')
        
        # 绘制关联关系
        for user_idx in range(self.num_users):
            uav_idx = self.user_association[user_idx]
            if uav_idx >= 0:  # 如果用户已关联无人机
                plt.plot([self.user_positions[user_idx, 0], self.uav_positions[uav_idx, 0]],
                        [self.user_positions[user_idx, 1], self.uav_positions[uav_idx, 1]],
                        'g--', alpha=0.3)
        
        plt.title('Emergency Communication System')
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path)
        plt.close() 