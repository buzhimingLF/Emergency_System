import numpy as np
import matplotlib.pyplot as plt
import os
import time
from tqdm import tqdm
from env import EmergencyEnv
from algorithms import MAPPOGreedyAgent, MAPPOBRAgent, MAPPOCoalitionAgent


# 保证实验可重复性 便于调试和对比不同算法性能 避免因随机性导致结果波动影响判断
def run_simulation(num_uavs: int, num_users: int, num_episodes: int = 1000, seed: int = 42):
    """
    运行仿真
    Args:
        num_uavs: 无人机数量
        num_users: 用户数量
        num_episodes: 仿真回合数
        seed: 随机种子(可以随机,但只在多次运行取平均值（消去随机性干扰）;或进行鲁棒性测试时)
    Returns:
        results: 仿真结果
    """
    # 创建环境
    env = EmergencyEnv(num_uavs=num_uavs, num_users=num_users, seed=seed)

    # 创建三种智能体算法
    agents = [
        MAPPOGreedyAgent(env),
        MAPPOBRAgent(env),
        MAPPOCoalitionAgent(env)
    ]

    # 结果记录
    results = {agent.name: {
        'throughput': [],
        'energy_consumption': [],
        'energy_efficiency': []
    } for agent in agents}

    # 运行仿真
    for agent in agents:
        print(f"运行算法: {agent.name}")
        # 重置环境
        state = env.reset()
        # 运行多个回合 tqdm显示进度条
        for episode in tqdm(range(num_episodes)):
            # 更新用户关联 决定哪些用户连哪架无人机
            association = agent.update_user_association(state)  # 每个算法里都有此函数
            env.update_user_association(association)
            # 选择动作 决定下一步怎么做
            actions = agent.select_action(state)
            # 执行环境步进 新的状态 奖励 状态是否结束 状态信息
            next_state, reward, done, info = env.step(actions)
            # 训练代理 学习这一轮做得好不好，下次改进
            agent.train(next_state, reward, done)
            # 记录结果
            results[agent.name]['throughput'].append(info['throughput'])
            results[agent.name]['energy_consumption'].append(info['energy_consumption'])
            results[agent.name]['energy_efficiency'].append(info['energy_efficiency'])
            # 更新状态
            state = next_state
            # 每100回合可视化一次
            if episode % 100 == 0 and episode > 0:
                os.makedirs('results', exist_ok=True)
                env.visualize(f'results/{agent.name}_episode_{episode}.png')
            # 设置回合结束标志（最后一回合）
            if episode == num_episodes - 1:
                done = True
                agent.train(next_state, reward, done)
    # 在这1000轮中各项指标的平均结果
    for agent_name in results:
        for metric in results[agent_name]:
            results[agent_name][metric] = np.mean(results[agent_name][metric])
    return results


def plot_results(all_results):
    """
    绘制结果图表
    Args:
        all_results: 不同无人机数量的仿真结果
    """
    # 创建结果目录
    os.makedirs('results', exist_ok=True)

    # 提取无人机数量和算法名称
    uav_nums = sorted(list(all_results.keys()))
    agent_names = list(all_results[uav_nums[0]].keys())

    # 准备数据
    metrics = ['throughput', 'energy_consumption', 'energy_efficiency']
    metric_titles = ['系统吞吐量 (bps)', '能耗 (W)', '能效 (bps/W)']
    metric_filenames = ['throughput', 'energy_consumption', 'energy_efficiency']

    plt.rcParams['font.sans-serif'] = ['SimHei']  # 正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号
    ''' all_results = {
         2: {
             'MAPPOGreedyAgent': {'throughput': 100, 'energy_consumption': 20, ...},
             ...
         },
         3: {
             'MAPPOGreedyAgent': {'throughput': 110, 'energy_consumption': 22, ...},
         }
     } '''
    for metric_idx, metric in enumerate(metrics):
        plt.figure(figsize=(10, 6))  # 创建一个新图表，设定大小
        for agent_name in agent_names:
            # 通过列表推导式生成一个列表，表示当前算法在不同无人机数量下的指标值
            values = [all_results[uav_num][agent_name][metric] for uav_num in uav_nums]
            plt.plot(uav_nums, values, marker='o', label=agent_name)  # 绘制折线图

        plt.title(f'{metric_titles[metric_idx]}与无人机数量的关系')
        plt.xlabel('无人机数量')
        plt.ylabel(metric_titles[metric_idx])
        plt.grid(True)  # 显示网格线
        plt.legend()  # 显示图例（算法名称）

        # 保存图表
        plt.savefig(f'results/{metric_filenames[metric_idx]}.png')
        plt.close()


def main():
    """主函数"""
    # 固定随机种子为42 保证实验可重复性 影响所有使用 numpy.random.* 函数生成的随机数
    np.random.seed(42)

    # 用户数量
    num_users = 20

    # 不同无人机数量
    uav_nums = [2, 3, 5, 6]

    # 运行仿真
    all_results = {}
    for num_uavs in uav_nums:
        print(f"\n运行无人机数量: {num_uavs}")
        results = run_simulation(num_uavs=num_uavs, num_users=num_users)
        all_results[num_uavs] = results

    # 绘制结果
    plot_results(all_results)

    # 打印最终结果
    print("\n最终结果:")
    for num_uavs in uav_nums:
        print(f"\n无人机数量: {num_uavs}")
        # 当前无人机数量下三种智能体算法的结果
        for agent_name in all_results[num_uavs]:
            print(f"  {agent_name}:")
            # 遍历当前算法下的各项性能指标（吞吐量、能耗、能效）
            for metric in all_results[num_uavs][agent_name]:
                print(f"    {metric}: {all_results[num_uavs][agent_name][metric]:.2f}")


if __name__ == "__main__":
    main()
