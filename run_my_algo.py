#!/usr/bin/env python
"""
多智能体强化学习主程序（修复终止条件最终版）
- 终止条件：红方或蓝方全部被击毁才终止
- 增强智能体击毁状态判断
- 零外部依赖，支持暂停/继续功能
"""
import os
import time
import threading
import numpy as np
from b_ace_py.utils import load_b_ace_config
from b_ace_py.B_ACE_GodotPettingZooWrapper import B_ACE_GodotPettingZooWrapper
from my_algo.policy import MyPolicy  # 你的算法

# 全局控制标志
paused = False
running = True


def is_agent_destroyed(agent_obs):
    """增强智能体击毁判断（修复核心）"""
    """判断智能体是否被击毁，支持多种判断依据"""
    # 情况1：观测中包含明确的状态标志
    if 'status' in agent_obs:
        return agent_obs['status'] == 'destroyed' or agent_obs['status'] == 'killed'

    # 情况2：观测中包含生命值
    if 'health' in agent_obs:
        return agent_obs['health'] <= 0

    # 情况3：关键位置信息缺失（被击毁后可能从观测中移除）
    if 'position' not in agent_obs:
        return True

    # 情况4：速度为0且高度为0（坠毁状态）
    if 'velocity' in agent_obs and 'position' in agent_obs:
        velocity = np.linalg.norm(agent_obs['velocity'])
        altitude = agent_obs['position'].get('z', 0) if isinstance(agent_obs['position'], dict) else \
        agent_obs['position'][-1]
        if velocity < 1e-3 and altitude < 1e-3:
            return True

    # 默认认为存活
    return False


def check_victory_condition(obs_dict):
    """
    严格判断胜利条件：红方或蓝方全部被击毁
    返回: 'blue' (蓝方胜利), 'red' (红方胜利), None (未分胜负)
    """
    # 1. 识别红蓝双方智能体（基于ID前缀）
    blue_agents = [agent_id for agent_id in obs_dict.keys() if agent_id.startswith('blue_')]
    red_agents = [agent_id for agent_id in obs_dict.keys() if agent_id.startswith('red_')]

    if not blue_agents or not red_agents:
        # 无法识别阵营，使用旧判断方式
        return None

    # 2. 统计存活智能体
    blue_alive = 0
    for agent_id in blue_agents:
        # 获取智能体观测数据
        agent_obs = obs_dict[agent_id].get('obs', {})
        if not is_agent_destroyed(agent_obs):
            blue_alive += 1

    red_alive = 0
    for agent_id in red_agents:
        agent_obs = obs_dict[agent_id].get('obs', {})
        if not is_agent_destroyed(agent_obs):
            red_alive += 1

    # 3. 判断是否一方全部被击毁
    if blue_alive == 0:
        return 'red'  # 红方胜利（蓝方全部被击毁）
    elif red_alive == 0:
        return 'blue'  # 蓝方胜利（红方全部被击毁）

    return None  # 未分胜负


def calculate_victory_reward(obs_dict, rew_dict, victory):
    """根据胜利结果添加奖励"""
    if victory == 'blue':
        # 蓝方胜利，给所有蓝方智能体添加胜利奖励
        for agent_id in rew_dict:
            if agent_id.startswith('blue_'):
                rew_dict[agent_id] += 500  # 大幅增加胜利奖励
    elif victory == 'red':
        # 红方胜利，给所有红方智能体添加胜利奖励
        for agent_id in rew_dict:
            if agent_id.startswith('red_'):
                rew_dict[agent_id] += 500

    return rew_dict


def is_terminated(ter, tru):
    """兼容布尔值和字典类型的终止条件检查"""
    if isinstance(ter, dict) and isinstance(tru, dict):
        return all(ter.values()) or all(tru.values())
    elif isinstance(ter, bool) and isinstance(tru, bool):
        return ter or tru
    else:
        ter_bool = all(ter.values()) if isinstance(ter, dict) else ter
        tru_bool = all(tru.values()) if isinstance(tru, dict) else tru
        return ter_bool or tru_bool


def main():
    global running, paused

    # 定义输入监听函数
    def input_thread():
        """输入监听线程，用于控制暂停/继续"""
        global paused, running
        while running:
            try:
                # Windows系统非阻塞输入
                import msvcrt
                if msvcrt.kbhit():
                    key = msvcrt.getch()
                    if key == b' ':  # 空格键暂停/继续
                        paused = not paused
                        print("\n=== 仿真" + ("暂停" if paused else "继续") + " ===")
                    elif key == b'\x1b':  # ESC键退出
                        running = False
                        print("\n=== 用户请求停止仿真 ===")
                time.sleep(0.1)
            except ImportError:
                # 非Windows系统回退到标准输入
                print("\n控制选项: [p]暂停/继续 [q]退出")
                user_input = input("请输入命令: ").strip().lower()
                if user_input == ' ' or user_input == 'p':
                    paused = not paused
                    print("=== 仿真" + ("暂停" if paused else "继续") + " ===")
                elif user_input == 'q' or user_input == 'quit':
                    running = False
                    print("=== 用户请求停止仿真 ===")

    # 启动输入监听线程
    input_thread = threading.Thread(target=input_thread, daemon=True)
    input_thread.start()

    try:
        # 加载配置
        base_cfg = load_b_ace_config('b_ace_py/Default_B_ACE_config.json')

        # 配置环境路径
        if os.name == 'nt':
            env_filename = 'B_ACE_v0.1.exe'
            possible_paths = [
                os.path.abspath(f'./bin/{env_filename}'),
                os.path.abspath(f'../bin/{env_filename}'),
                os.path.abspath(f'{env_filename}')
            ]

            env_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    env_path = path
                    break

            if env_path is None:
                error_msg = f"找不到环境文件 {env_filename}，已尝试路径：\n"
                error_msg += "\n".join(possible_paths)
                raise FileNotFoundError(error_msg)

        else:
            env_filename = 'B_ACE_v0.1.x86_64' if os.name == 'posix' else 'B_ACE_v0.1.app'
            env_path = os.path.abspath(f'./bin/{env_filename}')
            if not os.path.exists(env_path):
                raise FileNotFoundError(f"环境文件不存在: {env_path}")

        base_cfg['EnvConfig']['env_path'] = env_path
        print(f"成功找到环境文件: {env_path}")

        # 配置参数
        base_cfg['EnvConfig']['renderize'] = True
        base_cfg['EnvConfig']['max_cycles'] = 20000  # 大幅增加最大循环步数，确保战斗充分进行
        base_cfg['AgentsConfig']['blue_agents']['num_agents'] = 2
        base_cfg['AgentsConfig']['red_agents']['num_agents'] = 2

        # 创建环境实例
        print("正在启动环境...")
        env = B_ACE_GodotPettingZooWrapper(**base_cfg)
        print("环境启动成功")

        # 初始化策略
        obs_dict, _ = env.reset()
        policies = {
            agent_id: MyPolicy(
                obs_size=len(obs_dict[agent_id]['obs']),
                act_size=4
            ) for agent_id in obs_dict.keys()
        }
        print(f"已初始化 {len(policies)} 个智能体策略")

        # 仿真控制参数
        n_steps = 0
        max_steps = 20000  # 增加最大步数
        obs_dict, _ = env.reset()
        print("\n=== 仿真开始 ===")
        print("控制说明 (Windows):")
        print("  空格键: 暂停/继续仿真")
        print("  ESC键: 强制停止仿真")
        print("终止条件: 红方或蓝方全部被击毁")
        print("  仿真结束后窗口不会自动关闭\n")

        # 主仿真循环
        while running and n_steps < max_steps:
            # 暂停逻辑
            while paused:
                time.sleep(0.1)
                if not running:
                    break

            if not running:
                break

            # 生成动作
            act_dict = {
                agent_id: policies[agent_id].act(obs_dict[agent_id]['obs'])
                for agent_id in obs_dict.keys()
            }

            # 执行一步
            obs_dict, rew_dict, ter, tru, info = env.step(act_dict)

            # 检查胜利条件（严格判断一方全部被击毁）
            victory = check_victory_condition(obs_dict)
            if victory:
                # 添加胜利奖励
                rew_dict = calculate_victory_reward(obs_dict, rew_dict, victory)
                # 打印胜利信息
                print(f"\n战斗结束，{victory}方胜利！")
                print(f"总步数: {n_steps}, 最终奖励: {sum(rew_dict.values()):.2f}")
                break

            # 仅在未分胜负时检查其他终止条件
            if is_terminated(ter, tru):
                print(f"\n环境触发终止条件，但未分胜负！")
                print(f"终止标志: ter={ter}, 截断标志: tru={tru}")
                print("继续仿真直到一方全部被击毁...")
                # 不终止，继续仿真

            # 打印进度
            n_steps += 1
            if n_steps % 50 == 0:
                total_reward = sum(rew_dict.values()) if isinstance(rew_dict, dict) else rew_dict
                # 打印存活状态
                blue_alive = sum(1 for agent_id in obs_dict if
                                 agent_id.startswith('blue_') and not is_agent_destroyed(obs_dict[agent_id]['obs']))
                red_alive = sum(1 for agent_id in obs_dict if
                                agent_id.startswith('red_') and not is_agent_destroyed(obs_dict[agent_id]['obs']))
                print(f'step={n_steps:4d}  total_reward={total_reward:7.2f}  蓝方存活:{blue_alive}  红方存活:{red_alive}')

        # 仿真结束处理
        print(f"\n=== 仿真结束 ===")
        print(f"总仿真步数: {n_steps}")
        # 显示最终存活状态
        blue_alive = sum(1 for agent_id in obs_dict if
                         agent_id.startswith('blue_') and not is_agent_destroyed(obs_dict[agent_id]['obs']))
        red_alive = sum(1 for agent_id in obs_dict if
                        agent_id.startswith('red_') and not is_agent_destroyed(obs_dict[agent_id]['obs']))
        print(f"最终状态: 蓝方存活:{blue_alive}  红方存活:{red_alive}")
        print("注意: Godot窗口不会自动关闭")
        print("按Enter键退出程序...")

        # 等待用户确认
        input()

    except Exception as e:
        print(f"\n发生错误: {str(e)}")
        print("错误发生，窗口不会自动关闭")
        input("按Enter键退出...")
    finally:
        running = False
        input_thread.join(timeout=1.0)


if __name__ == '__main__':
    main()