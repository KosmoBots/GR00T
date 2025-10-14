#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G1 + 因时灵巧手推理执行器
实时获取G1状态并调用模型服务获取动作的推理执行类
使用image_server的image_client获取图片
支持键盘监控：q退出，r进入推理
"""

import re
import time
import threading
import numpy as np
import json_numpy
from multiprocessing import shared_memory
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
import sys
import os
import requests
import cv2
import termios

from pyarrow import Array

from image_server.image_client import ImageClient
from robot_control.g1_controller import G1Controller
from robot_control.inspire_controller import InspireController
from model_client import ModelClient, ModelClientConfig
import pyarrow.parquet as pq

@dataclass
class InferenceConfig:
    """推理执行器配置"""

    # 模型服务配置
    model_host: str = "192.168.3.157"
    model_port: int = 6666
    api_token: Optional[str] = None
    use_http: bool = False
    timeout: float = 5.0

    # 图像服务配置
    image_server_host: str = "192.168.123.164"
    image_server_port: int = 5555
    image_width: int = 640
    image_height: int = 480
    use_shared_memory: bool = True  # 是否使用共享内存
    tv_img_shm_name: str = "tv_image_shm"  # 头部摄像头共享内存名称

    # 控制配置
    control_freq: float = 30.0  # 控制频率 (Hz)
    action_horizon: int = 16   # 动作序列长度

    # 任务描述
    task_description: str = "Place the red square into the white box."

    # 测试配置
    test_data_path: str = "/home/lab/wy/Isaac-GR00T/my_data/unitree_g1.PickNPlace_merged/data/chunk-000/episode_000000.parquet"
    test_action_delay: float = 1.0/control_freq # 测试时动作执行间隔
    test_mode: bool = False  # 是否为测试模式


class G1InferenceExecutor:
    """G1 + 因时灵巧手推理执行器"""
    
    def __init__(self, config: InferenceConfig):
        """
        初始化推理执行器

        Args:
            config: 推理执行器配置
        """
        self.config = config
        self.dt = 1.0 / config.control_freq
        # 默认不执行
        self.is_executing = True

        # 控制状态
        self.is_running = False
        self.control_thread = None
        self.control_lock = threading.Lock()

        # 键盘监控状态
        self.keyboard_monitoring = False
        self.keyboard_thread = None
        self.should_exit = False
        self.should_start_inference = False

        # 初始化模型客户端
        print("初始化模型客户端...")
        model_client_config = ModelClientConfig(
            host=config.model_host,
            port=config.model_port,
            api_token=config.api_token,
            use_http=config.use_http,
            timeout=config.timeout
        )
        self.model_client = ModelClient(model_client_config)
        # 初始化机器人控制器
        print("初始化G1机器人控制器...")
        self.g1_controller = G1Controller(control_freq=250.0)
        self.inspire_controller = InspireController(hand_freq=100.0)
        if config.test_mode:
            print("测试模式：跳过图像和机器人初始化")
            # 测试模式下的初始化
            self.image_client = None
            self.tv_img_shm = None
            self.tv_img_array = None
            self.latest_image = None
            self.image_lock = None
        else:
            # 正常模式下的完整初始化
            # 初始化共享内存
            self._init_shared_memory()

            # 初始化图像客户端
            self._init_image_client()

            # 图像缓存
            self.latest_image = None
            self.image_lock = threading.Lock()

        print("G1推理执行器初始化完成!")

    def _init_shared_memory(self):
        """初始化共享内存"""
        print("初始化共享内存...")
        tv_img_shape = (self.config.image_height, self.config.image_width, 3)

        try:
            # 头部摄像头共享内存
            self.tv_img_shm = shared_memory.SharedMemory(
                create=True,
                size=int(np.prod(tv_img_shape) * np.uint8().itemsize),
                name=self.config.tv_img_shm_name
            )
            self.tv_img_array = np.ndarray(tv_img_shape, dtype=np.uint8, buffer=self.tv_img_shm.buf)
            print(f"创建共享内存成功: {self.config.tv_img_shm_name}, 大小: {tv_img_shape}")
        except Exception as e:
            print(f"创建共享内存失败: {e}")
            self.tv_img_shm = None
            self.tv_img_array = None

    def _init_image_client(self):
        """初始化图像客户端"""
        print("初始化图像客户端...")
        
        # 创建图像客户端
        tv_img_shm_name = self.config.tv_img_shm_name if self.config.use_shared_memory else None
        self.image_client = ImageClient(
            tv_img_shape=(self.config.image_height, self.config.image_width, 3),
            tv_img_shm_name=tv_img_shm_name,
            image_show=False,
            server_address=self.config.image_server_host,
            port=self.config.image_server_port,
            Unit_Test=False
        )
        
        # 启动图像接收线程
        self.image_thread = threading.Thread(target=self.image_client.receive_process)
        self.image_thread.daemon = True
        self.image_thread.start()
        
        # 等待图像客户端启动（给一些时间让连接建立）
        time.sleep(1.0)
        print("图像客户端初始化完成")


    def _get_camera_image(self) -> np.ndarray:
        """获取相机图像"""
        if self.config.test_mode:
            # 测试模式下返回随机图像
            return np.random.randint(0, 256, (self.config.image_height, self.config.image_width, 3), dtype=np.uint8)

        if self.config.use_shared_memory and self.tv_img_array is not None:
            # 从共享内存读取图像
            return self.tv_img_array.copy()
        else:
            # 从缓存读取图像（传统方式）
            if self.latest_image is None:
                # 如果没有图像，返回随机图像作为占位符
                return np.random.randint(0, 256, (self.config.image_height, self.config.image_width, 3), dtype=np.uint8)
            return self.latest_image.copy()

    def _update_image_cache(self, image: np.ndarray):
        """更新图像缓存"""
        self.latest_image = image.copy()

    def _get_robot_state(self) -> Dict[str, np.ndarray]:
        """获取机器人状态"""
        if self.config.test_mode:
            # 测试模式下返回模拟的机器人状态
            state = {
                "state.left_arm": np.random.rand(1, 7),  # 左臂7个关节
                "state.right_arm": np.random.rand(1, 7), # 右臂7个关节
                "state.left_hand": np.random.rand(1, 6), # 左手6个关节
                "state.right_hand": np.random.rand(1, 6), # 右手6个关节
            }
            return state

        # 获取关节位置
        arm_positions = self.g1_controller.get_current_dual_arm_q()
        left_hand_pos, right_hand_pos = self.inspire_controller.get_current_dual_hand_q()

        # 构建状态字典
        state = {
            "state.left_arm": arm_positions[:7].reshape(1, -1),
            "state.right_arm": arm_positions[7:].reshape(1, -1),
            "state.left_hand": left_hand_pos.reshape(1, -1),
            "state.right_hand": right_hand_pos.reshape(1, -1),
            "state.left_leg": np.zeros((1, 6)),
            "state.right_leg": np.zeros((1, 6)),
            "state.waist": np.zeros((1, 3)),
        }
        return state

    def _get_observation(self) -> Dict[str, Any]:
        """获取完整观察"""
        # 获取图像
        image = self._get_camera_image()
        # cv2.imshow('Image Client Stream (Right Half)', image)
        # 获取机器人状态
        robot_state = self._get_robot_state()
        # 构建观察字典
        observation = {
            "video.ego_view": image.reshape(1, *image.shape),  # (1, H, W, 3)
            **robot_state,
            "annotation.human.action.task_description": [self.config.task_description]
        }
        # print("observation：", observation)
        return observation

    def _get_action_from_model(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """从模型获取动作"""
        # 启用numpy数组的JSON序列化支持
        json_numpy.patch()

        response = requests.post(
            "http://192.168.3.32:6666/act",
            # "http://159.223.171.199:44989/act",   # Bore tunnel
            json={"observation": obs},
        )
        # print("response：", response.json())
        return response.json()


    def _execute_action(self, action: Dict[str, np.ndarray]):
        """执行动作"""
        if not action and self.is_executing:
            print("警告: 收到空动作，跳过执行")
            return
        
        try:
            # 提取动作数据
            left_arm_action = action.get("action.left_arm", np.zeros((self.config.action_horizon, 7)))
            right_arm_action = action.get("action.right_arm", np.zeros((self.config.action_horizon, 7)))
            left_hand_action = action.get("action.left_hand", np.zeros((self.config.action_horizon, 6)))
            right_hand_action = action.get("action.right_hand", np.zeros((self.config.action_horizon, 6)))
            print("right_arm_action:",right_arm_action)
            # 执行动作序列
            for i in range(len(right_arm_action)):
                # 设置目标位置
                self.g1_controller.set_arm_targets(
                    left_arm_action[i],
                    right_arm_action[i]
                )
                self.inspire_controller.set_hand_targets(
                    left_hand_action[i],
                    right_hand_action[i]
                )
                
                # 等待一个控制周期
                time.sleep(self.dt)
        except Exception as e:
            print(f"执行动作时发生错误: {e}")

    def _control_loop(self):
        """控制循环"""
        print("开始控制循环...")
        
        while self.is_running:
            try:
                start_time = time.time()
                self.action_execute_end = False
                # 获取观察
                observation = self._get_observation()
                
                # 从模型获取动作
                action = self._get_action_from_model(observation)
                # print("action：", action)
                # 执行动作
                self._execute_action(action)
                # 控制频率
                elapsed = time.time() - start_time
                sleep_time = max(0, self.dt - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                    
            except Exception as e:
                print(f"控制循环中发生错误: {e}")
                time.sleep(0.1)  # 错误时短暂等待

    def start(self):
        """开始推理执行"""
        if self.is_running:
            print("推理执行器已在运行")
            return
        
        print("启动G1推理执行器...")
        self.is_running = True
        
        # 启动控制线程
        self.control_thread = threading.Thread(target=self._control_loop)
        self.control_thread.daemon = True
        self.control_thread.start()
        
        print("G1推理执行器已启动")

    def stop(self):
        """停止推理执行"""
        if not self.is_running:
            print("推理执行器未在运行")
            return
        
        print("停止G1推理执行器...")
        self.is_running = False
        
        # 等待控制线程结束
        if self.control_thread and self.control_thread.is_alive():
            self.control_thread.join(timeout=2.0)
        
        # 机器人回到初始位置
        print("机器人回到初始位置...")
        self.g1_controller.ctrl_dual_arm_go_home()
        self.inspire_controller.ctrl_dual_hand_go_home()
        print("G1推理执行器已停止")

    def run_single_step(self) -> Dict[str, Any]:
        """执行单步推理"""
        print("执行单步推理...")
        
        # 获取观察
        observation = self._get_observation()
        
        # 从模型获取动作
        actions = self._get_action_from_model(observation)

        # 执行动作序列（循环执行每个时间步）
        self._execute_action(actions)

        return {
            "observation": observation,
            "actions": actions,
            "timestamp": time.time()
        }

    def get_robot_status(self) -> Dict[str, Any]:
        """获取机器人状态"""
        # 获取G1状态
        g1_state = self.g1_controller.get_robot_state()

        # 获取手部状态
        hand_state = self.inspire_controller.get_hand_state()

        # 合并状态
        return {
            **g1_state,
            **hand_state
        }

    def set_task_description(self, task_description: str):
        """设置任务描述"""
        self.config.task_description = task_description
        print(f"任务描述已更新: {task_description}")

    def run_test(self):
        """运行动作执行测试"""
        print("开始运行G1动作执行测试...")
        print(f"测试数据路径: {self.config.test_data_path}")
        # 检查测试数据文件是否存在
        if not os.path.exists(self.config.test_data_path):
            print(f"错误: 测试数据文件不存在: {self.config.test_data_path}")
            return

        try:
            # 加载数据集
            print("加载测试数据集...")
            print("使用PyArrow直接读取parquet文件...")

            table = pq.read_table(self.config.test_data_path)
            df = table.to_pandas()
            print(f"数据加载完成，总步数: {len(df)}")
            dataset_length = len(df)

            print(f"开始执行全部 {dataset_length} 步的测试...")
            action_list = []
            state_list = []
            # 直接循环执行所有步骤
            for step_idx in range(dataset_length):
                # 获取数据集中的数据 (pandas DataFrame格式)
                row = df.iloc[step_idx]
                # 提取观察数据
                observation = {}
                if "observation.state" in row:
                    state_data = row["observation.state"]
                    if isinstance(state_data, np.ndarray) and len(state_data) >= 44:
                        observation["state.left_arm"] = state_data[:7].flatten()      # 左臂关节角度 (0-7)
                        observation["state.left_hand"] = state_data[7:13].flatten()  # 左手状态 (7-13)
                        observation["state.right_arm"] = state_data[22:29].flatten() # 右臂关节角度 (22-29)
                        observation["state.right_hand"] = state_data[29:35].flatten() if len(state_data) >= 35 else np.zeros((1, 6))  # 右手状态 (29-35)
                    state_list.append(observation)
                # 提取动作数据
                action_data = row["action"]
                # 解析动作数据 - 假设格式为连续的关节角度序列
                # 重新组织为模型期望的格式
                actions = {}
                if isinstance(action_data, np.ndarray) and len(action_data) >= 44:
                    actions["action.left_arm"]  = action_data[:7].flatten()      # 左臂关节角度动作 (0-7)
                    actions["action.left_hand"] = action_data[7:13].flatten()   # 左手状态动作 (7-13)
                    actions["action.right_arm"] = action_data[22:29].flatten()  # 右臂关节角度动作 (22-29)
                    actions["action.right_hand"] = action_data[29:35].flatten() if len(action_data) >= 35 else np.zeros(6)  # 右手状态动作 (29-35)
                    # print(f"动作: {actions}")
                    action_list.append(actions)
            # 直接执行动作序列（跳过模型推理）
            start_time = time.time()
            print("state_list：", state_list)
            self._execute_action_test(action_list, state_list)
            execution_time = time.time() - start_time
            print(f"执行完成，耗时: {execution_time:.2f}秒")

        except Exception as e:
            print(f"测试过程中发生错误: {e}")
            import traceback
            traceback.print_exc()

    def _execute_action_test(self, action_list: list[Dict[str, np.ndarray]], state_list: list[Dict[str, np.ndarray]]):
        """测试用的动作执行（直接执行动作序列）"""
        if not action_list or len(action_list) == 0:
            print("警告: 收到空动作，跳过执行")
            return

        try:
            # 检查是否应该执行真实机器人动作
            should_execute_real = (
                                 hasattr(self, 'g1_controller') and
                                 hasattr(self, 'inspire_controller'))

            if should_execute_real:
                print(f"将执行 {len(action_list)} 个动作序列")

                # 首先设置初始状态（如果有状态数据）
                # if state_list and len(state_list) > 0:
                #     for i, state in enumerate(state_list):
                #         left_arm_state = state.get("state.left_arm", np.zeros(7))
                #         right_arm_state = state.get("state.right_arm", np.zeros(7))
                #         left_hand_state = state.get("state.left_hand", np.zeros(6))
                #         right_hand_state = state.get("state.right_hand", np.zeros(6))

                #         self.g1_controller.set_arm_targets(left_arm_state, right_arm_state)
                #         self.inspire_controller.set_hand_targets(left_hand_state, right_hand_state)
                #         print("right_arm_state：", right_arm_state)
                #         # print("left_arm_state：", left_arm_state)
                #         # print("left_hand_state：", left_hand_state)
                #         print("right_hand_state：", right_hand_state)
                #         time.sleep(self.config.test_action_delay)

                # # 执行动作序列
                for i, action in enumerate(action_list):
                    left_arm_action = action.get("action.left_arm", np.zeros(7))
                    right_arm_action = action.get("action.right_arm", np.zeros(7))
                    left_hand_action = action.get("action.left_hand", np.zeros(6))
                    right_hand_action = action.get("action.right_hand", np.zeros(6))

                    # 设置动作目标
                    self.g1_controller.set_arm_targets(left_arm_action, right_arm_action)
                    self.inspire_controller.set_hand_targets(left_hand_action, right_hand_action)
                    # print("left_arm_action：", left_arm_action)
                    print("right_arm_action：", right_arm_action)
                    # print("left_hand_action：", left_hand_action)
                    print("right_hand_action：", right_hand_action)
                    time.sleep(self.config.test_action_delay)

                print("动作序列执行完成")
            else:
                print(f"跳过真实机器人动作执行（测试模式: {self.config.test_mode}, 控制器状态: G1={hasattr(self, 'g1_controller')}, Inspire={hasattr(self, 'inspire_controller')}）")
                print(f"动作序列长度: {len(action_list)}")

        except Exception as e:
            print(f"执行动作时发生错误: {e}")
            raise
        

    def cleanup(self):
        """清理资源"""
        print("清理资源...")

        # 停止推理执行
        self.stop()
        # 只在非测试模式下清理硬件相关资源
        if not self.config.test_mode:
            # 停止图像客户端
            if hasattr(self, 'image_client') and self.image_client is not None:
                self.image_client.running = False

            # 清理共享内存
            if hasattr(self, 'tv_img_shm') and self.tv_img_shm is not None:
                try:
                    self.tv_img_shm.close()
                    self.tv_img_shm.unlink()
                    print("共享内存已清理")
                except Exception as e:
                    print(f"清理共享内存时出错: {e}")

        print("资源清理完成")

    def __enter__(self):
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.cleanup()


# 使用示例
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="G1推理执行器")
    parser.add_argument("--host", default="192.168.3.32", help="模型服务主机")
    parser.add_argument("--port", type=int, default=6666, help="模型服务端口")
    parser.add_argument("--image-host", default="192.168.123.164", help="图像服务主机")
    parser.add_argument("--image-port", type=int, default=5555, help="图像服务端口")
    parser.add_argument("--http", action="store_true", help="使用HTTP客户端")
    parser.add_argument("--task", default="Place the red square into the white box.", help="任务描述")
    parser.add_argument("--single", action="store_true",help="执行单步推理")
    parser.add_argument("--interactive", action="store_true", help="交互式模式")
    parser.add_argument("--test", action="store_true",default=False, help="运行测试模式，执行数据集中的全部轨迹")
    parser.add_argument("--test-data-path", default="/home/robot/unitree/Isaac-GR00T/demo_data/unitree_g1.PickNPlace_merged/data/chunk-000_new/episode_000088.parquet", help="测试数据文件路径")
    parser.add_argument("--test-action-delay", type=float, default=0.1, help="测试时动作执行间隔")
    
    args = parser.parse_args()
    
    # 创建配置
    config = InferenceConfig(
        model_host=args.host,
        model_port=args.port,
        image_server_host=args.image_host,
        image_server_port=args.image_port,
        use_http=args.http,
        task_description=args.task,
        test_data_path=args.test_data_path,
        test_action_delay=args.test_action_delay,
        test_mode=args.test
    )
    
    # 创建推理执行器
    with G1InferenceExecutor(config) as executor:
        user_input = input("Please enter the start signal (enter 'r' to start the subsequent program):\n")
        if user_input.lower() == 'r':
            executor.g1_controller.speed_gradual_max()
            try:
                if args.single:
                    # 单步推理
                    result = executor.run_single_step()
                    print("单步推理完成")
                    print(f"动作形状: {[(k, v.shape) for k, v in result['actions'].items()]}")
                    # print(f"动作: {result['action']}")
                elif args.test:
                    # 测试执行
                    executor.run_test()
                else:
                    # 连续推理
                    executor.start()
                    print("按 Ctrl+C 停止推理执行")

                    while True:
                        time.sleep(1.0)
                        
            except KeyboardInterrupt:
                print("\n用户中断，停止推理执行")
            except Exception as e:
                print(f"发生错误: {e}")
            finally:
                executor.stop()