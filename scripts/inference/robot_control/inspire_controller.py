#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
因时（Inspire）灵巧手控制类
包含6自由度因时手的状态实时异步获取及动作写入功能
"""

import numpy as np
import threading
import time
from enum import IntEnum
from typing import Optional, Tuple, Dict, Any

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

# 话题定义
kTopicInspireCommand = "rt/inspire/cmd"
kTopicInspireState = "rt/inspire/state"

# 机器人配置
Inspire_Num_Motors = 6

class MotorState:
    """电机状态类"""
    def __init__(self):
        self.q = None      # 关节角度
        self.dq = None     # 关节角速度

class InspireHandState:
    """因时手状态类"""
    def __init__(self):
        self.motor_state = [MotorState() for _ in range(Inspire_Num_Motors * 2)]  # 左右手

class DataBuffer:
    """线程安全的数据缓冲区"""
    def __init__(self):
        self.data = None
        self.lock = threading.Lock()

    def get_data(self):
        with self.lock:
            return self.data

    def set_data(self, data):
        with self.lock:
            self.data = data

class InspireController:
    """因时灵巧手控制器"""
    
    def __init__(self, hand_freq: float = 100.0):
        """
        初始化因时灵巧手控制器
        
        Args:
            hand_freq: 手部控制频率 (Hz)
        """
        print("初始化因时灵巧手控制器...")
        
        # 控制参数
        self.hand_freq = hand_freq
        self.hand_dt = 1.0 / hand_freq
        
        # 目标值
        self.left_hand_target  = np.full(Inspire_Num_Motors, 1.0)
        self.right_hand_target = np.full(Inspire_Num_Motors, 1.0)
        
        # 状态缓冲区
        self.hand_state_buffer = DataBuffer()
        
        # 初始化DDS通信
        self._init_dds_state()
        
        # 初始化控制线程
        self._init_control_threads()
        
        print("因时灵巧手控制器初始化完成!")

    def _init_dds_state(self):
        """初始化DDS通信"""
        # ChannelFactoryInitialize(0) #当机械臂和灵巧手同时使用时，需要注释掉
        self._init_hand_dds_state()

    def _init_hand_dds_state(self):
        # 因时手通信
        self.hand_cmd_publisher = ChannelPublisher(kTopicInspireCommand, MotorCmds_)
        self.hand_cmd_publisher.Init()
        self.hand_state_subscriber = ChannelSubscriber(kTopicInspireState, MotorStates_)
        self.hand_state_subscriber.Init()
        # 启动状态订阅线程
        self._start_hand_state_subscription()
        # 初始化因时手控制消息
        self.hand_msg = MotorCmds_()
        self.hand_msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(12)]  # 左右手各6个关节

    def _start_hand_state_subscription(self):
        """因时手状态订阅线程"""
        self.hand_subscribe_thread = threading.Thread(target=self._subscribe_hand_state)
        self.hand_subscribe_thread.daemon = True
        self.hand_subscribe_thread.start()
        # 等待状态数据 
        while not self.hand_state_buffer.get_data():
            time.sleep(0.01)
            print("[InspireController] 等待因时手状态数据...")
        self.all_motor_q = self.get_current_dual_hand_q()
        print(f"当前灵巧手关节位置:\n{self.all_motor_q} \n")

    def _init_control_threads(self):
        """启动控制线程"""
        # 因时手控制线程
        self._start_hand_threads()

    def _start_hand_threads(self):
        # 因时手控制线程
        self.hand_control_thread = threading.Thread(target=self._hand_control_loop)
        self.hand_control_lock = threading.Lock()
        self.hand_control_thread.daemon = True
        self.hand_control_thread.start()

    def _subscribe_hand_state(self):
        """订阅因时手状态"""
        while True:
            msg = self.hand_state_subscriber.Read()
            if msg is not None:
                hand_state = InspireHandState()
                for id in range(12):  # 左右手各6个关节
                    hand_state.motor_state[id].q = msg.states[id].q
                    hand_state.motor_state[id].dq = msg.states[id].dq
                self.hand_state_buffer.set_data(hand_state)
            time.sleep(0.002)

    def _hand_control_loop(self):
        """因时手控制循环"""
        while True:
            start_time = time.time()
            
            with self.hand_control_lock:
                left_target = self.left_hand_target.copy()
                right_target = self.right_hand_target.copy()
            
            # 设置左手命令
            for idx, joint_id in enumerate(InspireLeftHandIndex):
                self.hand_msg.cmds[joint_id].q = left_target[idx]
            
            # 设置右手命令
            for idx, joint_id in enumerate(InspireRightHandIndex):
                self.hand_msg.cmds[joint_id].q = right_target[idx]
            
            # 发送命令
            self.hand_cmd_publisher.Write(self.hand_msg)
            
            # 控制频率
            elapsed = time.time() - start_time
            sleep_time = max(0, self.hand_dt - elapsed)
            time.sleep(sleep_time)

    # 公共接口方法
    def set_hand_targets(self, left_hand_q: np.ndarray, right_hand_q: np.ndarray):
        """
        设置双手目标位置
        
        Args:
            left_hand_q: 左手关节角度 (6维)
            right_hand_q: 右手关节角度 (6维)
        """
        if left_hand_q.shape[0] != 6 or right_hand_q.shape[0] != 6:
            raise ValueError("手部关节角度必须为6维")
        
        with self.hand_control_lock:
            self.left_hand_target = left_hand_q.copy()
            self.right_hand_target = right_hand_q.copy()

    def get_current_dual_hand_q(self) -> Tuple[np.ndarray, np.ndarray]:
        """获取双手关节位置"""
        hand_state = self.hand_state_buffer.get_data()
        if hand_state is None:
            return np.zeros(6), np.zeros(6)
        
        left_positions = np.zeros(6)
        right_positions = np.zeros(6)
        
        for idx, joint_id in enumerate(InspireLeftHandIndex):
            left_positions[idx] = hand_state.motor_state[joint_id.value].q
        
        for idx, joint_id in enumerate(InspireRightHandIndex):
            right_positions[idx] = hand_state.motor_state[joint_id.value].q
        
        return left_positions, right_positions

    def ctrl_dual_hand_go_home(self):
        '''Move both the left and right hands of the robot to their home position by setting the target joint angles (q) and torques (tau) to zero.'''
        print("[InspireController] ctrl_dual_hand_go_home start...")
        with self.hand_control_lock:
            self.left_hand_target =  np.full(Inspire_Num_Motors, 1.0)
            self.right_hand_target = np.full(Inspire_Num_Motors, 1.0)
        # 等待到达目标位置
        tolerance = 0.05
        while True:
            left_hand_q, right_hand_q = self.get_current_dual_hand_q()
            
            if (np.all(np.abs(left_hand_q) < tolerance) and 
                np.all(np.abs(right_hand_q) < tolerance)):
                print("[InspireController] 灵巧手已到达初始位置")
                break
            time.sleep(0.05)

    def get_hand_state(self) -> Dict[str, Any]:
        """获取手部状态"""
        left_hand_q, right_hand_q = self.get_current_dual_hand_q()
        
        return {
            'left_hand_q': left_hand_q,
            'right_hand_q': right_hand_q,
            'timestamp': time.time()
        }

# 关节索引定义
class InspireLeftHandIndex(IntEnum):
    """因时左手关节索引"""
    kLeftHandPinky = 6
    kLeftHandRing = 7
    kLeftHandMiddle = 8
    kLeftHandIndex = 9
    kLeftHandThumbBend = 10
    kLeftHandThumbRotation = 11

class InspireRightHandIndex(IntEnum):
    """因时右手关节索引"""
    kRightHandPinky = 0
    kRightHandRing = 1
    kRightHandMiddle = 2
    kRightHandIndex = 3
    kRightHandThumbBend = 4
    kRightHandThumbRotation = 5


# 使用示例
if __name__ == "__main__":
    # 创建控制器
    controller = InspireController()
    
    try:
        # 获取当前状态
        state = controller.get_hand_state()
        print("当前手部状态:")
        print(f"左手关节角度: {state['left_hand_q']}")
        print(f"右手关节角度: {state['right_hand_q']}")
        
        # 设置目标位置
        left_hand_target = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
        right_hand_target = np.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.3])
        
        controller.set_hand_targets(left_hand_target, right_hand_target)
        
        # 运行一段时间
        time.sleep(5.0)
        
        # 回到初始位置
        controller.ctrl_dual_hand_go_home()
        
    except KeyboardInterrupt:
        print("程序被用户中断")
    finally:
        print("程序结束")
