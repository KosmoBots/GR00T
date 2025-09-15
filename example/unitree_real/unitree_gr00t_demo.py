#!/usr/bin/env python3
"""
G1双臂状态监控使用示例
演示如何使用后台线程和直接函数调用来获取机器人双臂状态
"""

import time
import sys
import os
import json_numpy
import numpy as np
import requests
import cv2
import threading
import queue
# 添加路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from get_arm_state import G1ArmStateMonitor
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from image_server.image_client import RealTimeImageGetter
from g1_simple_control import G1SimpleController

json_numpy.patch()            # 解决numpy和json的兼容性问题

def convert_action_to_target_angles(action_left, action_right, time_step=0):
    """
    将GR00T的action数组转换为机器人控制器需要的target_angles格式

    Args:
        action_left: 左臂动作数组，形状为(16, 7)
        action_right: 右臂动作数组，形状为(16, 7)
        time_step: 使用第几个时间步的数据，默认使用第0个

    Returns:
        target_angles: 字典格式的关节角度
    """
    # 确保使用有效的time_step
    if time_step >= len(action_left):
        time_step = 0

    # 提取指定时间步的关节角度
    left_angles = action_left[time_step]   # 7个关节角度
    right_angles = action_right[time_step] # 7个关节角度

    # 转换为target_angles格式
    target_angles = {
        # 左臂角度
        'left_shoulder_pitch': float(left_angles[0]),
        'left_shoulder_roll': float(left_angles[1]),
        'left_shoulder_yaw': float(left_angles[2]),
        'left_elbow': float(left_angles[3]),
        'left_wrist_roll': float(left_angles[4]),
        'left_wrist_pitch': float(left_angles[5]),
        'left_wrist_yaw': float(left_angles[6]),
        # 右臂角度
        'right_shoulder_pitch': float(right_angles[0]),
        'right_shoulder_roll': float(right_angles[1]),
        'right_shoulder_yaw': float(right_angles[2]),
        'right_elbow': float(right_angles[3]),
        'right_wrist_roll': float(right_angles[4]),
        'right_wrist_pitch': float(right_angles[5]),
        'right_wrist_yaw': float(right_angles[6])
    }

    return target_angles

def create_input(frame, feedback):
    obs = {
    "video.rs_view": frame,  # Unitree G1使用的视频键名
    "state.left_arm": np.array([feedback['left']]),  # 包装成二维数组格式
    "state.right_arm": np.array([feedback['right']]),  # 包装成二维数组格式
    "state.left_hand": np.zeros((1, 6)),  # 手部状态
    "state.right_hand": np.zeros((1, 6)),  # 手部状态
    "annotation.human.task_description": ["Place the red square into the white box."],  # 任务描述
    }

    return obs


if __name__ == "__main__":
    """角度控制演示"""
    print("G1机器人角度控制演示")
    print("\n⚠️  警告: 请确保机器人周围没有障碍物！")
    input("按Enter键继续...")

    # 初始化通信 - 正确解析网络接口参数

    # 只检查最后一个参数是否为网络接口（如果它不是已知动作）
    ChannelFactoryInitialize(0)
    # 创建控制器
    controller = G1SimpleController()
    controller.Init()
    controller.Start()
    print("\n控制程序正在运行...")
    
    # 设置初始角度，也就是双臂抬起
    target_angles = {
        # 左臂角度 (最新数据)
        'left_shoulder_pitch': 0.1733,
        'left_shoulder_roll': -0.1928,
        'left_shoulder_yaw': 0.1018,
        'left_elbow': -0.1408,
        'left_wrist_roll': -0.0406,
        'left_wrist_pitch': -0.1206,
        'left_wrist_yaw': -0.1178,
        # 右臂角度 (最新数据)
        'right_shoulder_pitch': 0.1466,
        'right_shoulder_roll': 0.1927,
        'right_shoulder_yaw': -0.1122,
        'right_elbow': -0.243,
        'right_wrist_roll': 0.0491,
        'right_wrist_pitch': -0.0186,
        'right_wrist_yaw': 0.144
    }
    controller.SetJointAnglesSmooth(target_angles, duration=5.0)

    # 等待初始化完成
    print("\n机器人初始化完成！")
    print("现在可以开始GR00T推理控制...")
    print("输入 'r' 开始推理控制，输入 'q' 退出程序")

    # 等待用户输入
    while True:
        user_input = input("\n请输入命令 (r=开始推理, q=退出): ").strip().lower()
        if user_input == 'q':
            print("程序退出")
            sys.exit(0)
        elif user_input == 'r':
            print("开始GR00T推理控制模式...")
            break
        else:
            print("无效输入，请输入 'r' 或 'q'")

    # 初始化通信
    # ChannelFactoryInitialize(0)
    
    # 创建监控器
    monitor = G1ArmStateMonitor()
    monitor.Init()

    # 启动后台监控
    monitor.StartBackgroundMonitor()

    # 启动图片获取器
    getter = RealTimeImageGetter(server_address="192.168.123.164", port=5555, target_shape=(480, 640))
    getter.start()

    
    print("后台监控已启动...")
    print("等待数据准备...")

    # 等待数据准备好，最多等待2秒
    max_wait_time = 2.0
    wait_start = time.time()
    angles = None

    while time.time() - wait_start < max_wait_time:
        angles = monitor.GetLatestJointAngles()
        if angles is not None:
            break
        time.sleep(0.05)  # 50ms检查一次

    if angles is None:
        print("警告：等待超时，仍未获取到数据")
    else:
        print("数据准备完成！")
        print("首次获取的角度:", angles)
    print()



    # 开始循环，获取图片，处理图片，获取反馈，处理反馈，获取action，发送action
    print("\n" + "="*60)
    print("GR00T推理控制模式已启动")
    print("在推理过程中可以输入以下命令:")
    print("  'p' - 暂停推理")
    print("  'c' - 继续推理")
    print("  'q' - 退出程序")
    print("注意: 输入命令时可能需要按Enter键确认")
    print("="*60)

    running = True
    paused = False

    # 创建用户输入队列和监听线程
    input_queue = queue.Queue()

    def input_listener():
        """后台线程监听用户输入"""
        while running:
            try:
                user_input = input().strip().lower()
                input_queue.put(user_input)
            except (EOFError, KeyboardInterrupt):
                input_queue.put('q')
                break

    # 启动输入监听线程
    input_thread = threading.Thread(target=input_listener, daemon=True)
    input_thread.start()

    while running:
        #获取图片
        frame = getter.get_latest_image()

        # 将图像从480×640缩放到256×256（GR00T期望的尺寸）
        frame_resized = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_LINEAR)
        frame_expanded = frame_resized.reshape(1, 256, 256, 3)

        #可视化图片
        if frame is not None:
            cv2.imwrite("example/debug_images/frame.png", frame)

        feedback = monitor.GetLatestJointAngles()

        #处理图片为输入到模型中的数据格式
        input_data = create_input(frame_expanded, feedback)

        print("\n开始GR00T推理...")

        #gr00t推理返回response
        #和gr00t交互，通过http请求获取gr00t的action
        time_start = time.time()
        response = requests.post(
            "http://localhost:8000/act",
            # "http://159.223.171.199:44989/act",   # Bore tunnel
            json={"observation": input_data},
        )
        action = response.json()
        time_end = time.time()
        print(f"GR00T推理时间: {time_end - time_start:.2f} 秒")

        # 提取动作数组
        action_left = action['action.left_arm']   # (16, 7)
        action_right = action['action.right_arm'] # (16, 7)

        start_chunk_time = time.time()

        # 遍历所有16个时间步的动作
        for time_step in range(len(action_left)):
            print(f"\n执行第 {time_step + 1}/16 步动作")

            # 将GR00T动作转换为target_angles格式
            target_angles = convert_action_to_target_angles(action_left, action_right, time_step)

            # 打印当前执行的角度（可选）
            print(f"左臂角度: {target_angles['left_shoulder_pitch']:.4f}, {target_angles['left_elbow']:.4f}")
            print(f"右臂角度: {target_angles['right_shoulder_pitch']:.4f}, {target_angles['right_elbow']:.4f}")

            # 发送到机器人控制器
            controller.SetJointAnglesSmooth(target_angles, duration=0.05)  # 每个动作执行0.2秒

            # 在执行动作时短暂等待，但不重新获取图像/状态（保持推理频率）
            time.sleep(0.2)  # 等待执行完成

        end_chunk_time = time.time()
        print(f"\n-------总执行时间: {end_chunk_time - start_chunk_time:.2f} 秒-------")
        print("#####################################################################")

    # 程序结束清理
    print("\n程序结束，正在清理资源...")
    try:
        monitor.StopBackgroundMonitor()
        getter.stop()
    except Exception as e:
        print(f"清理过程中出现错误: {e}")

    print("GR00T推理控制程序已退出")


    

   