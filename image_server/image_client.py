"""
机器人视觉图像客户端 - 增强版

此脚本提供机器人眼睛图片的实时获取和可视化功能。

主要功能:
1. 实时图片流获取
2. 单张图片可视化
3. 实时图片流可视化
4. 视觉仪表板（带统计信息）
5. 交互式控制功能

使用方法:
    python image_client.py

依赖库:
    - opencv-python (cv2)
    - pyzmq
    - numpy

作者: AI Assistant
版本: 2.0 (增强可视化版)
"""

import cv2
import zmq
import numpy as np
import time
import struct
import threading
from collections import deque
from multiprocessing import shared_memory


class RealTimeImageGetter:
    """实时图片获取器"""
    def __init__(self, server_address="192.168.123.164", port=5555, target_shape=(480, 640)):
        """
        初始化实时图片获取器

        Args:
            server_address (str): 服务端IP地址
            port (int): 服务端端口
            target_shape (tuple): 目标图片尺寸 (H, W)
        """
        self.server_address = server_address
        self.port = port
        self.target_shape = target_shape

        self.latest_image = None
        self.image_ready = False
        self.running = False
        self.receive_thread = None


    def start(self):
        """启动实时图片获取"""
        if self.running:
            print("图片获取器已在运行")
            return

        self.running = True

        # 启动接收线程
        self.receive_thread = threading.Thread(target=self._receive_loop, daemon=True)
        self.receive_thread.start()

        print(f"等待图片流连接到 {self.server_address}:{self.port}...")

        # 等待第一张图片
        timeout = 10  # 10秒超时
        start_time = time.time()
        while not self.image_ready and time.time() - start_time < timeout:
            time.sleep(0.1)

        if not self.image_ready:
            print("警告：等待图片超时")
            return False

        print("图片流连接成功！")
        return True

    def stop(self):
        """停止实时图片获取"""
        self.running = False
        if self.receive_thread and self.receive_thread.is_alive():
            self.receive_thread.join(timeout=1.0)
        print("图片获取器已停止")

    def get_latest_image(self):
        """获取最新图片"""
        return self.latest_image.copy() if self.latest_image is not None else None

    def show_image(self, window_name="Robot Vision", wait_key=1):
        """
        显示当前图片

        Args:
            window_name (str): 窗口名称
            wait_key (int): 等待键盘输入的时间(ms)，0表示无限等待
        """
        if self.latest_image is not None:
            cv2.imshow(window_name, self.latest_image)
            if wait_key > 0:
                key = cv2.waitKey(wait_key)
                return key
            else:
                cv2.waitKey(0)
        return -1

    def visualize_stream(self, window_name="Robot Vision Stream", fps=30, duration=None):
        """
        可视化实时图片流

        Args:
            window_name (str): 窗口名称
            fps (int): 显示帧率
            duration (float): 显示持续时间(秒)，None表示持续显示直到按键中断
        """
        if not self.image_ready:
            print("图片流未准备好，无法可视化")
            return

        print(f"开始可视化图片流...")
        print("控制键: 'q'/ESC-退出, 'p'-暂停/恢复, 's'-保存当前帧, 'i'-显示信息")

        frame_interval = 1.0 / fps
        start_time = time.time()
        paused = False
        frame_count = 0

        try:
            while self.running and self.image_ready:
                current_time = time.time()

                if not paused:
                    # 显示图片
                    key = self.show_image(window_name, wait_key=1)
                    frame_count += 1
                else:
                    # 暂停状态，只检查键盘输入
                    key = cv2.waitKey(100)

                # 处理键盘输入
                if key == ord('q') or key == 27:  # 'q' 或 ESC 键
                    print("用户退出可视化")
                    break
                elif key == ord('p'):  # 暂停/恢复
                    paused = not paused
                    status = "暂停" if paused else "恢复"
                    print(f"可视化已{status}")
                elif key == ord('s') and not paused:  # 保存图片
                    if self.latest_image is not None:
                        filename = f"robot_vision_{int(time.time())}.jpg"
                        cv2.imwrite(filename, self.latest_image)
                        print(f"当前帧已保存为: {filename}")
                elif key == ord('i') and not paused:  # 显示信息
                    if self.latest_image is not None:
                        elapsed_time = current_time - start_time
                        fps_actual = frame_count / elapsed_time if elapsed_time > 0 else 0
                        print(f"信息: 帧数={frame_count}, 运行时间={elapsed_time:.1f}s, 实际FPS={fps_actual:.1f}")

                # 检查持续时间
                if duration is not None and (current_time - start_time) > duration:
                    print(f"可视化持续时间 {duration} 秒已到")
                    break

                # 控制帧率 (非暂停状态)
                if not paused:
                    elapsed = time.time() - current_time
                    if elapsed < frame_interval:
                        time.sleep(frame_interval - elapsed)

        except KeyboardInterrupt:
            print("可视化被中断")
        finally:
            cv2.destroyWindow(window_name)

    def _receive_loop(self):
        """接收循环"""
        # Set up ZeroMQ context and socket
        context = zmq.Context()
        socket = context.socket(zmq.SUB)
        try:
            socket.connect(f"tcp://{self.server_address}:{self.port}")
            socket.setsockopt_string(zmq.SUBSCRIBE, "")
            print(f"图片客户端已启动，连接到 {self.server_address}:{self.port}")
        except Exception as e:
            print(f"图片客户端连接失败: {e}")
            return

        try:
            while self.running:
                # Receive message with timeout
                try:
                    message = socket.recv(zmq.NOBLOCK)
                except zmq.Again:
                    # No message available, continue
                    time.sleep(0.01)
                    continue

                # Decode image
                np_img = np.frombuffer(message, dtype=np.uint8)
                current_image = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

                if current_image is not None:
                    # 处理图片
                    processed_image = self._process_image(current_image)
                    self.latest_image = processed_image
                    self.image_ready = True

        except Exception as e:
            print(f"图片接收过程中出错: {e}")
        finally:
            socket.close()
            context.term()

    def _process_image(self, img):
        """处理图片尺寸"""
        height, width = img.shape[:2]

        # 如果图片是拼接的双目图像，取右半部分
        if width > height:  # 可能是拼接图像
            processed_img = img[:, width//2:]  # 取右半部分
        else:
            processed_img = img

        # 调整到目标尺寸
        if processed_img.shape[:2] != self.target_shape:
            processed_img = cv2.resize(processed_img, (self.target_shape[1], self.target_shape[0]))

        return processed_img


def get_real_time_image(server_address="192.168.123.164", port=5555, target_shape=(480, 640)):
    """
    获取单张实时图片的便捷函数

    Args:
        server_address (str): 服务端IP地址
        port (int): 服务端端口
        target_shape (tuple): 目标图片尺寸 (H, W)

    Returns:
        np.ndarray: 处理后的图片，尺寸为 target_shape
    """
    getter = RealTimeImageGetter(server_address, port, target_shape)
    if getter.start():
        time.sleep(0.1)  # 等待一小段时间确保图片稳定
        image = getter.get_latest_image()
        getter.stop()
        return image
    return None


def visualize_single_image(server_address="192.168.123.164", port=5555, target_shape=(480, 640), window_name="Robot Vision"):
    """
    获取并可视化单张图片

    Args:
        server_address (str): 服务端IP地址
        port (int): 服务端端口
        target_shape (tuple): 目标图片尺寸 (H, W)
        window_name (str): 显示窗口名称

    Returns:
        bool: 是否成功显示图片
    """
    print("正在获取单张图片...")
    image = get_real_time_image(server_address, port, target_shape)

    if image is not None:
        print(f"成功获取图片，尺寸: {image.shape}")
        cv2.imshow(window_name, image)

        print("按任意键关闭窗口，或按 's' 保存图片")
        key = cv2.waitKey(0)

        if key == ord('s'):
            filename = f"robot_vision_{int(time.time())}.jpg"
            cv2.imwrite(filename, image)
            print(f"图片已保存为: {filename}")

        cv2.destroyWindow(window_name)
        return True
    else:
        print("获取图片失败")
        return False


def visualize_image_stream(server_address="192.168.123.164", port=5555, target_shape=(480, 640),
                          window_name="Robot Vision Stream", fps=30, duration=None):
    """
    可视化实时图片流

    Args:
        server_address (str): 服务端IP地址
        port (int): 服务端端口
        target_shape (tuple): 目标图片尺寸 (H, W)
        window_name (str): 显示窗口名称
        fps (int): 显示帧率
        duration (float): 显示持续时间(秒)，None表示持续显示

    Returns:
        bool: 是否成功启动可视化
    """
    print("正在启动实时图片流可视化...")

    getter = RealTimeImageGetter(server_address, port, target_shape)

    try:
        if getter.start():
            getter.visualize_stream(window_name, fps, duration)
            return True
        else:
            print("无法连接到图片流")
            return False
    except KeyboardInterrupt:
        print("可视化被用户中断")
        return True
    finally:
        getter.stop()
        cv2.destroyAllWindows()


def create_vision_dashboard(server_address="192.168.123.164", port=5555, target_shape=(480, 640)):
    """
    创建一个包含统计信息的视觉仪表板

    Args:
        server_address (str): 服务端IP地址
        port (int): 服务端端口
        target_shape (tuple): 目标图片尺寸 (H, W)
    """
    print("正在启动视觉仪表板...")

    getter = RealTimeImageGetter(server_address, port, target_shape)
    start_time = time.time()
    frame_count = 0

    try:
        if getter.start():
            print("视觉仪表板已启动")
            print("控制键: 'q'/ESC-退出, 'r'-重置统计, 'c'-清除控制台")

            while getter.running and getter.image_ready:
                current_time = time.time()
                elapsed_time = current_time - start_time

                # 获取当前图片
                image = getter.get_latest_image()
                if image is not None:
                    frame_count += 1

                    # 计算统计信息
                    fps = frame_count / elapsed_time if elapsed_time > 0 else 0
                    image_shape = image.shape
                    image_dtype = str(image.dtype)
                    image_range = f"{image.min()}-{image.max()}"

                    # 在图片上添加统计信息
                    display_image = image.copy()

                    # 添加文字信息
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.6
                    font_color = (255, 255, 255)
                    font_thickness = 2

                    # 添加黑色背景矩形以提高文字可读性
                    overlay = display_image.copy()
                    cv2.rectangle(overlay, (10, 10), (400, 120), (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.6, display_image, 0.4, 0, display_image)

                    # 添加统计信息
                    cv2.putText(display_image, f"FPS: {fps:.1f}", (20, 30), font, font_scale, font_color, font_thickness)
                    cv2.putText(display_image, f"Frames: {frame_count}", (20, 55), font, font_scale, font_color, font_thickness)
                    cv2.putText(display_image, f"Resolution: {image_shape[1]}x{image_shape[0]}", (20, 80), font, font_scale, font_color, font_thickness)
                    cv2.putText(display_image, f"Time: {elapsed_time:.1f}s", (20, 105), font, font_scale, font_color, font_thickness)

                    # 显示图片
                    cv2.imshow("Robot Vision Dashboard", display_image)
                    key = cv2.waitKey(1)

                    # 处理键盘输入
                    if key == ord('q') or key == 27:  # 退出
                        break
                    elif key == ord('r'):  # 重置统计
                        start_time = time.time()
                        frame_count = 0
                        print("统计信息已重置")
                    elif key == ord('c'):  # 清除控制台
                        print("\033c", end="")  # 清除终端屏幕
                        print("视觉仪表板运行中...")
                        print("控制键: 'q'/ESC-退出, 'r'-重置统计, 'c'-清除控制台")

            print("视觉仪表板已关闭")
            return True
        else:
            print("无法连接到图片流")
            return False

    except KeyboardInterrupt:
        print("仪表板被用户中断")
        return True
    finally:
        getter.stop()
        cv2.destroyAllWindows()



if __name__ == "__main__":
    # 示例1: 可视化单张图片
    print("=== 可视化单张实时图片示例 ===")
    success = visualize_single_image(
        server_address="192.168.123.164",
        port=5555,
        target_shape=(480, 640),
        window_name="Robot Vision - Single Image"
    )

    if success:
        print("单张图片可视化完成")
    else:
        print("单张图片可视化失败")

    print("\n" + "="*50)

    # 示例2: 可视化实时图片流 (10秒演示)
    print("=== 可视化实时图片流示例 (10秒) ===")
    success = visualize_image_stream(
        server_address="192.168.123.164",
        port=5555,
        target_shape=(480, 640),
        window_name="Robot Vision Stream",
        fps=30,
        duration=10.0  # 10秒后自动停止
    )

    if success:
        print("实时图片流可视化完成")
    else:
        print("实时图片流可视化失败")

    print("\n" + "="*50)

    # 示例3: 视觉仪表板 (带统计信息)
    print("=== 视觉仪表板示例 ===")
    print("这个示例会在图片上叠加实时统计信息，包括:")
    print("  - 当前FPS (帧率)")
    print("  - 处理的总帧数")
    print("  - 图片分辨率")
    print("  - 运行时间")
    print("控制键: 'q'/ESC-退出, 'r'-重置统计, 'c'-清除控制台")

    success = create_vision_dashboard(
        server_address="192.168.123.164",
        port=5555,
        target_shape=(480, 640)
    )

    if success:
        print("视觉仪表板演示完成")
    else:
        print("视觉仪表板演示失败")

    print("\n运行完成！")