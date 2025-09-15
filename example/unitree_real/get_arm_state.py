import time
import sys
import numpy as np
import threading
from threading import Thread, Lock

from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

class G1ArmStateMonitor:
    """G1机器人双臂完整状态实时监控器"""

    def __init__(self):
        self.low_state = None
        self.running = True
        self.monitoring = False

        # 线程和锁
        self.state_lock = Lock()
        self.monitor_thread = None
        self.latest_state = None
        self.latest_arrays = None

        # 双臂关节索引
        self.left_arm_indices = [15, 16, 17, 18, 19, 20, 21]
        self.right_arm_indices = [22, 23, 24, 25, 26, 27, 28]

        # 关节名称映射
        self.joint_names = {
            15: "左肩俯仰", 16: "左肩滚动", 17: "左肩偏航", 18: "左肘关节",
            19: "左腕滚动", 20: "左腕俯仰", 21: "左腕偏航",
            22: "右肩俯仰", 23: "右肩滚动", 24: "右肩偏航", 25: "右肘关节",
            26: "右腕滚动", 27: "右腕俯仰", 28: "右腕偏航"
        }

    def Init(self):
        """初始化通信通道"""
        self.state_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.state_subscriber.Init(self.StateHandler, 10)
        print("G1双臂完整状态监控器初始化完成...")

    def StateHandler(self, msg: LowState_):
        """状态更新回调"""
        with self.state_lock:
            self.low_state = msg
            # 实时更新最新状态
            if self.monitoring:
                self.latest_state = self._process_state(msg)
                self.latest_arrays = self._process_arrays(msg)

    def _process_state(self, low_state):
        """处理状态数据"""
        left_state = {}
        right_state = {}

        # 获取左臂关节状态
        for i in self.left_arm_indices:
            motor = low_state.motor_state[i]
            joint_name = self.joint_names.get(i, f"关节{i}")

            left_state[joint_name] = {
                'position': {
                    'rad': round(motor.q, 4),
                    'deg': round(np.degrees(motor.q), 2)
                },
                'velocity': {
                    'rad_s': round(motor.dq, 4),
                    'deg_s': round(np.degrees(motor.dq), 2)
                },
                'acceleration': {
                    'rad_s2': round(motor.ddq, 4),
                    'deg_s2': round(np.degrees(motor.ddq), 2)
                },
                'torque': round(motor.tau_est, 4),
                'temperature': motor.temperature,
                'voltage': round(motor.vol, 4),
                'mode': motor.mode,
                'motor_state': motor.motorstate
            }

        # 获取右臂关节状态
        for i in self.right_arm_indices:
            motor = low_state.motor_state[i]
            joint_name = self.joint_names.get(i, f"关节{i}")

            right_state[joint_name] = {
                'position': {
                    'rad': round(motor.q, 4),
                    'deg': round(np.degrees(motor.q), 2)
                },
                'velocity': {
                    'rad_s': round(motor.dq, 4),
                    'deg_s': round(np.degrees(motor.dq), 2)
                },
                'acceleration': {
                    'rad_s2': round(motor.ddq, 4),
                    'deg_s2': round(np.degrees(motor.ddq), 2)
                },
                'torque': round(motor.tau_est, 4),
                'temperature': motor.temperature,
                'voltage': round(motor.vol, 4),
                'mode': motor.mode,
                'motor_state': motor.motorstate
            }

        return {'left': left_state, 'right': right_state}

    def _process_arrays(self, low_state):
        """处理数组数据"""
        # 位置、速度、加速度、力矩数组
        left_position = [round(low_state.motor_state[i].q, 4) for i in self.left_arm_indices]
        left_velocity = [round(low_state.motor_state[i].dq, 4) for i in self.left_arm_indices]
        left_acceleration = [round(low_state.motor_state[i].ddq, 4) for i in self.left_arm_indices]
        left_torque = [round(low_state.motor_state[i].tau_est, 4) for i in self.left_arm_indices]
        left_temperature = [low_state.motor_state[i].temperature for i in self.left_arm_indices]
        left_voltage = [round(low_state.motor_state[i].vol, 4) for i in self.left_arm_indices]

        right_position = [round(low_state.motor_state[i].q, 4) for i in self.right_arm_indices]
        right_velocity = [round(low_state.motor_state[i].dq, 4) for i in self.right_arm_indices]
        right_acceleration = [round(low_state.motor_state[i].ddq, 4) for i in self.right_arm_indices]
        right_torque = [round(low_state.motor_state[i].tau_est, 4) for i in self.right_arm_indices]
        right_temperature = [low_state.motor_state[i].temperature for i in self.right_arm_indices]
        right_voltage = [round(low_state.motor_state[i].vol, 4) for i in self.right_arm_indices]

        return {
            'left': {
                'position': left_position,
                'velocity': left_velocity,
                'acceleration': left_acceleration,
                'torque': left_torque,
                'temperature': left_temperature,
                'voltage': left_voltage
            },
            'right': {
                'position': right_position,
                'velocity': right_velocity,
                'acceleration': right_acceleration,
                'torque': right_torque,
                'temperature': right_temperature,
                'voltage': right_voltage
            }
        }

    def GetArmState(self):
        """获取双臂完整状态（非线程安全，适合单线程使用）"""
        if not self.low_state:
            return None
        return self._process_state(self.low_state)

    def GetArmStateArrays(self):
        """获取双臂状态数组（非线程安全，适合单线程使用）"""
        if not self.low_state:
            return None
        return self._process_arrays(self.low_state)

    def StartBackgroundMonitor(self):
        """启动后台监控线程"""
        if self.monitor_thread and self.monitor_thread.is_alive():
            print("监控线程已在运行")
            return

        self.monitoring = True
        self.monitor_thread = Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        print("后台监控线程已启动")

    def StopBackgroundMonitor(self):
        """停止后台监控线程"""
        self.monitoring = False
        if self.monitor_thread and self.monitor_thread.is_alive():
            self.monitor_thread.join(timeout=1.0)
        print("后台监控线程已停止")

    def _monitor_loop(self):
        """后台监控循环"""
        while self.monitoring and self.running:
            with self.state_lock:
                if self.low_state:
                    self.latest_state = self._process_state(self.low_state)
                    self.latest_arrays = self._process_arrays(self.low_state)
            time.sleep(0.01)  # 10ms更新一次

    def GetLatestArmState(self):
        """获取最新的双臂状态（线程安全，直接调用）"""
        with self.state_lock:
            return self.latest_state.copy() if self.latest_state else None

    def GetLatestArmArrays(self):
        """获取最新的双臂状态数组（线程安全，直接调用）"""
        with self.state_lock:
            return self.latest_arrays.copy() if self.latest_arrays else None

    def GetLatestJointAngles(self):
        """获取最新的关节角度数组（线程安全，直接调用）"""
        with self.state_lock:
            if not self.latest_arrays:
                return None
            return {
                'left': self.latest_arrays['left']['position'],
                'right': self.latest_arrays['right']['position']
            }

    def GetLatestJointTorques(self):
        """获取最新的关节力矩数组（线程安全，直接调用）"""
        with self.state_lock:
            if not self.latest_arrays:
                return None
            return {
                'left': self.latest_arrays['left']['torque'],
                'right': self.latest_arrays['right']['torque']
            }

    def PrintArmState(self, state):
        """打印双臂状态信息"""
        if not state:
            return

        print("\n" + "="*70)
        print("G1机器人双臂完整状态")
        print("="*70)

        # 左臂状态
        print("\n[左臂状态]")
        for joint_name, joint_state in state['left'].items():
            print(f"\n{joint_name}:")
            print(f"  位置: {joint_state['position']['rad']} rad ({joint_state['position']['deg']}°)")
            print(f"  速度: {joint_state['velocity']['rad_s']} rad/s ({joint_state['velocity']['deg_s']}°/s)")
            print(f"  加速度: {joint_state['acceleration']['rad_s2']} rad/s²")
            print(f"  力矩: {joint_state['torque']} Nm")
            print(f"  温度: {joint_state['temperature'][0]}°C")
            print(f"  电压: {joint_state['voltage']} V")
            print(f"  模式: {joint_state['mode']}")

        # 右臂状态
        print("\n[右臂状态]")
        for joint_name, joint_state in state['right'].items():
            print(f"\n{joint_name}:")
            print(f"  位置: {joint_state['position']['rad']} rad ({joint_state['position']['deg']}°)")
            print(f"  速度: {joint_state['velocity']['rad_s']} rad/s ({joint_state['velocity']['deg_s']}°/s)")
            print(f"  加速度: {joint_state['acceleration']['rad_s2']} rad/s²")
            print(f"  力矩: {joint_state['torque']} Nm")
            print(f"  温度: {joint_state['temperature'][0]}°C")
            print(f"  电压: {joint_state['voltage']} V")
            print(f"  模式: {joint_state['mode']}")

    def PrintArmStateCompact(self, state):
        """打印双臂状态的紧凑版本"""
        if not state:
            return

        print("\n" + "="*80)
        print("G1双臂状态快照")
        print("="*80)

        print("\n左臂 [位置(rad)|速度(rad/s)|力矩(Nm)|温度(°C)|电压(V)]:")
        for joint_name, joint_state in state['left'].items():
            print("12")

        print("\n右臂 [位置(rad)|速度(rad/s)|力矩(Nm)|温度(°C)|电压(V)]:")
        for joint_name, joint_state in state['right'].items():
            print("12")

    def StartRealtimeMonitor(self, compact=False):
        """开始实时监控"""
        print("开始实时监控G1机器人双臂完整状态...")
        if compact:
            print("使用紧凑显示模式")
        print("按Ctrl+C退出\n")

        try:
            while self.running:
                state = self.GetArmState()
                if state:
                    if compact:
                        self.PrintArmStateCompact(state)
                    else:
                        self.PrintArmState(state)

                    # 输出数组格式
                    arrays = self.GetArmStateArrays()
                    if arrays:
                        print("\n左臂位置数组:", arrays['left']['position'])
                        print("\n右臂位置数组:", arrays['right']['position'])
                        print("\n左臂力矩数组:", arrays['left']['torque'])
                        print("\n右臂力矩数组:", arrays['right']['torque'])

                time.sleep(0.2)  # 200ms刷新一次
        except KeyboardInterrupt:
            self.running = False
            print("\n监控已停止")

    def GetSingleStateUpdate(self):
        """获取单次状态更新"""
        state = self.GetArmState()
        if state:
            return state
        return None

def demo_background_monitor():
    """演示后台监控功能"""
    print("=== G1双臂状态后台监控演示 ===")

    # 创建监控器
    monitor = G1ArmStateMonitor()
    monitor.Init()

    # 启动后台监控
    monitor.StartBackgroundMonitor()

    print("后台监控已启动，现在可以直接调用函数获取状态...")
    print("按Ctrl+C退出演示\n")

    try:
        for i in range(50):  # 演示5秒
            # 直接调用函数获取最新状态
            angles = monitor.GetLatestJointAngles()
            torques = monitor.GetLatestJointTorques()

            if angles and torques:
                print(f"[{i+1:2d}] 左臂角度: {angles['left']}")
                print(f"      右臂角度: {angles['right']}")
                print(f"      左臂力矩: {torques['left']}")
                print(f"      右臂力矩: {torques['right']}")
                print()

            time.sleep(0.1)  # 100ms间隔

    except KeyboardInterrupt:
        print("\n演示结束")
    finally:
        # 停止后台监控
        monitor.StopBackgroundMonitor()

def demo_realtime_monitor():
    """演示实时监控功能（原始方式）"""
    print("=== G1双臂状态实时监控演示 ===")

    # 创建监控器
    monitor = G1ArmStateMonitor()
    monitor.Init()

    # 检查命令行参数，决定是否使用紧凑模式
    compact_mode = "--compact" in sys.argv

    # 启动实时监控
    monitor.StartRealtimeMonitor(compact=compact_mode)

if __name__ == '__main__':
    # 初始化通信
    if len(sys.argv) > 1 and sys.argv[1] != "--compact" and sys.argv[1] != "--background":
        ChannelFactoryInitialize(0, sys.argv[1])
    else:
        ChannelFactoryInitialize(0)

    # 根据命令行参数选择模式
    if "--background" in sys.argv:
        demo_background_monitor()
    else:
        demo_realtime_monitor()