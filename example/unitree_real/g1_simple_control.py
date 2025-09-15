import time
import sys
import numpy as np
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient


G1_NUM_MOTOR = 29
# PID控制参数
Kp = [
    60, 60, 60, 100, 40, 40,      # legs
    60, 60, 60, 100, 40, 40,      # legs
    60, 40, 40,                   # waist
    40, 40, 40, 40,  40, 40, 40,  # arms
    40, 40, 40, 40,  40, 40, 40   # arms
]
Kd = [
    1, 1, 1, 2, 1, 1,     # legs
    1, 1, 1, 2, 1, 1,     # legs
    1, 1, 1,              # waist
    1, 1, 1, 1, 1, 1, 1,  # arms
    1, 1, 1, 1, 1, 1, 1   # arms
]


class G1JointIndex:
    """G1机器人关节索引定义"""
    LeftHipPitch = 0
    LeftHipRoll = 1
    LeftHipYaw = 2
    LeftKnee = 3
    LeftAnklePitch = 4
    LeftAnkleRoll = 5
    RightHipPitch = 6
    RightHipRoll = 7
    RightHipYaw = 8
    RightKnee = 9
    RightAnklePitch = 10
    RightAnkleRoll = 11
    WaistYaw = 12
    WaistRoll = 13
    WaistPitch = 14
    LeftShoulderPitch = 15
    LeftShoulderRoll = 16
    LeftShoulderYaw = 17
    LeftElbow = 18
    LeftWristRoll = 19
    LeftWristPitch = 20
    LeftWristYaw = 21
    RightShoulderPitch = 22
    RightShoulderRoll = 23
    RightShoulderYaw = 24
    RightElbow = 25
    RightWristRoll = 26
    RightWristPitch = 27
    RightWristYaw = 28



class ControlMode:
    """控制模式"""
    PR = 0  # Series Control for Pitch/Roll Joints
    AB = 1  # Parallel Control for A/B Joints


class ControlStage:
    """控制阶段"""
    INIT = 0        # 初始化阶段
    ARMS_UP = 1     # 双臂抬起阶段
    HOLD = 2        # 保持姿态阶段


class G1SimpleController:
    """G1机器人简单控制器"""
    def __init__(self):
        self.time_ = 0.0
        self.control_dt_ = 0.002  # 2ms控制周期
        self.stage_duration_ = 3.0  # 每个阶段3秒
        self.current_stage_ = ControlStage.INIT
        # 控制命令和状态
        self.low_cmd = unitree_hg_msg_dds__LowCmd_()
        self.low_state = None
        self.mode_machine_ = 0
        self.update_mode_machine_ = False
        # 用户自定义角度 (用于手动控制)
        self.user_angles = {}
        self.manual_control = False

        # 平滑过渡相关变量
        self.smooth_transition = False
        self.smooth_start_angles = {}
        self.smooth_target_angles = {}
        self.smooth_duration = 0.0
        self.smooth_start_time = 0.0
        self.smooth_last_progress = 0.0  # 记录上一次打印的进度

        # 保持姿态相关变量
        self.hold_target_angles = {}  # 保持的目标角度
        self.hold_mode = False        # 是否处于保持模式
        # CRC校验
        self.crc = CRC()
        # 打印计数器
        self.print_counter_ = 0


    def Init(self):
        """初始化控制器"""
        print("正在初始化G1机器人控制器...")
        # 初始化运动切换客户端
        self.msc = MotionSwitcherClient()
        self.msc.SetTimeout(5.0)
        self.msc.Init()
        # 检查并释放当前模式
        status, result = self.msc.CheckMode()
        print(f"当前模式: {result}")
        while result['name']:
            print("正在释放当前模式...")
            self.msc.ReleaseMode()
            status, result = self.msc.CheckMode()
            time.sleep(1)
        # 创建发布者和订阅者
        self.lowcmd_publisher_ = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_publisher_.Init()
        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_subscriber.Init(self.LowStateHandler, 10)
        print("G1机器人控制器初始化完成！")


    def SetJointAngles(self, angles_dict):
        """
        设置关节角度进行手动控制
        Args:
            angles_dict: 关节角度字典
                {
                    'left_shoulder_pitch': float,    # 弧度制
                    'left_shoulder_roll': float,
                    'left_shoulder_yaw': float,
                    'left_elbow': float,
                    'left_wrist_roll': float,
                    'left_wrist_pitch': float,
                    'left_wrist_yaw': float,
                    'right_shoulder_pitch': float,
                    'right_shoulder_roll': float,
                    'right_shoulder_yaw': float,
                    'right_elbow': float,
                    'right_wrist_roll': float,
                    'right_wrist_pitch': float,
                    'right_wrist_yaw': float,
                    'waist_yaw': float,
                    'waist_roll': float,
                    'waist_pitch': float
                }
        """
        self.user_angles = angles_dict.copy()
        self.manual_control = True
        print("已设置用户自定义关节角度")

    def SetJointAnglesSmooth(self, target_angles_dict, duration=2.0):
        """
        平滑过渡到目标关节角度

        Args:
            target_angles_dict: 目标关节角度字典
            duration: 过渡持续时间（秒）
        """
        if not self.low_state:
            print("警告: 机器人状态未准备好，直接设置目标角度")
            self.SetJointAngles(target_angles_dict)
            # 即使没有状态，也设置保持模式
            self.hold_target_angles = target_angles_dict.copy()
            self.hold_mode = True
            return

        # 获取当前关节角度作为起始角度
        current_angles = {}
        joint_name_to_index = {
            'left_shoulder_pitch': G1JointIndex.LeftShoulderPitch,
            'left_shoulder_roll': G1JointIndex.LeftShoulderRoll,
            'left_shoulder_yaw': G1JointIndex.LeftShoulderYaw,
            'left_elbow': G1JointIndex.LeftElbow,
            'left_wrist_roll': G1JointIndex.LeftWristRoll,
            'left_wrist_pitch': G1JointIndex.LeftWristPitch,
            'left_wrist_yaw': G1JointIndex.LeftWristYaw,
            'right_shoulder_pitch': G1JointIndex.RightShoulderPitch,
            'right_shoulder_roll': G1JointIndex.RightShoulderRoll,
            'right_shoulder_yaw': G1JointIndex.RightShoulderYaw,
            'right_elbow': G1JointIndex.RightElbow,
            'right_wrist_roll': G1JointIndex.RightWristRoll,
            'right_wrist_pitch': G1JointIndex.RightWristPitch,
            'right_wrist_yaw': G1JointIndex.RightWristYaw,
            'waist_yaw': G1JointIndex.WaistYaw,
            'waist_roll': G1JointIndex.WaistRoll,
            'waist_pitch': G1JointIndex.WaistPitch
        }

        # 获取所有关节的当前角度
        for joint_name, joint_index in joint_name_to_index.items():
            current_angles[joint_name] = self.low_state.motor_state[joint_index].q

        # 设置平滑过渡参数
        self.smooth_start_angles = current_angles.copy()
        self.smooth_target_angles = target_angles_dict.copy()
        self.smooth_duration = duration
        self.smooth_start_time = self.time_
        self.smooth_transition = True
        self.manual_control = True

        # 设置保持模式参数（过渡完成后保持目标角度）
        self.hold_target_angles = target_angles_dict.copy()
        self.hold_mode = True

   

    def ease_in_out_cubic(self, t):
        """三次缓动函数，让过渡更平滑"""
        if t < 0.5:
            return 4 * t * t * t
        else:
            return 1 - (-2 * t + 2) ** 3 / 2

    def GetSmoothProgress(self):
        """获取平滑过渡进度 (0.0 到 1.0)"""
        if not self.smooth_transition:
            return 1.0

        elapsed_time = self.time_ - self.smooth_start_time
        if elapsed_time >= self.smooth_duration:
            return 1.0

        # 使用缓动函数让过渡更平滑
        linear_progress = elapsed_time / self.smooth_duration
        return self.ease_in_out_cubic(linear_progress)


    def SetJointAngleByIndex(self, joint_index, angle_rad):
        """
        通过关节索引设置单个关节角度
        Args:
            joint_index: 关节索引 (0-28)
            angle_rad: 角度值 (弧度制)
        """
        joint_names = {
            15: "left_shoulder_pitch", 16: "left_shoulder_roll", 17: "left_shoulder_yaw",
            18: "left_elbow", 19: "left_wrist_roll", 20: "left_wrist_pitch", 21: "left_wrist_yaw",
            22: "right_shoulder_pitch", 23: "right_shoulder_roll", 24: "right_shoulder_yaw",
            25: "right_elbow", 26: "right_wrist_roll", 27: "right_wrist_pitch", 28: "right_wrist_yaw",
            12: "waist_yaw", 13: "waist_roll", 14: "waist_pitch"
        }
        if joint_index in joint_names:
            joint_name = joint_names[joint_index]
            self.user_angles[joint_name] = angle_rad
            self.manual_control = True
            print(f"设置关节 {joint_index} ({joint_name}) 角度为 {angle_rad:.3f} 弧度")
        else:
            print(f"无效的关节索引: {joint_index}")



    def EnableManualControl(self, enable=True):
        """启用/禁用手动控制模式"""
        self.manual_control = enable
        if enable:
            print("已启用手动控制模式")
        else:
            print("已禁用手动控制模式，回到自动控制")
            # 清除保持模式
            self.hold_mode = False
            self.hold_target_angles = {}
            self.user_angles = {}


    def GetCurrentJointAngles(self):
        """获取当前设置的关节角度"""
        return self.user_angles.copy()


    def LowStateHandler(self, msg: LowState_):
        """状态回调函数"""
        self.low_state = msg
        # 获取模式信息
        if self.update_mode_machine_ == False:
            self.mode_machine_ = self.low_state.mode_machine
            self.update_mode_machine_ = True
        # 定期打印IMU状态
        self.print_counter_ += 1
        if (self.print_counter_ % 500 == 0):
            self.print_counter_ = 0
            # print(f"IMU状态 - Roll: {self.low_state.imu_state.rpy[0]:.3f}, "
            #       f"Pitch: {self.low_state.imu_state.rpy[1]:.3f}, "
            #       f"Yaw: {self.low_state.imu_state.rpy[2]:.3f}")


    def Start(self):
        """启动控制循环"""
        self.lowCmdWriteThreadPtr = RecurrentThread(
            interval=self.control_dt_,
            target=self.ControlLoop,
            name="simple_control"
        )
        # 等待模式信息更新
        print("等待机器人状态信息...")
        while self.update_mode_machine_ == False:
            time.sleep(1)
        print("开始执行控制序列...")
        self.lowCmdWriteThreadPtr.Start()


    def ControlLoop(self):
        """主控制循环"""
        self.time_ += self.control_dt_
        # 检查是否启用手动控制或保持模式
        if (self.manual_control and self.user_angles) or (self.hold_mode and self.hold_target_angles):
            self._ManualControlStage()
        else:
            # 根据当前阶段执行不同的控制逻辑
            if self.current_stage_ == ControlStage.INIT:
                self._InitStage()
            elif self.current_stage_ == ControlStage.ARMS_UP:
                self._ArmsUpStage()
            elif self.current_stage_ == ControlStage.HOLD:
                self._HoldStage()
        # 发送控制命令
        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.lowcmd_publisher_.Write(self.low_cmd)



    def _ManualControlStage(self):
        """手动控制阶段：使用用户设置的角度"""
        # 设置控制模式
        self.low_cmd.mode_pr = ControlMode.PR
        self.low_cmd.mode_machine = self.mode_machine_
        # 首先设置所有关节的基本参数
        for i in range(G1_NUM_MOTOR):
            self.low_cmd.motor_cmd[i].mode = 1  # 启用电机
            self.low_cmd.motor_cmd[i].tau = 0.0  # 力矩设为0
            self.low_cmd.motor_cmd[i].dq = 0.0   # 速度设为0
            self.low_cmd.motor_cmd[i].kp = Kp[i]
            self.low_cmd.motor_cmd[i].kd = Kd[i]
        # 关节名称到索引的映射
        joint_name_to_index = {
            'left_shoulder_pitch': G1JointIndex.LeftShoulderPitch,
            'left_shoulder_roll': G1JointIndex.LeftShoulderRoll,
            'left_shoulder_yaw': G1JointIndex.LeftShoulderYaw,
            'left_elbow': G1JointIndex.LeftElbow,
            'left_wrist_roll': G1JointIndex.LeftWristRoll,
            'left_wrist_pitch': G1JointIndex.LeftWristPitch,
            'left_wrist_yaw': G1JointIndex.LeftWristYaw,
            'right_shoulder_pitch': G1JointIndex.RightShoulderPitch,
            'right_shoulder_roll': G1JointIndex.RightShoulderRoll,
            'right_shoulder_yaw': G1JointIndex.RightShoulderYaw,
            'right_elbow': G1JointIndex.RightElbow,
            'right_wrist_roll': G1JointIndex.RightWristRoll,
            'right_wrist_pitch': G1JointIndex.RightWristPitch,
            'right_wrist_yaw': G1JointIndex.RightWristYaw,
            'waist_yaw': G1JointIndex.WaistYaw,
            'waist_roll': G1JointIndex.WaistRoll,
            'waist_pitch': G1JointIndex.WaistPitch
        }
        # 处理平滑过渡和保持模式
        if self.smooth_transition:
            progress = self.GetSmoothProgress()

            if progress >= 1.0:
                # 平滑过渡完成，进入保持模式
                self.smooth_transition = False
                self.user_angles = self.smooth_target_angles.copy()
                print("平滑过渡完成，进入保持模式")
                print("机器人将一直保持当前姿势...")
            else:
                # 计算当前时刻的角度（线性插值）
                current_angles = {}
                for joint_name in self.smooth_target_angles:
                    if joint_name in self.smooth_start_angles:
                        start_angle = self.smooth_start_angles[joint_name]
                        target_angle = self.smooth_target_angles[joint_name]
                        current_angle = start_angle + (target_angle - start_angle) * progress
                        current_angles[joint_name] = current_angle
                    else:
                        current_angles[joint_name] = self.smooth_target_angles[joint_name]

                self.user_angles = current_angles

                # 只有当进度有明显变化时才打印，避免打印过于频繁
                if abs(progress - self.smooth_last_progress) >= 0.02:  # 2%的进度变化
                    self.smooth_last_progress = progress

        # 如果处于保持模式但没有平滑过渡，使用保持的目标角度
        elif self.hold_mode and self.hold_target_angles:
            self.user_angles = self.hold_target_angles.copy()

        # 应用用户设置的角度（包括平滑过渡计算出的角度）
        for joint_name, angle in self.user_angles.items():
            if joint_name in joint_name_to_index:
                joint_index = joint_name_to_index[joint_name]
                # 应用关节角度限制
                limited_angle = self._applyJointLimit(angle, joint_index)
                self.low_cmd.motor_cmd[joint_index].q = limited_angle
        # 对于没有设置角度的关节，使用当前位置
        for joint_name, joint_index in joint_name_to_index.items():
            if joint_name not in self.user_angles and self.low_state:
                current_angle = self.low_state.motor_state[joint_index].q
                self.low_cmd.motor_cmd[joint_index].q = current_angle


    def _applyJointLimit(self, angle, joint_index):
        """应用关节角度限制"""
        # 定义各个关节的角度限制 (弧度制)
        joint_limits = {
            # 肩关节
            G1JointIndex.LeftShoulderPitch: (-np.pi/2, np.pi/2),    # ±90度
            G1JointIndex.RightShoulderPitch: (-np.pi/2, np.pi/2),
            G1JointIndex.LeftShoulderRoll: (-np.pi/3, np.pi/3),     # ±60度
            G1JointIndex.RightShoulderRoll: (-np.pi/3, np.pi/3),
            G1JointIndex.LeftShoulderYaw: (-np.pi/2, np.pi/2),
            G1JointIndex.RightShoulderYaw: (-np.pi/2, np.pi/2),
            # 肘关节
            G1JointIndex.LeftElbow: (-np.pi/2, np.pi/2),             # ±90度
            G1JointIndex.RightElbow: (-np.pi/2, np.pi/2),
            # 腕关节
            G1JointIndex.LeftWristRoll: (-np.pi/2, np.pi/2),
            G1JointIndex.RightWristRoll: (-np.pi/2, np.pi/2),
            G1JointIndex.LeftWristPitch: (-np.pi/2, np.pi/2),
            G1JointIndex.RightWristPitch: (-np.pi/2, np.pi/2),
            G1JointIndex.LeftWristYaw: (-np.pi/2, np.pi/2),
            G1JointIndex.RightWristYaw: (-np.pi/2, np.pi/2),
            # 腰关节
            G1JointIndex.WaistYaw: (-np.pi/4, np.pi/4),             # ±45度
            G1JointIndex.WaistRoll: (-np.pi/6, np.pi/6),            # ±30度
            G1JointIndex.WaistPitch: (-np.pi/6, np.pi/6)            # ±30度
        }
        if joint_index in joint_limits:
            min_angle, max_angle = joint_limits[joint_index]
            limited_angle = np.clip(angle, min_angle, max_angle)
            if limited_angle != angle:
                print(f"关节 {joint_index} 角度 {angle:.3f} 超出限制，已限制为 {limited_angle:.3f}")
            return limited_angle
        return angle


    def _InitStage(self):
        """初始化阶段：将机器人移动到零姿态"""
        if self.time_ < self.stage_duration_:
            # 平滑过渡到零姿态
            ratio = np.clip(self.time_ / self.stage_duration_, 0.0, 1.0)
            self.low_cmd.mode_pr = ControlMode.PR
            self.low_cmd.mode_machine = self.mode_machine_
            # 设置所有关节
            for i in range(G1_NUM_MOTOR):
                self.low_cmd.motor_cmd[i].mode = 1  # 启用电机
                self.low_cmd.motor_cmd[i].tau = 0.0  # 力矩设为0
                self.low_cmd.motor_cmd[i].dq = 0.0   # 速度设为0
                # 平滑过渡到目标位置
                if self.low_state:
                    current_pos = self.low_state.motor_state[i].q
                    target_pos = 0.0  # 零姿态
                    self.low_cmd.motor_cmd[i].q = (1.0 - ratio) * current_pos + ratio * target_pos
                self.low_cmd.motor_cmd[i].kp = Kp[i]
                self.low_cmd.motor_cmd[i].kd = Kd[i]
            # 打印进度
            if int(self.time_ * 10) % 10 == 0:  # 每秒打印一次
                progress = int((self.time_ / self.stage_duration_) * 100)
                print(f"初始化进度: {progress}%")
        else:
            # 初始化完成，切换到下一阶段
            print("初始化完成！开始抬起双臂...")
            self.current_stage_ = ControlStage.ARMS_UP
            self.time_ = 0.0  # 重置时间

    def _ArmsUpStage(self):
        """双臂抬起阶段"""
        if self.time_ < self.stage_duration_:
            ratio = np.clip(self.time_ / self.stage_duration_, 0.0, 1.0)
            self.low_cmd.mode_pr = ControlMode.PR
            self.low_cmd.mode_machine = self.mode_machine_
            # 首先保持其他关节在零位置
            for i in range(G1_NUM_MOTOR):
                self.low_cmd.motor_cmd[i].mode = 1
                self.low_cmd.motor_cmd[i].tau = 0.0
                self.low_cmd.motor_cmd[i].dq = 0.0
                self.low_cmd.motor_cmd[i].q = 0.0
                self.low_cmd.motor_cmd[i].kp = Kp[i]
                self.low_cmd.motor_cmd[i].kd = Kd[i]
            # 左臂抬起动作
            # 左肩俯仰: 向上抬起 (负值)
            left_shoulder_pitch_target = -np.pi / 4  # -45度
            # 左肘关节: 弯曲
            left_elbow_target = np.pi / 2  # 90度
            # 右臂抬起动作 (镜像)
            # 右肩俯仰: 向上抬起 (正值)
            right_shoulder_pitch_target = np.pi / 4   # 45度
            # 右肘关节: 弯曲
            right_elbow_target = -np.pi / 2  # -90度
            # 设置左臂
            self.low_cmd.motor_cmd[G1JointIndex.LeftShoulderPitch].q = ratio * left_shoulder_pitch_target
            self.low_cmd.motor_cmd[G1JointIndex.LeftElbow].q = ratio * left_elbow_target
            # 设置右臂
            self.low_cmd.motor_cmd[G1JointIndex.RightShoulderPitch].q = ratio * right_shoulder_pitch_target
            self.low_cmd.motor_cmd[G1JointIndex.RightElbow].q = ratio * right_elbow_target
            # 打印进度
            if int(self.time_ * 10) % 10 == 0:  # 每秒打印一次
                progress = int((self.time_ / self.stage_duration_) * 100)
                print(f"双臂抬起进度: {progress}%")
        else:
            # 双臂抬起完成，切换到保持阶段
            print("双臂抬起完成！保持姿态...")
            self.current_stage_ = ControlStage.HOLD
            self.time_ = 0.0


    def _HoldStage(self):
        """保持姿态阶段"""
        # 保持双臂抬起姿态
        self.low_cmd.mode_pr = ControlMode.PR
        self.low_cmd.mode_machine = self.mode_machine_
        # 设置所有关节保持当前位置
        for i in range(G1_NUM_MOTOR):
            self.low_cmd.motor_cmd[i].mode = 1
            self.low_cmd.motor_cmd[i].tau = 0.0
            self.low_cmd.motor_cmd[i].dq = 0.0
            self.low_cmd.motor_cmd[i].kp = Kp[i]
            self.low_cmd.motor_cmd[i].kd = Kd[i]
        # 保持双臂抬起姿态
        self.low_cmd.motor_cmd[G1JointIndex.LeftShoulderPitch].q = -np.pi / 4
        self.low_cmd.motor_cmd[G1JointIndex.LeftElbow].q = np.pi / 2
        self.low_cmd.motor_cmd[G1JointIndex.RightShoulderPitch].q = np.pi / 4
        self.low_cmd.motor_cmd[G1JointIndex.RightElbow].q = -np.pi / 2
        # 定期打印状态
        if int(self.time_ * 10) % 50 == 0:  # 每5秒打印一次
            print("保持双臂抬起姿态...")


def demo_angle_control():
    """角度控制演示"""
    print("=" * 50)
    print("G1机器人角度控制演示")
    print("=" * 50)
    print("\n⚠️  警告: 请确保机器人周围没有障碍物！")
    input("按Enter键继续...")
    # 初始化通信 - 正确解析网络接口参数
    # 只检查最后一个参数是否为网络接口（如果它不是已知动作）
    network_interface = None
    if len(sys.argv) > 1:
        last_arg = sys.argv[-1]  # 最后一个参数
        known_actions = ['auto', 'wave', 'wave_left', 'stretch', 'relax', 'arms_horizontal']

        # 如果最后一个参数不是已知动作，且不以--开头，则认为是网络接口
        if (last_arg not in known_actions and
            not last_arg.startswith('--') and
            '--angle-control' in sys.argv):
            network_interface = last_arg
    if network_interface:
        ChannelFactoryInitialize(0, network_interface)
    else:
        ChannelFactoryInitialize(0)
    # 创建控制器
    controller = G1SimpleController()
    controller.Init()
    controller.Start()
    print("\n控制程序正在运行...")

    
    # 检查命令行参数，直接执行指定动作
    if len(sys.argv) > 2:
        action = sys.argv[2].lower()
        if action == "auto":
            print("执行自动控制序列...")
            controller.EnableManualControl(False)
            time.sleep(10)
        elif action == "wave":
            print("设置挥手姿态...")
            target_angles = {
                # 右手挥手：向上举起并弯曲肘部
                'right_shoulder_pitch': -np.pi/4,    # 右肩向上抬: -45度
                'right_elbow': np.pi/3,              # 右肘弯曲: 60度
                # 左手自然下垂
                'left_shoulder_pitch': 0.0,          # 左肩保持水平
                'left_elbow': 0.0                   # 左肘自然伸直
            }
            controller.SetJointAnglesSmooth(target_angles, duration=2.0)
            print("挥手姿态设置完成")
        elif action == "wave_left":
            print("设置左手挥手姿态...")
            target_angles = {
                # 左手挥手：向上举起并弯曲肘部
                'left_shoulder_pitch': np.pi/4,      # 左肩向上抬: 45度
                'left_elbow': -np.pi/3,             # 左肘弯曲: -60度
                # 右手自然下垂
                'right_shoulder_pitch': 0.0,        # 右肩保持水平
                'right_elbow': 0.0                 # 右肘自然伸直
            }
            controller.SetJointAnglesSmooth(target_angles, duration=2.0)
            print("左手挥手姿态设置完成")
        elif action == "stretch":
            print("设置双臂水平伸展...")
            target_angles = {
                'left_shoulder_pitch': 0.0,
                'left_elbow': np.pi/2,
                'right_shoulder_pitch': 0.0,
                'right_elbow': -np.pi/2
            }
            controller.SetJointAnglesSmooth(target_angles, duration=2.0)
            print("双臂水平伸展设置完成")
        elif action == "relax":
            print("设置双臂自然下垂...")
            target_angles = {joint: 0.0 for joint in [
                'left_shoulder_pitch', 'left_shoulder_roll', 'left_shoulder_yaw', 'left_elbow',
                'right_shoulder_pitch', 'right_shoulder_roll', 'right_shoulder_yaw', 'right_elbow'
            ]}
            controller.SetJointAnglesSmooth(target_angles, duration=2.0)
            print("双臂自然下垂设置完成")
        elif action == "arms_horizontal":
            print("设置双臂水平抬起姿态...")
            # 使用您提供的具体角度值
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
            print("双臂水平抬起姿态设置完成")
            print("机器人将一直保持这个姿势...")
        else:
            print("无效的动作参数，可用动作:")
            print("  auto           - 自动控制序列")
            print("  wave           - 右手挥手姿态")
            print("  wave_left      - 左手挥手姿态")
            print("  stretch        - 双臂水平伸展")
            print("  relax          - 双臂自然下垂")
            print("  arms_horizontal- 双臂水平抬起(您的自定义姿势)")
            return
    else:
        # 如果没有指定动作，显示使用说明
        print("\n使用方法:")
        print("python g1_simple_control.py --angle-control <动作>")
        print("\n可用动作:")
        print("  auto            - 执行自动控制序列 (初始化→双臂抬起→保持)")
        print("  wave            - 右手挥手姿态")
        print("  wave_left       - 左手挥手姿态")
        print("  stretch         - 双臂水平伸展")
        print("  relax           - 双臂自然下垂")
        print("  arms_horizontal - 双臂水平抬起(您的自定义姿势)")
        print("\n示例:")
        print("  python g1_simple_control.py --angle-control wave")
        print("  python g1_simple_control.py --angle-control arms_horizontal")
        print("  python g1_simple_control.py --angle-control auto")
        return
    # 保持运行，显示状态
    try:
        print("\n机器人正在执行动作...")
        print("按Ctrl+C停止")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n程序已停止")



def main():
    """主函数"""
    demo_angle_control()

    
if __name__ == '__main__':
    main()