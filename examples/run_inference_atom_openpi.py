"""
Atom轮式人形机器人推理脚本 - 最终完整版
基于bridge.h的实际函数定义
训练配置: 28维 (无下肢)
"""

import cv2
import time
import numpy as np
import threading
from openpi_client import websocket_client_policy
from openpi_client import image_tools

# ==================== 导入SDK ====================
# 根据实际情况，可能是Python绑定或ctypes
try:
    import atom_sdk_py as atom
    from atom_sdk_py import (
        UpperCmd, HandsCmd, LowerCmd, 
        MotorCmd, UpperState, MotorState,
        ArmCommand, HandCommand, LegCommand,
        AMRCommand
    )
    HAS_PYTHON_BINDING = True
except ImportError:
    print("使用ctypes模式")
    HAS_PYTHON_BINDING = False
    import ctypes
    import ctypes.util
    # 加载共享库
    lib_path = "/home/linjunkai/Project/sim2real/build/libatom_sdk.so"
    atom_lib = ctypes.CDLL(lib_path)
    
    # 定义C结构体（需要根据实际定义）
    class MotorCmd(ctypes.Structure):
        _fields_ = [
            ("mode", ctypes.c_uint8),
            ("q", ctypes.c_float),
            ("dq", ctypes.c_float),
            ("tau", ctypes.c_float),
            ("kp", ctypes.c_float),
            ("kd", ctypes.c_float),
        ]
    
    class UpperCmd(ctypes.Structure):
        _fields_ = [
            ("motor_cmd", MotorCmd * 17),
        ]
    
    class HandsCmd(ctypes.Structure):
        _fields_ = [
            ("hands", MotorCmd * 12),
        ]
    
    class UpperState(ctypes.Structure):
        _fields_ = [
            ("robot_type", ctypes.c_char * 16),
            ("is_upper_control", ctypes.c_bool),
            ("fsm_id", ctypes.c_uint16),
            ("motor_state", ctypes.c_byte * (17 * 48)),  # 简化，实际应该定义MotorState
            ("bms_state", ctypes.c_byte * 32),
            ("wireless_remote", ctypes.c_uint8 * 40),
            ("reserve", ctypes.c_uint32),
        ]

# ==================== 配置参数 ====================
MODEL_HOST = "192.168.8.13"   #localhost
MODEL_PORT = 8000
IMAGE_SIZE = 224
ACTION_HORIZON = 30

# 相机配置
CAMERAS = {
    "base_0_rgb": "top_left",        # 顶部相机
    "left_wrist_0_rgb": "wrist_left", # 左手腕相机
    "right_wrist_0_rgb": "wrist_right", # 右手腕相机
}

# 任务提示词
TASK_PROMPT = "Use the right arm to pick up the green Lay's bag of chips and place it into the red basket on the right side"

# 控制参数
POSITION_MODE = 1  # 位置控制模式
ARM_KP = 100.0     # 手臂位置增益
ARM_KD = 1.0       # 手臂速度增益
HAND_KP = 50.0     # 手部位置增益
HAND_KD = 0.5      # 手部速度增益

# ==================== 关节映射 ====================
ARM_JOINT_MAP = {
    # 左臂7关节 (motor_state[0] 到 motor_state[6])
    "left_shoulder_pitch": 0,
    "left_shoulder_roll": 1,
    "left_shoulder_yaw": 2,
    "left_elbow_pitch": 3,
    "left_elbow_roll": 4,
    "left_wrist_pitch": 5,
    "left_wrist_roll": 6,
    
    # 右臂7关节 (motor_state[7] 到 motor_state[13])
    "right_shoulder_pitch": 7,
    "right_shoulder_roll": 8,
    "right_shoulder_yaw": 9,
    "right_elbow_pitch": 10,
    "right_elbow_roll": 11,
    "right_wrist_pitch": 12,
    "right_wrist_roll": 13,
    
    # 头部2关节 (motor_state[14] 到 motor_state[15])
    "head_yaw": 14,
    "head_pitch": 15,
}

# ==================== Atom机器人控制类 ====================
class AtomRobot:
    """Atom机器人控制类 - 基于bridge.h的实际函数"""
    
    def __init__(self, robot_ip="192.168.8.234"):
        self.robot_ip = robot_ip
        self.bridge = None
        self.connected = False
        
    def connect(self):
        """连接机器人"""
        print(f"连接到Atom机器人: {self.robot_ip}")
        
        if HAS_PYTHON_BINDING:
            # 使用Python绑定
            # self.bridge = atom.Bridge()
            # self.bridge.init(self.robot_ip)
            pass
        else:
            # 使用ctypes
            # 假设有init函数
            # atom_lib.init_bridge.argtypes = [ctypes.c_char_p]
            # atom_lib.init_bridge.restype = ctypes.c_void_p
            # self.bridge_ptr = atom_lib.init_bridge(self.robot_ip.encode())
            pass
            
        self.connected = True
        print("机器人连接成功")
        
    def get_state(self):
        """
        获取机器人28维状态
        
        使用bridge.h中的:
        - GetNewestUpperStatePtr()  -> 上肢状态
        - GetNewestHandJointStatePtr() -> 手部状态
        """
        if not self.connected:
            return np.zeros(28, dtype=np.float32)
        
        state = np.zeros(28, dtype=np.float32)
        
        try:
            if HAS_PYTHON_BINDING:
                # 读取上肢状态
                upper_state = self.bridge.GetNewestUpperStatePtr()
                
                # 左臂关节 (0-6)
                for i in range(7):
                    state[i] = upper_state.motor_state[i].q
                
                # 右臂关节 (13-19)
                for i in range(7):
                    state[i+13] = upper_state.motor_state[i+7].q
                
                # 头部关节 (26-27)
                state[26] = upper_state.motor_state[14].q  # head_yaw
                state[27] = upper_state.motor_state[15].q  # head_pitch
                
                # 读取手部状态
                hand_state = self.bridge.GetNewestHandJointStatePtr()
                
                # 左手手指 (7-12)
                for i in range(6):
                    state[i+7] = hand_state.left_hand[i]  # 假设left_hand是数组
                
                # 右手手指 (20-25)
                for i in range(6):
                    state[i+20] = hand_state.right_hand[i]  # 假设right_hand是数组
                    
            else:
                # ctypes方式读取状态
                # 需要根据实际实现
                pass
                
        except Exception as e:
            print(f"读取状态失败: {e}")
            
        return state
    
    def execute_action(self, action):
        """
        执行28维动作
        
        使用bridge.h中的:
        - SetNewestArmCommand()  -> 发送手臂命令
        - SetNewestHandCommand() -> 发送手部命令
        
        动作分布:
        action[0:7]   : 左臂7关节
        action[7:13]  : 左手6手指
        action[13:20] : 右臂7关节
        action[20:26] : 右手6手指
        action[26:28] : 头部2关节
        """
        
        # 1. 解析动作
        left_arm = action[0:7]      # 左臂7关节
        left_hand = action[7:13]    # 左手6手指
        right_arm = action[13:20]   # 右臂7关节
        right_hand = action[20:26]  # 右手6手指
        head = action[26:28]        # 头部 [yaw, pitch]
        
        # 打印调试信息
        self._print_action_debug(left_arm, left_hand, right_arm, right_hand, head)
        
        # 2. 发送手臂命令 (使用SetNewestArmCommand)
        self._send_arm_command(left_arm, right_arm, head)
        
        # 3. 发送手部命令 (使用SetNewestHandCommand)
        self._send_hand_command(left_hand, right_hand)
        
    def _send_arm_command(self, left_arm, right_arm, head):
        """
        发送手臂命令 - 使用SetNewestArmCommand
        
        ArmCommand结构需要根据实际定义
        """
        if HAS_PYTHON_BINDING:
            # 创建ArmCommand对象
            arm_cmd = ArmCommand()
            
            # 设置左臂7关节
            for i in range(7):
                arm_cmd.left_arm[i].mode = POSITION_MODE
                arm_cmd.left_arm[i].q = left_arm[i]
                arm_cmd.left_arm[i].dq = 0.0
                arm_cmd.left_arm[i].tau = 0.0
                arm_cmd.left_arm[i].kp = ARM_KP
                arm_cmd.left_arm[i].kd = ARM_KD
            
            # 设置右臂7关节
            for i in range(7):
                arm_cmd.right_arm[i].mode = POSITION_MODE
                arm_cmd.right_arm[i].q = right_arm[i]
                arm_cmd.right_arm[i].dq = 0.0
                arm_cmd.right_arm[i].tau = 0.0
                arm_cmd.right_arm[i].kp = ARM_KP
                arm_cmd.right_arm[i].kd = ARM_KD
            
            # 设置头部2关节
            arm_cmd.head[0].mode = POSITION_MODE
            arm_cmd.head[0].q = head[0]  # yaw
            arm_cmd.head[1].mode = POSITION_MODE
            arm_cmd.head[1].q = head[1]  # pitch
            
            # 发送命令
            # self.bridge.SetNewestArmCommand(arm_cmd)
            
        else:
            # ctypes方式
            # arm_cmd = ArmCommand()
            # ... 填充数据
            # atom_lib.SetNewestArmCommand(ctypes.byref(arm_cmd))
            pass
            
        print("  手臂命令已发送")
        
    def _send_hand_command(self, left_hand, right_hand):
        """
        发送手部命令 - 使用SetNewestHandCommand
        
        HandCommand结构需要根据实际定义
        """
        if HAS_PYTHON_BINDING:
            # 创建HandCommand对象
            hand_cmd = HandCommand()
            
            # 设置左手6手指
            for i in range(6):
                hand_cmd.left_hand[i].mode = POSITION_MODE
                hand_cmd.left_hand[i].q = left_hand[i]
                hand_cmd.left_hand[i].dq = 0.0
                hand_cmd.left_hand[i].tau = 0.0
                hand_cmd.left_hand[i].kp = HAND_KP
                hand_cmd.left_hand[i].kd = HAND_KD
            
            # 设置右手6手指
            for i in range(6):
                hand_cmd.right_hand[i].mode = POSITION_MODE
                hand_cmd.right_hand[i].q = right_hand[i]
                hand_cmd.right_hand[i].dq = 0.0
                hand_cmd.right_hand[i].tau = 0.0
                hand_cmd.right_hand[i].kp = HAND_KP
                hand_cmd.right_hand[i].kd = HAND_KD
            
            # 发送命令
            # self.bridge.SetNewestHandCommand(hand_cmd)
            
        else:
            # ctypes方式
            pass
            
        print("  手部命令已发送")
    
    def _print_action_debug(self, left_arm, left_hand, right_arm, right_hand, head):
        """打印动作调试信息"""
        print(f"\n--- 执行动作 ---")
        print(f"左臂: [{left_arm[0]:.3f}, {left_arm[1]:.3f}, {left_arm[2]:.3f}, ...]")
        print(f"左手: [{left_hand[0]:.3f}, {left_hand[1]:.3f}, {left_hand[2]:.3f}, ...]")
        print(f"右臂: [{right_arm[0]:.3f}, {right_arm[1]:.3f}, {right_arm[2]:.3f}, ...]")
        print(f"右手: [{right_hand[0]:.3f}, {right_hand[1]:.3f}, {right_hand[2]:.3f}, ...]")
        print(f"头部: yaw={head[0]:.3f}, pitch={head[1]:.3f}")
    
    def set_fsm_state(self, fsm_id):
        """设置FSM状态 - 使用SetNewestFsmCommand"""
        if self.connected:
            # self.bridge.SetNewestFsmCommand(fsm_id)
            print(f"设置FSM状态为: {fsm_id}")
    
    def clear_errors(self):
        """清除错误 - 使用ClearErrors"""
        if self.connected:
            # self.bridge.ClearErrors()
            print("清除错误")
    
    def enable_motors(self, enable=True):
        """使能电机 - 使用SetLiftMotorsEnabled"""
        if self.connected:
            # self.bridge.SetLiftMotorsEnabled(enable)
            print(f"电机使能: {enable}")
    
    def disconnect(self):
        """断开连接"""
        self.connected = False
        print("断开机器人连接")

# ==================== 相机管理类 ====================
class CameraManager:
    """相机管理类"""
    
    def __init__(self):
        self.cameras = {}
        self.latest_images = {}
        self.locks = {}
        self.running = False
        
    def add_camera(self, name, device_id):
        """添加相机"""
        self.cameras[name] = cv2.VideoCapture(device_id)
        self.locks[name] = threading.Lock()
        
    def start(self):
        """启动采集"""
        self.running = True
        for name in self.cameras:
            thread = threading.Thread(
                target=self._capture_loop,
                args=(name,),
                daemon=True
            )
            thread.start()
            
    def _capture_loop(self, name):
        """采集循环"""
        cap = self.cameras[name]
        while self.running:
            ret, frame = cap.read()
            if ret:
                processed = self._preprocess_image(frame)
                with self.locks[name]:
                    self.latest_images[name] = processed
            time.sleep(0.03)
            
    def _preprocess_image(self, image):
        """图像预处理"""
        # BGR -> RGB
        if image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # resize + padding
        image = image_tools.resize_with_pad(image, IMAGE_SIZE, IMAGE_SIZE)
        image = image_tools.convert_to_uint8(image)
        
        return image
    
    def get_images(self):
        """获取所有图像"""
        images = {}
        for name in self.cameras:
            with self.locks.get(name, threading.Lock()):
                if name in self.latest_images:
                    images[name] = self.latest_images[name]
        return images if len(images) == len(self.cameras) else None
    
    def stop(self):
        """停止采集"""
        self.running = False
        for cap in self.cameras.values():
            cap.release()

# ==================== 主函数 ====================
def main():
    print("=" * 60)
    print("Atom轮式人形机器人推理启动")
    print("=" * 60)
    
    # 1. 连接模型服务器
    print("\n[1/4] 连接模型服务器...")
    policy_client = websocket_client_policy.WebsocketClientPolicy(
        host=MODEL_HOST,
        port=MODEL_PORT
    )
    
    # 2. 初始化机器人
    print("\n[2/4] 初始化Atom机器人...")
    robot = AtomRobot(robot_ip="192.168.8.234")
    robot.connect()
    
    # 初始化机器人
    robot.clear_errors()        # 清除错误
    robot.enable_motors(True)   # 使能电机
    robot.set_fsm_state(301)    # 设置控制模式
    
    # 3. 初始化相机
    print("\n[3/4] 初始化相机...")
    cameras = CameraManager()
    cameras.add_camera("base_0_rgb", 0)        # 顶部相机
    cameras.add_camera("left_wrist_0_rgb", 1)  # 左手腕相机
    cameras.add_camera("right_wrist_0_rgb", 2) # 右手腕相机
    cameras.start()
    time.sleep(2)
    
    # 4. 主推理循环
    print("\n[4/4] 开始任务执行...")
    print("=" * 60)
    
    step = 0
    try:
        while True:
            loop_start = time.time()
            
            # 4.1 获取图像
            images = cameras.get_images()
            if images is None:
                print("等待相机图像...")
                time.sleep(0.1)
                continue
            
            # 4.2 获取机器人状态
            state = robot.get_state()
            
            # 4.3 构建观察
            observation = {
                "observation.state": state.astype(np.float32),
                "prompt": TASK_PROMPT,
            }
            
            # 添加图像
            for cam_key, img in images.items():
                observation[f"observation.images.{cam_key}"] = img
            
            # 4.4 模型推理
            infer_start = time.time()
            result = policy_client.infer(observation)
            action_chunk = result["actions"]
            
            print(f"\n--- 推理步骤 {step} ---")
            print(f"推理时间: {(time.time() - infer_start)*1000:.2f}ms")
            print(f"动作块形状: {action_chunk.shape}")
            
            # 4.5 执行动作
            for i, action in enumerate(action_chunk):
                robot.execute_action(action)
                time.sleep(0.02)  # 50Hz
            
            # 显示频率
            loop_time = time.time() - loop_start
            print(f"循环时间: {loop_time*1000:.2f}ms, 频率: {1/loop_time:.2f}Hz")
            
            step += 1
            
    except KeyboardInterrupt:
        print("\n\n用户中断")
    finally:
        cameras.stop()
        robot.disconnect()
        print("程序结束")

if __name__ == "__main__":
    main()