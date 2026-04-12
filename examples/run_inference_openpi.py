from openpi_client import image_tools
from openpi_client import websocket_client_policy
import torch
import numpy as np
# from policy import ACTPolicy, CNNMLPPolicy
import pickle
import agibot_gdk
import cv2
import  time
import threading
from robotclientserver import ZMQClientAgibot

LEFT_OPEN  = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
LEFT_CLOSE = [-0.2, 1.45, -0.75, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]

RIGHT_OPEN  = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
RIGHT_CLOSE = [0.2, -1.45, 0.75, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
#---------------camera  part----------
def cv_to_tensor(cv_img, size=224):
    """
    cv_img: BGR uint8
    return: torch.FloatTensor [3, H, W], RGB, [0,1]
    """
    cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    cv_img = cv2.resize(cv_img, (size, size))

    img = torch.from_numpy(cv_img).permute(2, 0, 1).float() / 255.0
    return img

def agibot_image_to_cv(image):
    if image is None:
        return None

    if image.encoding == agibot_gdk.Encoding.JPEG:
        img_np = np.frombuffer(image.data, dtype=np.uint8)
        cv_img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
    elif image.encoding == agibot_gdk.Encoding.RGB8:
        cv_img = np.frombuffer(image.data, dtype=np.uint8).reshape(
            (image.height, image.width, 3)
        )
        cv_img = cv2.cvtColor(cv_img, cv2.COLOR_RGB2BGR)
    elif image.encoding == agibot_gdk.Encoding.BGR8:
        cv_img = np.frombuffer(image.data, dtype=np.uint8).reshape(
            (image.height, image.width, 3)
        )
    elif image.encoding == agibot_gdk.Encoding.MONO8:
        cv_img = np.frombuffer(image.data, dtype=np.uint8).reshape(
            (image.height, image.width)
        )
        cv_img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2BGR)
    else:
        print(f"[WARN] Unknown encoding: {image.encoding}")
        return None

    return cv_img
#kHandRight 
def cv_to_model_input(img):
    """
    HWC(BGR uint8)
        ↓
    (1,3,224,224) RGB uint8
    """

    # BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # resize
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)

    # HWC → CHW
    img = np.transpose(img, (2, 0, 1))

    # add batch dim
    img = img[None, ...]

    return img.astype(np.uint8)
class CameraWorker(threading.Thread):
    def __init__(self, camera, cam_type, name, fps=30):
        super().__init__(daemon=True)
        self.camera = camera
        self.cam_type = cam_type
        self.name = name
        self.period = 1.0 / fps

        self.latest_tensor = None
        self.latest_cv_img =None
        self.lock = threading.Lock()
        self.running = True

    def run(self):
        while self.running:
            img = self.camera.get_latest_image(self.cam_type, 1000)
            cv_img = agibot_image_to_cv(img)

            if cv_img is not None:
                tensor = cv_to_tensor(cv_img)
                with self.lock:
                    self.latest_tensor = tensor
                    self.latest_cv_img = cv_img  # 👈 保存 cv 格式

            time.sleep(self.period)

    def get_latest(self):
        with self.lock:
            return self.latest_tensor
    def get_latest_cv(self):
        with self.lock:
            return self.latest_cv_img

    def stop(self):
        self.running = False

class CameraManager:
    def __init__(self, camera):
        self.workers = {
            "head": CameraWorker(
                camera,
                agibot_gdk.CameraType.kHeadColor,
                "head"
            ),
            "left": CameraWorker(
                camera,
                agibot_gdk.CameraType.kHandLeftColor,
                "left"
            ),
            "right": CameraWorker(
                camera,
                agibot_gdk.CameraType.kHandRightColor,
                "right"
            ),
        }

    def start(self):
        for w in self.workers.values():
            w.start()

    def get_images(self):
        """
        return: torch.Tensor [1, 3, 3, 224, 224]
        """
        imgs = []
        for key in ["head", "left", "right"]:
            img = self.workers[key].get_latest()
            if img is None:
                return None
            imgs.append(img)

        return torch.stack(imgs, dim=0).unsqueeze(0)
    
    def get_cv_images(self):
        """
        return:
            dict {
                "head": np.ndarray(H, W, 3),
                "left": np.ndarray(H, W, 3),
                "right": np.ndarray(H, W, 3),
            }
        """
        imgs = {}
        for key in ["head", "left", "right"]:
            img = self.workers[key].get_latest_cv()
            if img is None:
                return None
            imgs[key] = img
        return imgs

    def stop(self):
        for w in self.workers.values():
            w.stop()
# Outside of episode loop, initialize the policy client.
# Point to the host and port of the policy server (localhost and 8000 are the defaults).
def gripper_binary(hand_vec, side="left"):
    """
    hand_vec : 长度10的手部向量
    return   : 0=握, 1=开  学反了好像 实际上是0是开 1是握
    """

    if side == "left":
        close_ref = np.array([-0.2, 1.45])
    else:
        close_ref = np.array([0.2, -1.45])

    open_ref = np.array([0.0, 0.0])

    cur = hand_vec[:2]

    ratio = np.abs(cur - open_ref) / np.abs(close_ref - open_ref)

    if np.mean(ratio) > 0.5:
        return 0   # 握   0是开对应夹爪
    else:
        return 1   # 开
if __name__ == "__main__":

    client = websocket_client_policy.WebsocketClientPolicy(host="localhost", port=8000)
    if agibot_gdk.gdk_init() != agibot_gdk.GDKRes.kSuccess:
        raise RuntimeError("GDK init failed")
    print("GDK init success")
    camera = agibot_gdk.Camera()
    time.sleep(3)
    # -------- Camera threads --------
    cam_manager = CameraManager(camera)
    cam_manager.start()
    robot_client = ZMQClientAgibot(port=6000, host="127.0.0.1")
    print("Robot client init success")
    # ------------------ 夹爪动作：闭合→等待→打开 ------------------
    print("Closing gripper...")
    # robot_client.command_gripper(left_pos=1.0, right_pos=1.0)
    arm_initial = [
        1.73, -1.15, -1.60, -1.80, -0.42, 0.0, 0.0,
        -1.73, -1.15, 1.60, -1.80, 0.42, 0.0, 0.0
    ]
    left_hand_initial=[-0.31, 0.91, -0.20, 0.0, 0.0, 0.0, 0.0, 0.01, -0.01, 0.0]
    right_hand_initial=[0.22, -1.45, 0.75, -0.01, 0.98, 0.98, 0.0, 0.98, 0.0, 0.98]
    robot_client.command_arm_and_hand(
                joint_state=arm_initial,
                left_hand=left_hand_initial,
                right_hand=right_hand_initial
            )  
    time.sleep(1.0)
    print("Opening gripper...")
    # robot_client.command_gripper(left_pos=0.0, right_pos=0.0)  # 0 是张开位置
    time.sleep(0.1)
    while True:
        # images = robot_client.get_camera_images()
        # head = images["top_head"]
        # left = images["hand_left"]
        # right = images["hand_right"]
        imgs = cam_manager.get_cv_images()
        if imgs is not None :
  
            head  = imgs["head"]
            left  = imgs["left"]
            right = imgs["right"] 
        # Inside the episode loop, construct the observation.
        # Resize images on the client side to minimize bandwidth / latency. Always return images in uint8 format.
        # We provide utilities for resizing images + uint8 conversion so you match the training routines.
        # The typical resize_size for pre-trained pi0 models is 224.
        # Note that the proprioceptive `state` can be passed unnormalized, normalization will be handled on the server side.
        # observation = {
        #     "observation/image": image_tools.convert_to_uint8(
        #         image_tools.resize_with_pad(img, 224, 224)
        #     ),
        #     "observation/wrist_image": image_tools.convert_to_uint8(
        #         image_tools.resize_with_pad(wrist_img, 224, 224)
        #     ),
        #     "observation/state": state,
        #     "prompt": task_instruction,
        # }
        joint_state = robot_client.get_joint_state()
        motor_pos = joint_state["motor_pos"]
        # ===== 左右臂 =====
        left_arm = motor_pos[8:15]
        right_arm = motor_pos[15:22]
        hand_state = robot_client.get_hand_state()
        left_hand  = hand_state[:10]   # 前10维
        right_hand = hand_state[10:]   # 后10维
        left_grip  = gripper_binary(left_hand, "left")#这是实际的情况 但训练反了！！！！！！
        right_grip = gripper_binary(right_hand, "right")
        state = np.concatenate([
            left_arm,
            left_grip,
            right_arm,
            right_grip,
        ]).astype(np.float32)

        observation = {
            "observation.images.top_head": image_tools.convert_to_uint8(
                image_tools.resize_with_pad(head, 224, 224)
            ),
            "observation.images.hand_left": image_tools.convert_to_uint8(
                image_tools.resize_with_pad(left, 224, 224)
            ),
            "observation.images.hand_left": image_tools.convert_to_uint8(
                image_tools.resize_with_pad(right, 224, 224)
            ),
            "observation.state": state,
            "prompt": "bin picking",
        }
        # Call the policy server with the current observation.
        # This returns an action chunk of shape (action_horizon, action_dim).
        # Note that you typically only need to call the policy every N steps and execute steps
        # from the predicted action chunk open-loop in the remaining steps.
        action_chunk = client.infer(observation)["actions"]

        # Execute the actions in the environment.
        for action in action_chunk:

            # ===== 1 取手臂控制 =====
            # ===== 左右臂 =====
            left_arm  = action[0:7]
            right_arm = action[8:15]

            arm = np.concatenate([left_arm, right_arm])  # 14维

            # ===== 2 取左右手控制值 =====
            left_val  = action[7]   # 第8维
            right_val = action[15]  # 第16维

            # ===== 3 左手判断 =====
            if left_val < 0.5:
                left_hand = LEFT_CLOSE
            else:
                left_hand = LEFT_OPEN

            # ===== 4 右手判断 =====
            if right_val < 0.5:
                right_hand = RIGHT_CLOSE
            else:
                right_hand = RIGHT_OPEN

            # ===== 5 发送控制 =====
            robot_client.command_arm_and_hand(
                joint_state=arm,
                left_hand=left_hand,
                right_hand=right_hand
            )
