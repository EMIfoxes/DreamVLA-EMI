"""
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29500
export RANK=0
export WORLD_SIZE=1   
"""
import os
os.environ["QT_QPA_PLATFORM"] = "offscreen" # #  Qt 使用“offscreen”插件，不依赖 X11，不会弹窗，也不会崩溃。
import random
import numpy as np
import torch    
import wandb
import clip
from torch.nn.parallel import DistributedDataParallel as DDP
from utils.distributed_utils import init_distributed_device, world_info_from_env
from utils.eval_utils_flexiv import eval_one_epoch_flexiv_ddp , ModelWrapper ,evaluate_policy_ddp
from torch.distributed.elastic.multiprocessing.errors import record
from utils.arguments_utils import get_parser
from utils.train_utils import get_cast_dtype
from pdb import set_trace
from models.dreamvla_model import DreamVLA
import flexivrdk
import time 
from camera import RealSenseCamera
from scipy.spatial.transform import Rotation as R

def quat2euler_ZYX_scipy(qxyzw, degree=False):
    """
    四元数 (x,y,z,w) -> ZYX 欧拉角 先绕Z轴旋转,再绕Y轴旋转,最后绕X轴旋转
    旋转顺序:Z-Y-X(extrinsic / 固定轴旋转）
    默认返回弧度:degree=True 则返回度
    """
    x, y, z, w = qxyzw          
    rot = R.from_quat([x, y, z, w])  # scipy 用 (x,y,z,w)
    rx,ry,rz = rot.as_euler('ZYX', degrees=degree) # ‘zyx’ 内旋 ‘ZYX’ 外旋
    return rx,ry,rz


def random_seed(seed=42, rank=0):
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)


def robot_move(robot, coord_x,coord_y,coord_z, r_x, r_y, r_z):
    robot.ExecutePrimitive("MoveL",{"target": flexivrdk.Coord([coord_x, coord_y, coord_z], [r_x, r_y, r_z], ["WORLD", "WORLD_ORIGIN"]),"vel": 0.1,"zoneRadius": "Z50",})
    while not robot.primitive_states()["reachedTarget"]:
        time.sleep(0.01)


def control_grasp(gripper,Width):
    gripper.Move(Width, 0.1, 45)
    while gripper.states().is_moving:
        time.sleep(0.01)


@record
def main():
    parser = get_parser(is_eval=True)
    args = parser.parse_args()
    args.local_rank, args.rank, args.world_size = world_info_from_env()
    device_id = init_distributed_device(args)
    print("device_id: ", device_id)
    random_seed(args.seed)

    # 实例化模型 model
    model = DreamVLA(
        finetune_type=args.finetune_type,
        clip_device=device_id,
        vit_checkpoint_path=args.vit_checkpoint_path,
        sequence_length=args.sequence_length,
        num_resampler_query=args.num_resampler_query,
        num_obs_token_per_image=args.num_obs_token_per_image,
        calvin_input_image_size=args.calvin_input_image_size,
        patch_size=args.patch_size,
        action_pred_steps=args.action_pred_steps,
        obs_pred=args.obs_pred,
        atten_only_obs=args.atten_only_obs,
        attn_robot_proprio_state=args.attn_robot_proprio_state,
        atten_goal=args.atten_goal,
        atten_goal_state=args.atten_goal_state,
        mask_l_obs_ratio=args.mask_l_obs_ratio,
        transformer_layers=args.transformer_layers,
        hidden_dim=args.hidden_dim,
        transformer_heads=args.transformer_heads,
        phase=args.phase,
        gripper_width=args.gripper_width,

        depth_pred=args.depth_pred,
        trajectory_pred = args.trajectory_pred,
        pred_num=args.pred_num,
        use_trajectory_query = args.use_trajectory_query,
        track_label_patch_size=args.track_label_patch_size,
        use_dinosiglip = args.use_dinosiglip,
        use_dit_head = args.use_dit_head,
        
        dino_feat_pred=args.dino_feat_pred,
        sam_feat_pred=args.sam_feat_pred,
        no_pred_gripper_traj= args.no_pred_gripper_traj,
        no_unshuffle=args.no_unshuffle,
        use_gpt2_pretrained = args.use_gpt2_pretrained,
        share_query=args.share_query,
        attn_implementation= args.attn_implementation,
        use_fm=args.use_fm
        )

    random_seed(args.seed, args.rank)
    print(f"Start running training on rank {args.rank}.")

    device_id = args.rank % torch.cuda.device_count()
    if args.precision == "bf16" or args.precision == "amp_bfloat16" or args.precision == "amp_bf16":
        model = model.bfloat16()
    elif args.precision == "fp16":
        model = model.half()
    elif args.precision == "fp32":
        model = model.float()
        if 'vision_encoder' in args.bf16_module:
            model.vision_encoder.bfloat16()
        if "causal_transformer" in args.bf16_module:
            model.transformer_backbone.bfloat16()
        if "image_decoder" in args.bf16_module:
            model.image_decoder.bfloat16()
            model.image_decoder_obs_pred_projector.bfloat16()
    model.clip_model.requires_grad_(False)
    model.vision_encoder.requires_grad_(False)
    model = model.to(device_id)
    model._init_model_type()
    ddp_model = DDP(model, device_ids=[device_id], find_unused_parameters=True)

    # 加载权重
    if args.resume_from_checkpoint is not None:
        if args.rank == 0:
            print(f"Loading checkpoint from {args.resume_from_checkpoint}")
        checkpoint = torch.load(args.resume_from_checkpoint, map_location="cpu")
        ddp_model.load_state_dict(checkpoint["model_state_dict"], False)
    ddp_model.eval()
    cast_dtype = get_cast_dtype(args.precision)
    hist_len = args.sequence_length

    wrapped_model = ModelWrapper(
                        ddp_model, 
                        clip, 
                        model.image_processor, 
                        cast_dtype, 
                        history_len=hist_len, 
                        use_ensembling=args.eval_libero_ensembling,
                        ensembling_temp=args.ensembling_temp,
                        libero_eval_max_steps=args.libero_eval_max_steps,
                        action_pred_steps = args.action_pred_steps,
                        gripper_width=args.gripper_width)

    # 启动机械臂与摄像头
    mode = flexivrdk.Mode
    robot = flexivrdk.Robot("Rizon4-062160")
    gripper = flexivrdk.Gripper(robot)
    gripper.Enable("GripperDahuanModbus")
    robot.SwitchMode(mode.NRT_PRIMITIVE_EXECUTION)
    if robot.fault():
        if not robot.ClearFault():
            raise ValueError("Clear fault failed, exit")
    robot.Enable()
    while not robot.operational():
        time.sleep(1)

    cam_hand = RealSenseCamera(device_id='129122070188', width=640, height=480, fps=30)
    cam_top = RealSenseCamera(device_id='023422071967', width=640, height=480, fps=30)
    cam_hand.connect()
    cam_top.connect()

    # 获取环境信息
    obs = {
        '/top_image': [],       # top相机图像
        '/hand_image':[],       # hand相机图像
        '/gripper_position':[], # 夹爪距离
        '/gripper_state':[],    # 夹爪闭合状态
        '/proprio':[],          # 7轴关节角度
        '/tcp_pose':[],         # 末端位姿
        }

    obs['/top_image'] = cam_top.get_image() 
    obs['/hand_image'] = cam_hand.get_image() 

    obs['/gripper_position'] = [gripper.states().width,gripper.states().width]
    obs['/gripper_state'] = (1 if gripper.states().width > 0.5 else -1) # 1是夹爪打开，-1是关闭
    obs['/proprio'] = robot.states().q
          
    px,py,pz,w,rx,ry,rz = robot.states().tcp_pose 
    Erx,Ery,Erz = quat2euler_ZYX_scipy([rx,ry,rz,w],degree=True) # 四元数转欧拉角zyx 内旋(intrinsic rotations)
    obs['/tcp_pose'] = [px,py,pz,Erx,Ery,Erz]

    # 模型推理得到动作
    goal = 'pick_cube'
    steps = 0
    while True:

        action = wrapped_model.step(obs, goal, steps)  # goal

        # 机械臂执行动作
        robot_move(robot, action[0],action[1],action[2],action[3],action[4],action[5])
        control_grasp(gripper, action[6])


        # 跟新环境信息
        obs['/top_image'] = cam_top.get_image() 
        obs['/hand_image'] = cam_hand.get_image() 
        obs['/gripper_position'] = gripper.states().width
        obs['/gripper_state'] = (1 if gripper.states().width > 0.5 else -1) # 1是夹爪打开，-1是关闭
        obs['/proprio'] = robot.states().q
                
        px,py,pz,w,rx,ry,rz = robot.states().tcp_pose 
        Erx,Ery,Erz = quat2euler_ZYX_scipy([rx,ry,rz,w],degree=True) # 四元数转欧拉角zyx 内旋(intrinsic rotations)
        obs['/tcp_pose'] = ([px,py,pz,Erx,Ery,Erz])

        steps += 1


if __name__ == "__main__":
    os.environ["NCCL_BLOCKING_WAIT"] = "0"
    main()