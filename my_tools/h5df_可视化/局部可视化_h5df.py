import h5py
import matplotlib.pyplot as plt
file = '/media/lxx/Elements/project/DreamVLA/datasets/libero_object_no_noops/episodes/000000/steps/0000/data.h5'
# file = '/media/lxx/Elements/project/DreamVLA/datasets/libero_object_no_noops/episodes/000000/step_info.h5'
# file = /media/lxx/Elements/project/DreamVLA/datasets/libero_object_no_noops/episodes_info.h5
f = h5py.File(file, 'r')      # 只读模式
# print(list(f['data/demo_0/obs/'].keys()))        # 快速看有哪些 dataset
# idx = 137


action = f['action']   
episode_length = f['episode_length'][()]
language_instruction = f['language_instruction'][()].decode('utf-8') 
gripper_position = f['observation/gripper_position']
gripper_state = f['observation/gripper_state'][()]
proprio = f['observation/proprio']
tcp_pose = f['observation/tcp_pose']
dataset_name = f['dataset_name'][()].decode('utf-8') 


# # list 保留两位小数
print('action =', [round(x, 2) for x in action])  
print('episode_length =',episode_length)     
print('language_instruction =', language_instruction)     
print('gripper_position =', [round(x, 2) for x in gripper_position])     
print('gripper_state =', gripper_state)    
print('proprio =', [round(x, 2) for x in proprio])    
print('tcp_pose =', [round(x, 2) for x in tcp_pose])    
print('dataset_name =', dataset_name)  

"""
action = [0.15, -0.02, -0.0, 0.0, 0.02, -0.04, -1.0]
episode_length = 139
language_instruction = pick up the cream cheese and place it in the basket
gripper_position = [0.04, -0.04]
gripper_state = -1.0
proprio = [0.0, -0.15, 0.04, -2.43, 0.01, 2.23, 0.79]
tcp_pose = [-0.14, 0.02, 0.26, 3.14, 0.05, -0.08]
"""