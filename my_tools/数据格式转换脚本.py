from pathlib import Path
import h5py
import numpy as np



# root = Path('/home/lxx/project/DreamVLA/my_datasets/episodes')          # 换成你的根目录
# folder_list = [str(p) for p in root.iterdir() if p.is_dir()]
# for index in folder_list:
#     index = Path(index) / 'steps'
#     step_list = [str(step) for step in index.iterdir() if step.is_dir()]
#     for step_index in step_list:
#         h5_file  = Path(step_index) / 'other.h5'
#         print(h5_file)
#         with h5py.File(h5_file, 'r+') as f:      # r+ 表示读写
#             # 1. 读旧值（标量）
#             old_val = f['observation/gripper_position'][()]   # 例如 1.0
#             # 2. 做成 2 元数组
#             new_val = np.array([old_val, old_val], dtype=np.float64)
#             # 3. 删除旧数据集（形状不匹配必须删了重建）
#             del f['observation/gripper_position']
#             # 4. 写回同名新数据集
#             f.create_dataset('observation/gripper_position', data=new_val)
step_index = '/media/lxx/Elements/project/DreamVLA/my_datasets/meta_info.h5'
h5_file  = Path(step_index)
print(h5_file)
with h5py.File(h5_file, 'r+') as f:      # r+ 表示读写
    # 1. 读旧值（标量）
    old_val = f['num_episodes'][()]   # 例如 1.0
    print(old_val)
    # # # 2. 做成 2 元数组
    # # new_val = np.array([old_val, old_val], dtype=np.float64)
    # # # 3. 删除旧数据集（形状不匹配必须删了重建）
    # del f['num_episodes']
    # # # 4. 写回同名新数据集
    # f.create_dataset('num_episodes', data=1)