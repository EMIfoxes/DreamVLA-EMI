from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T

def patchify(imgs, patch_size):
    """
    imgs: (N, 3, H, W)
    x: (N, L, patch_size**2 *3)
    """

    assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % patch_size == 0 # 224/16=14 

    h = w = imgs.shape[2] // patch_size # patch_size = 16 , h = w = 14
    x = imgs.reshape(shape=(imgs.shape[0], 3, h, patch_size, w, patch_size)) # [7, 3, 14, 16, 14, 16]
    x = torch.einsum('nchpwq->nhwpqc', x) # [7, 14, 14, 16, 16, 3]
    x = x.reshape(shape=(imgs.shape[0], h * w, patch_size**2 * 3)) # [7, 196, 16*16*3]

    return x

def unpatchify(patches, patch_size=16, img_size=[224, 224]):
    """
    patches: [B, 196, 768] ->  [B, C, H, W]
    patch_size
    img_size: (H, W)
    """
    B, num_patches, patch_dim = patches.shape # torch.Size([1, 196, 768])
    H, W = img_size # [224, 224]
    grid_size = int(num_patches ** 0.5)  # 14 if num_patches=196

    C = patch_dim // (patch_size * patch_size)  # 768 // 196 = 3
    patches = patches.view(B, grid_size, grid_size, patch_size, patch_size, C) # [1, 196, 768] ->torch.Size([7, 14, 14, 16, 16, 3])

    img = patches.permute(0, 5, 1, 3, 2, 4) # [1, 14, 14, 16, 16, 3] -> [1, 3, 14, 16, 14, 16])
    img = img.contiguous().view(B, C, H, W)  # [1, 3, 224, 224]

    return img

# 加载标签图片
transform = T.Compose([T.PILToTensor()])          # 返回 torch.uint8, shape (C, H, W)

label_image_primary_path = '/media/lxx/Elements/project/DreamVLA/my_datasets/episodes/000000/steps/0000/image_primary.jpg'
label_image_wrist_path = '/media/lxx/Elements/project/DreamVLA/datasets/libero_object_no_noops/episodes/000000/steps/0000/image_wrist.jpg'

label_image_primary = Image.open(label_image_primary_path)
# label_image_primary.show()
label_image_primary_tensor = patchify(transform(label_image_primary).unsqueeze(0),patch_size=16) 

label_image_wrist = Image.open(label_image_wrist_path)
# label_image_wrist.show()
label_image_wrist_tensor = patchify(transform(label_image_wrist).unsqueeze(0),patch_size=16)

track_infos_path = '/media/lxx/Elements/project/DreamVLA/my_datasets/cotracker_traj/000000/steps/0000/image_wrist.npz'
track_infos = dict(np.load(track_infos_path))

tracks_primary = track_infos['tracks'] # [784,2] 2 (dx, dy) 光流位移
HW, C = tracks_primary.shape # [784,2]
H = W = int(HW ** 0.5) # 28 | 784 个轨迹点（原图 224 px / 8 px 步长）
# 1. reshape + permute -> (B*P, 2, H, W)
tp = torch.from_numpy(tracks_primary.reshape(H, W, C)).permute(2, 0, 1) # (2, H, W) [2,28,28]
pooled = F.avg_pool2d(tp, kernel_size=2, stride=2) # [2,14,14] 
norm = torch.norm(pooled, dim=0)  #xw [14,14] 把 (dx, dy) 转成欧氏长度，代表“这块区域运动大小”。
threshold = 1.0
mask = (norm > threshold).unsqueeze(0).float() # # [1,14,14] 运动幅度 > 1 px 认为“显著”，赋 1，否则 0。
dilated = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1) # [1,14,14] 3×3 最大池化相当于形态学膨胀，把小洞填满，让相邻区域也被标记为“显著”。
# 6. flatten -> (B*P, 1, L) with L=(H//2)*(W//2)
h2, w2 = pooled.shape[1], pooled.shape[2] # 14, 14 196 = 14×14，正好对应下采样后每帧的 patch 数，后续可与 Transformer 的 196 个 patch token 逐位相乘，实现“只关注运动区域”。
mask_reshape = dilated.reshape(1, h2 * w2, 1) # [1,196,1] 

mask_img = label_image_primary_tensor.detach().cpu() * mask_reshape # label_image_primary 为 [7, 1, 196, 768] * [7, 1, 196, 1] -> [7, 1, 196, 768]
label_image_example_primary = unpatchify(mask_img)[0].permute(1, 2, 0).detach().cpu().numpy() # [3,224,224] -> [224,224,3] unpatchify 变回原图
# mask_img_np = (label_image_example_primary - label_image_example_primary.min()) / (label_image_example_primary.max() - label_image_example_primary.min()) * 255
mask_img_np = label_image_example_primary.astype(np.uint8)
image = Image.fromarray(mask_img_np)
# image = image.convert("RGB") # 从 BGR 转换为 RGB
image.show()
image.save("./mask_image.png")