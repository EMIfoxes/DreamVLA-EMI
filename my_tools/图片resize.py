from pathlib import Path
from PIL import Image

def resize_jpg_in_place(folder: str, size=(224, 224)):
    root = Path(folder)
    for img_path in root.rglob('*.jpg'):          # 递归查找所有 .jpg
        try:
            with Image.open(img_path) as im:
                im = im.resize(size, Image.BILINEAR)
                im.save(img_path, quality=95)     # 覆盖原文件
            print(f'resized {img_path}')
        except Exception as e:
            print(f'skip {img_path}: {e}')

if __name__ == "__main__":
    resize_jpg_in_place("/media/lxx/Elements/project/DreamVLA/datasets/libero_object_no_noops_converted")   # 改成你的文件夹路径