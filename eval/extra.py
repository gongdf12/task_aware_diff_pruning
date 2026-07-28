import os
import shutil
from pathlib import Path

def extract_cat_images(source_dir, target_dir):
    """
    从包含猫数据集的源文件夹中，提取所有 .jpg 图片到目标文件夹
    
    参数:
        source_dir: 下载并解压后的数据集根目录（例如 './cat-dataset'）
        target_dir: 存放所有图片的新文件夹（例如 './cat_images_only'）
    """
    # 创建目标文件夹
    Path(target_dir).mkdir(parents=True, exist_ok=True)
    
    # 遍历源文件夹下的所有文件和子文件夹
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            # 只处理 .jpg 文件，忽略标注文件 (.cat)
            if file.lower().endswith('.jpg'):
                source_path = os.path.join(root, file)
                target_path = os.path.join(target_dir, file)
                
                # 处理可能的文件名冲突
                if os.path.exists(target_path):
                    base, ext = os.path.splitext(file)
                    target_path = os.path.join(target_dir, f"{base}_dup{ext}")
                
                # 复制图片（如果想节省空间，也可以用 shutil.move 直接移动）
                shutil.copy2(source_path, target_path)
                print(f"已复制: {file}")
    
    print(f"提取完成，所有图片已保存至: {target_dir}")

if __name__ == "__main__":
    # 请将下面的路径替换成你实际的路径
    # 例子：如果数据解压到 ./cat-dataset/，图片提取到 ./cat_images_only/
    # extract_cat_images('/home/gdf/.cache/kagglehub/datasets/crawford/cat-dataset/versions/2/cats', '/home/gdf/prune_sd3/eval/cat')
    target_dir = "/home/gdf/prune_sd3/eval/cat"
    image_count = len(os.listdir(target_dir))
    print(f"图片总数: {image_count}")