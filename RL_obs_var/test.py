from diffusers import StableDiffusion3Pipeline
import torch 
import os


pipe = StableDiffusion3Pipeline.from_pretrained(
        "/home/gdf/prune_sd3/sd3-medium-diffusers",
        torch_dtype=torch.float16
    ).to("cuda")
pipe.transformer.eval()

height = 1024
width = 1024
num_inference_steps = 25
guidance_scale = 7.0
pro5="photorealistic puppies, kittens, and rainbows. hyperdetailed photorealism, 1 0 8 megapixels, amazing depth, glowing rich colors, powerful imagery, psychedelic overtones, 3 d finalrender, 3 d shading, cinematic lighting, artstation concept art"
pro4="painting of hybrid between cat and a fish, intercrossed animal, mixture animal, by tiffany bozic, by zdzislaw beksinski, logical anatomy, cold hue's, warm tone gradient background, concept art, beautiful composition, digital painting"
pro3="nekopara vn modern anime style fantastically detailed eyes art hyperdetailed cat ears cat girl nekomimi dress portrait vibrant smile shinkai makoto Studio ghibli Sakimichan Kentaro Miura Stanley Artgerm Lau WLOP Rossdraws James Jean Marc Simonetti elegant highly detailed digital painting artstation Unreal Engine 4k 8k ultra HD pixiv"
pro2="full body pose, hyperrealistic mixed media painting of a grungy woman with rainbow hair, soft eyes and narrow chin, dainty figure, torn and tattered tank top, mid riff, short shorts, combat boots, fishnets wet t shirt, wet, raining, dim volumetric lighting, 8 k octane beautifully detailed render, post - processing, portrait, extremely hyper - detailed, intricate, epic composition, cinematic lighting, masterpiece, trending on artstation, very very detailed, masterpiece, stunning, 8 k, hdr, smooth, sharp focus, high resolution, award - winning photo, dslr, 5 0 mm"
prompt = "a professional studio ID photo of a young asian woman, straight face, natural lighting, looking directly at the camera, white background, sharp focus, hyperrealistic, photorealistic, passport photo style, no glasses, no jewelry, minimal makeup, plain clothes, headshot, clear facial features"
prompt1='Dynamic action scene， a ninja performing a fire style jutsu， massive fire dragon erupting from mouth， hand signs， intense glowing eyes， energy sparks， anime style of Naruto Shippuden， bold black outlines， dramatic perspective， epic scale'
negative_prompt = "(worst quality, low quality:1.4)， 3d， cgi， render， realistic， disney style， western animation， messy lines， blurry"
image = pipe(
                  prompt=pro5,
                  
                  height=height,
                  width=width,
                  num_inference_steps=num_inference_steps,
                  guidance_scale=guidance_scale,
                  generator=torch.Generator("cuda").manual_seed(0)
                  ).images[0] 
os.makedirs("./eval_output", exist_ok=True)
image.save(f"./eval_output/first.png")
print(f"save image to ./eval_output/first.png")

# from IPython.display import Image, display
# import cv2
# from datasets import load_from_disk
# import numpy as np
# from PIL import Image
# load_data= load_from_disk ("/home/gdf/prune_sd3/local_dataset")
# print(load_data['train'][300])
# img = load_data['train'][300]['image']



# print(pipe.transformer) 
# # 或者查看具体的子模块名称
# # print(list(dict(pipe.transformer.named_modules()).keys()))
# # 假设你的 model 实例叫 transformer
# print(f"隐藏层维度: {pipe.transformer.config.joint_attention_dim}")
# print(f"注意力头数: {pipe.transformer.config.num_attention_heads}")
# import torch

# # 配置参数
# num_heads = 24
# head_dim = 1536 // num_heads # 结果为 64
# target_head_idx = 5 # 假设我们想看第 5 个头

# # 1. 提取图像流的 Query 权重 (to_q)
# # 原始维度是 [1536, 1536]
# full_q_weight = pipe.transformer.transformer_blocks[0].attn.to_q.weight.data

# # 2. 将权重重塑为 [num_heads, head_dim, input_dim]
# # 这样每一层 [head_dim, input_dim] 就代表一个头
# head_q_weights = full_q_weight.view(num_heads, head_dim, 1536)

# # 3. 拿到特定头的权重
# specific_head_q = head_q_weights[target_head_idx] 

# print(f"第 {target_head_idx} 个头的权重形状: {specific_head_q.shape}")
# import torch
# import torch.nn as nn
# from transformers import Conv1D

# class ModelAnalyzer:
#     def __init__(self, layer):
#         self.layer = layer
    
#     def process_weights(self):
#         # 获取权重
#         if hasattr(self.layer, 'weight'):
#             W = self.layer.weight.data.clone()
#         else:
#             return None
        
#         # 根据层类型进行预处理
#         if isinstance(self.layer, nn.Conv2d):
#             print(f"处理 Conv2d 权重: 原始形状 {W.shape}")
#             W = W.flatten(1)  # 展平卷积核
#             print(f"展平后形状: {W.shape}")
            
#         elif isinstance(self.layer, Conv1D):
#             print(f"处理 Conv1D 权重: 原始形状 {W.shape}")
#             W = W.t()  # 转置权重
#             print(f"转置后形状: {W.shape}")
        
#         return W

# # 示例1：处理 Conv2d
# conv2d_layer = nn.Conv2d(3, 64, kernel_size=3)
# analyzer1 = ModelAnalyzer(conv2d_layer)
# weights1 = analyzer1.process_weights()
# # 输出: 处理 Conv2d 权重: 原始形状 torch.Size([64, 3, 3, 3])
# #       展平后形状: torch.Size([64, 27])

# # 示例2：处理 Conv1D
# # 注意：transformers.Conv1D 需要特殊初始化
# # conv1d_layer = Conv1D(output_dim=3072, input_dim=768)
# import kagglehub

# # Download latest version
# path = kagglehub.dataset_download("crawford/cat-dataset")

# print("Path to dataset files:", path)