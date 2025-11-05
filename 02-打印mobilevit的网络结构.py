from transformers import MobileViTModel

model_path = "mobilemodel"
model_name = "apple/mobilevit-small"
# 这种方式加载模型时使用预训练权重
# 如果不需要使用预训练权重，则使用MobileVitConfig 构建
model = MobileViTModel.from_pretrained(
    pretrained_model_name_or_path=model_name,
    cache_dir=model_path,
)
print(print("="*30 + " conv_stem 卷积层 " + "="*30))
print(model.conv_stem)
print("="*30 + " Encoder 模块结构 " + "="*30)
for i, layer in enumerate(model.encoder.layer):
    print(f"第 {i} 层:")
    print(layer)

"""
    0-4 层 
    Mobile Vit block 分别对应2、3、4层
    这个2、3、4层是用来替换 YOLO 主干网络的P3、P4、P5
"""
