from transformers import MobileViTFeatureExtractor, MobileViTForImageClassification
from PIL import Image
"""
    安装 transformers
"""
image_name = "frog.jpg"
image = Image.open(image_name)
model_path = "mobilemodel"
model_name = "apple/mobilevit-small"
feature_extractor = MobileViTFeatureExtractor.from_pretrained(
    pretrained_model_name_or_path=model_name,
    cache_dir=model_path,
)
model = MobileViTForImageClassification.from_pretrained(
    pretrained_model_name_or_path=model_name,
    cache_dir=model_path,
)
inputs = feature_extractor(images=image, return_tensors="pt")
outputs = model(**inputs)
logits = outputs.logits
# model predicts one of the 1000 ImageNet classes
predicted_class_idx = logits.argmax(-1).item()
print("Predicted class:", model.config.id2label[predicted_class_idx])
