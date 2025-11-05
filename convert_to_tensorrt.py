# convert_to_tensorrt.py - 独立转换脚本
import tensorrt as trt
import torch
import os
from ultralytics import YOLO

class YOLOv8TensorRTConverter:
    def __init__(self, model_path, engine_path=None, precision="fp16"):
        self.model_path = model_path
        if engine_path is None:
            # 自动生成引擎文件名
            base_name = os.path.splitext(os.path.basename(model_path))[0]
            self.engine_path = f"{base_name}_{precision}.engine"
        else:
            self.engine_path = engine_path
        self.precision = precision
        self.logger = trt.Logger(trt.Logger.WARNING)
        
    def export_to_onnx(self, imgsz=640):
        """第一步：导出ONNX模型"""
        print(f"🔄 开始导出ONNX模型...")
        model = YOLO(self.model_path)
        
        # 导出ONNX
        success = model.export(
            format='onnx',
            imgsz=imgsz,
            dynamic=True,  # 动态batch size
            simplify=True,  # 简化ONNX
            opset=17
        )
        
        onnx_path = self.model_path.replace('.pt', '.onnx')
        if os.path.exists(onnx_path):
            print(f"✅ ONNX模型导出成功: {onnx_path}")
            return onnx_path
        else:
            print("❌ ONNX导出失败")
            return None
    
    def build_engine(self, onnx_path, max_batch_size=8):
        """第二步：构建TensorRT引擎"""
        print(f"🔄 开始构建TensorRT引擎...")
        
        builder = trt.Builder(self.logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, self.logger)
        
        # 解析ONNX模型
        with open(onnx_path, 'rb') as model:
            if not parser.parse(model.read()):
                print("❌ ONNX解析失败:")
                for error in range(parser.num_errors):
                    print(parser.get_error(error))
                return None
        
        # 配置构建器
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
        
        # 设置精度
        if self.precision == "fp16":
            config.set_flag(trt.BuilderFlag.FP16)
            print("🎯 使用FP16精度")
        elif self.precision == "int8":
            config.set_flag(trt.BuilderFlag.INT8)
            print("🎯 使用INT8精度")
        else:
            print("🎯 使用FP32精度")
        
        # 优化配置
        imgsz = 640  # 根据你的模型输入尺寸调整
        profile = builder.create_optimization_profile()
        profile.set_shape("images", 
                         (1, 3, imgsz, imgsz),      # 最小尺寸
                         (max_batch_size//2, 3, imgsz, imgsz),  # 最优尺寸  
                         (max_batch_size, 3, imgsz, imgsz))     # 最大尺寸
        config.add_optimization_profile(profile)
        
        # 构建引擎
        print("⏳ 正在构建引擎，这可能需要几分钟...")
        engine = builder.build_engine(network, config)
        
        if engine:
            with open(self.engine_path, "wb") as f:
                f.write(engine.serialize())
            print(f"✅ TensorRT引擎构建成功: {self.engine_path}")
            print(f"📁 文件大小: {os.path.getsize(self.engine_path) / (1024**2):.2f} MB")
            return engine
        else:
            print("❌ 引擎构建失败")
            return None

def main():
    """主转换函数"""
    # 配置参数 - 根据你的需求修改
    MODEL_PATH = "/mnt/ablation_study/improved_stage2_refined/weights/best.pt"
    PRECISION = "fp16"  # 可选: "fp32", "fp16", "int8"
    IMGSZ = 640
    MAX_BATCH_SIZE = 8
    
    print("🚀 开始TensorRT模型转换...")
    print(f"输入模型: {MODEL_PATH}")
    print(f"输出精度: {PRECISION}")
    
    # 创建转换器实例
    converter = YOLOv8TensorRTConverter(
        model_path=MODEL_PATH,
        precision=PRECISION
    )
    
    # 执行转换
    onnx_path = converter.export_to_onnx(imgsz=IMGSZ)
    if onnx_path:
        engine = converter.build_engine(onnx_path, max_batch_size=MAX_BATCH_SIZE)
        if engine:
            print("\n🎉 转换完成！")
            print(f"✅ 生成的TensorRT引擎: {converter.engine_path}")
            print("\n📋 使用说明:")
            print(f"1. 在你的代码中导入: from tensorrt_inference import TensorRTInference")
            print(f"2. 加载引擎: trt_engine = TensorRTInference('{converter.engine_path}')")
            print(f"3. 进行推理: results, time = trt_engine.infer(image)")
        else:
            print("❌ 引擎构建失败")
    else:
        print("❌ ONNX导出失败")

if __name__ == "__main__":
    main()