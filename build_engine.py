# build_engine.py
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # 初始化 CUDA
import numpy as np
import os

# -------------------------------
# 配置参数
# -------------------------------
ONNX_MODEL_PATH = "/mnt/best.onnx"
ENGINE_SAVE_PATH = "/mnt/best.engine"

# 构建参数
FP16_MODE = True                    # 是否启用 FP16
WORKSPACE_SIZE_MB = 2048            # 显存工作区大小（MB）
MAX_BATCH_SIZE = 1                  # 最大批大小（动态 batch 可更大）

# 日志级别
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_engine_from_onnx():
    """使用 TensorRT Python API 从 ONNX 构建引擎"""
    print(f"🚀 开始构建 TensorRT 引擎...")
    print(f"   ONNX 模型: {ONNX_MODEL_PATH}")
    print(f"   输出引擎: {ENGINE_SAVE_PATH}")
    print(f"   FP16 模式: {'启用' if FP16_MODE else '禁用'}")
    print(f"   工作区大小: {WORKSPACE_SIZE_MB} MB")

    # 1. 创建 Builder 和 Network
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )  # 启用显式 batch
    parser = trt.OnnxParser(network, TRT_LOGGER)

    # 2. 解析 ONNX 文件
    if not os.path.exists(ONNX_MODEL_PATH):
        raise FileNotFoundError(f"ONNX 文件不存在: {ONNX_MODEL_PATH}")

    with open(ONNX_MODEL_PATH, "rb") as f:
        if not parser.parse(f.read()):
            error_msgs = ""
            for i in range(parser.num_errors):
                error_msgs += f"\n{parser.get_error(i)}"
            raise RuntimeError(f"ONNX 解析失败:\n{error_msgs}")

    print("✅ ONNX 模型解析成功")

    # 3. 配置构建器
    config = builder.create_builder_config()
    config.max_workspace_size = WORKSPACE_SIZE_MB * (1024 ** 2)  # 转为字节

    if FP16_MODE and builder.platform_has_fast_fp16():
        config.set_flag(trt.BuilderFlag.FP16)
        print("✅ 已启用 FP16 加速")

    # 4. 构建引擎
    print("🔧 正在构建引擎（可能需要 1-2 分钟）...")
    engine_data = builder.build_serialized_network(network, config)

    if engine_data is None:
        raise RuntimeError("❌ 引擎构建失败！")

    print(f"✅ 引擎构建成功，大小: {len(engine_data)} 字节")

    # 5. 保存引擎
    with open(ENGINE_SAVE_PATH, "wb") as f:
        f.write(engine_data)
    print(f"🎉 TensorRT 引擎已保存: {ENGINE_SAVE_PATH}")

    return engine_data

if __name__ == "__main__":
    # 检查 ONNX 文件
    if not os.path.exists("/mnt/best.onnx"):
        print("❌ 错误: /mnt/best.onnx 不存在！")
        print("请先运行 export_onnx.py 导出 ONNX 模型。")
        exit(1)

    # 构建引擎
    try:
        build_engine_from_onnx()
    except Exception as e:
        print(f"🔥 构建失败: {e}")
        exit(1)