# infer_trt.py
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import cv2

def load_engine(engine_path):
    print(f"🚀 加载 TensorRT 引擎: {engine_path}")
    with open(engine_path, "rb") as f:
        engine_data = f.read()
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(engine_data)
    return engine

def preprocess(image_path, input_shape=(640, 640)):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (input_shape[0], input_shape[1]))
    img_normalized = img_resized.astype(np.float32) / 255.0
    img_transposed = np.transpose(img_normalized, (2, 0, 1))
    img_batch = np.expand_dims(img_transposed, axis=0)
    return img_batch, img

def main():
    ENGINE_PATH = "/mnt/best.engine"
    IMAGE_PATH = "/mnt/test.png"

    engine = load_engine(ENGINE_PATH)
    context = engine.create_execution_context()

    h_input = np.empty(engine.get_binding_shape(0), dtype=np.float32)
    h_output = np.empty(engine.get_binding_shape(1), dtype=np.float32)
    d_input = cuda.mem_alloc(h_input.nbytes)
    d_output = cuda.mem_alloc(h_output.nbytes)

    input_data, original_img = preprocess(IMAGE_PATH)
    np.copyto(h_input, input_data.ravel())

    print("🔍 开始 TensorRT 推理...")
    cuda.memcpy_htod(d_input, h_input)
    context.execute_v2(bindings=[int(d_input), int(d_output)])
    cuda.memcpy_dtoh(h_output, d_output)

    print("✅ 推理完成！")
    print(f"输出形状: {h_output.shape}")
    print(f"输出前10个值: {h_output.flatten()[:10]}")

    # ✅ 添加关键说明
    print("\n💡 提示：输出为原始检测头结果（未解码）")
    print("   这是 TensorRT 的原始输出张量，尚未经过 YOLO 解码和 NMS 后处理。")
    print("   如需获取最终检测框、类别和置信度，请使用 PyTorch 版本的 infer.py")
    print("   或告知我，我可提供后处理代码。")

if __name__ == "__main__":
    main()