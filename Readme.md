PMCNet-PyTorch  
========================  
## 📌 项目简介  

项目核心工作是将原 TensorFlow实现的 PMCNet 模型，基于 PyTorch 2.x 框架重新实现，并完成模型训练、性能验证及 ONNX 格式转换，以提升模型的工程实用性和部署效率。同时添加：

1. **ONNX 导出 + 图优化 + 自定义 Swish 算子融合**。
2. 在 **DDR & IDRiD** 上训练好的四病变（微动脉瘤、出血、硬渗、软渗）权重。
---

## 🗂️ 模型结构  

![image-20250911025102982](./Readme.assets/image-20250911025102982.png)


* **骨干网络**：EfficientNet-B0（通过钩子提取 swish_1 四个阶段特征）  
* **PFF**：4 级渐进融合，全部采用 **depth-wise 卷积**上下采样，无 MaxPool 信息丢失  
* **DAB**：通道 + 空间 + 像素 三重注意力，解决多尺度特征冲突  
* **输出**：4 类像素级分割（背景 + 4 病变）  
* **损失**：交叉熵 + 每级 PFF 辅助损失

---

## 📁 项目结构

```text
PMCNet-pytorch/
├── merge.py
├── model.py
├── ModelConvert.py
├── package.json
├── Readme.md
├── requirements.txt
├── test.py
├── train.py
├── utils.py
├── data/
│   ├── DDR/
│   │   ├── test/
│   │   │   ├── images/
│   │   │   └── masks/
│   │   ├── train/
│   │   │   ├── images/
│   │   │   └── masks/
│   │   └── valid/
│   │       ├── images/
│   │       └── masks/
│   └── DDRdataset/
│       └── lesion_segmentation/
│           ├── test/
│           │   ├── image/
│           │   └── label/
│           ├── train/
│           │   ├── image/
│           │   └── label/
│           └── valid/
│               ├── image/
│               └── label/
├── efficientnet_pytorch/
│   ├── __init__.py
│   ├── model.py
│   └── utils.py
├── log/
├── onnx/
│   ├── efficientnet_pytorch.onnx
│   └── PMCNet.onnx
├── result/
├── weights/
│   ├── PMCNet_DDR60.pth
│   └── test.log
└── Readme.assets/
    └── image-20250911025102982.png
```


---

## 🔧 ONNX 部署

* 导出即已融合自定义 **Swish** 算子，域名为 `ai.onnx.contrib`  
* 使用 **ONNXRuntime** 推理时，安装扩展：  
```bash
pip install onnxruntime-extensions
```
* 经 **onnx-simplifier** 优化后：节点数减少 **31%**，精度无损，体积减小 **28%**
* 目前自定义算子（Swish 等）基于 Python 实现，推理速度较慢，后续可通过 ONNX Runtime 的 C++ 扩展重写以提升性能；

## 📜 附

1. 开源项目：
   - [EfficientNet-PyTorch](https://github.com/lukemelas/EfficientNet-PyTorch)（EfficientNet 骨干实现）
   - [onnx-simplifier](https://github.com/daquexian/onnx-simplifier)（ONNX 模型简化）
   - [ONNX Runtime](https://github.com/microsoft/onnxruntime)（ONNX 推理引擎）

2. 论文：IEEE TMI paper "Progressive Multi-scale Consistent Network for Multi-class Fundus Lesion Segmentation"；
