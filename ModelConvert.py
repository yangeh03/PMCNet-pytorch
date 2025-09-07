'''
将主干网络Efficient和PMCNet转换为onnx 重写部分算子
'''

import numpy as np
import onnx
import torch
from onnxsim import simplify

# 定义模型
from efficientnet_pytorch import EfficientNet
from onnxruntime_extensions import PyCustomOpDef, onnx_op

from merge import merge_swish, merge_global_average_pool_squeeze, merge_normalization
from model import PMCNet

#定义新算子
@onnx_op(op_type="Swish", inputs=[PyCustomOpDef.dt_float], outputs=[PyCustomOpDef.dt_float])
def swish(x):
    return x / (1.0 + np.exp(-x))

# 设置GPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

pytorch_net_path = 'weights/PMCNet_DDR60.pth'  # 原来模型保存的权重路径
onnx_pmcnet_path = 'onnx/PMCNet.onnx'  # 设置onnx模型保存的权重路径
onnx_efficientnet_path = 'onnx/efficientnet_pytorch.onnx'  #efficientnet保存路径

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 权重导入模型
net = PMCNet(1024, 1024, color_type=3, num_class=5).to(device)
net.load_state_dict(torch.load(pytorch_net_path, map_location=device))
net.eval()
model = EfficientNet.from_pretrained('efficientnet-b0')
model.set_swish(memory_efficient=True)
model.eval()

#导出为onnx模型
input = torch.randn(1, 3, 1024, 1024).to(device)  # (B,C,H,W)
torch.onnx.export(net, input, onnx_pmcnet_path, verbose=False)
torch.onnx.export(model, input, onnx_efficientnet_path, verbose=False)

#加载onnx并转换
model1 = onnx.load(onnx_pmcnet_path)
model_simp1, check = simplify(model1)
merge_swish(model_simp1)

model2 = onnx.load(onnx_efficientnet_path)
model_simp2, check = simplify(model2)
merge_swish(model_simp2)

#保存model
onnx.save(model_simp1, onnx_pmcnet_path)
onnx.save(model_simp2, onnx_efficientnet_path)