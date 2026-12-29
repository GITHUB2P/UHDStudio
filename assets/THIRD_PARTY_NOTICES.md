# 第三方许可与来源说明 / Third-Party Notices

超清工坊是一个独立的桌面客户端，不隶属于 VOSR 论文作者、Moonbox 或 Hugging Face。本软件完全免费分享，不收取任何费用；软件本身原创的界面与调度代码采用 MIT License；下列模型、运行库与素材遵循各自许可。

## 1. VOSR 2.0 模型权重与 ONNX 构建

- **原始研究**：VOSR: A Vision-Only Generative Model for Image Super-Resolution（CVPR 2026），作者 Rongyuan Wu、Lingchen Sun、Zhengqiang Zhang 等。
- **原始仓库**：https://github.com/cswry/VOSR （Apache License 2.0）
- **论文**：https://arxiv.org/abs/2604.03225
- **本软件下载的量化权重**：`moonbox-dev/VOSR-ONNX`，固定修订版本 `46811283f2b767d9d634cdd3d8e465594712df61`
  - https://huggingface.co/moonbox-dev/VOSR-ONNX
  - **License**：Apache License 2.0（模型仓库内附有 LICENSE 与原始 model card）。
  - **修改说明**：Moonbox 将 VOSR 2.0 的四个组件导出为 ONNX，并对 transformer 进行 int8 / int4 量化；本软件只在运行时下载原始文件并按作者发布的 SHA-256 校验，不修改权重。
- 权重并非由本软件打包分发；由用户在软件内下载到本机。原始模型与外部素材在各自托管页面的条款仍然适用。

## 2. 经典单图超分模型权重（v1.5.0 新增）

- **Real-ESRGAN x4plus**
  - **来源**：https://huggingface.co/skillsafe-ai/realesrgan-x4plus ，固定修订版本 `107475e49b7d46412cc966481efccc3500955801`，文件 `model.onnx`
  - **原始项目**：https://github.com/xinntao/Real-ESRGAN （作者 Xintao Wang 等）
  - **License**：BSD-3-Clause
  - **文件 SHA-256**：`4851ec156207d271f5328605d0582eeb851e656227da8aca093ced9e60789291`
- **4x-UltraSharp V2**
  - **来源**：https://huggingface.co/Kim2091/UltraSharpV2 ，固定修订版本 `2d1db39ff692c111da92112d49f833e4ad7035ae`，文件 `4x-UltraSharpV2_fp32_op17.onnx`
  - **作者**：Kim2091
  - **License**：CC BY-NC-SA 4.0（**仅限非商业使用**；如用于商业用途，请勿下载或使用该模型权重）
  - **文件 SHA-256**：`6c0201e3403745f39a9aa5273c50ed084cf6c4af5a71a4654c30252cf19bf0a5`
- 以上权重同样不是由本软件打包分发，仅由用户在「模型中心」主动下载到本机，并按作者发布的 SHA-256 校验；模型的知识产权与责任归原作者所有。

## 2.5 Kandinsky ImageSR 2.0（v1.7.0 新增）

- **来源**：https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0 ，固定修订版本 `8282a763d733ca85c05ec239f0b8056b8248c0bd`
  - `transformer/diffusion_pytorch_model.safetensors`（7,929,931,224 B，SHA-256 `ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af`）
  - `vae/diffusion_pytorch_model.safetensors`（167,666,902 B，SHA-256 `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3`）
  - `model_index.json`、`transformer/config.json`、`vae/config.json`
- **作者**：Kandinsky Lab（Sber AI）
- **License**：MIT（DiT transformer 与推理管线）；VAE 来自 `black-forest-labs/FLUX.1-schnell`，Apache-2.0
- **推理代码**：https://github.com/kandinskylab/kandinsky-image-sr （MIT），本软件内置其 `kandinsky_image_sr` 包（v1.2.0），并只为进度条添加可选回调钩子（`fast.py` / `ai_runner.py`），未修改模型权重与推理算法。

## 2.5.1 Kandinsky 4B INT8 ConvRot（v1.7.17 替换 Flash 2B）

- **量化权重来源**：https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot ，固定修订版本 `5e70a96166b13154cad9f773d1fc3d66a27f3946`（ModelScope 同步镜像分支 `master`）
  - `Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors`（4,002,479,920 B，SHA-256 `0235bdb16fa3c6c1169975b247f70f52127ceecae76b58399955a2172ddaf084`）
- **基础配置与 VAE 来源**：https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0 ，固定修订版本 `8282a763d733ca85c05ec239f0b8056b8248c0bd`
  - `model_index.json`、`transformer/config.json`、`vae/config.json`、`vae/diffusion_pytorch_model.safetensors`（167,666,902 B，SHA-256 `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3`）
- **作者**：Kandinsky Lab（Sber AI）
- **License**：MIT（DiT transformer 与推理管线）；VAE 来自 `black-forest-labs/FLUX.1-schnell`，Apache-2.0
- **说明**：官方 3.73 GiB INT8 ConvRot 量化 4B DiT，保留 baked modulation / timestep 表，支持 1× / 2× / 4× 与重建强度 0–8；本软件不修改权重，仅在运行时通过 `kandinsky_image_sr.quantization.load_quantized_pipeline` 加载。量化矩阵运算依赖 `comfy-kitchen>=0.2.42,<1`（MIT，https://pypi.org/project/comfy-kitchen/），首次使用 INT8 模型时自动安装。

## 2.6 可选 AI 运行时（PyTorch）

- 使用 Kandinsky ImageSR 2.0 或 Kandinsky INT8 ConvRot 时，软件会在模型目录旁创建独立的 `ai_runtime` 目录，并在用户确认下载后安装 CPython 3.12（python.org 及其国内镜像）、PyTorch 2.9.1 + CUDA 12.8（pytorch.org wheel）与 diffusers / accelerate / safetensors / comfy-kitchen 等依赖；两款模型共用同一个运行时，旧版运行时会保留 PyTorch 并自动补装 comfy-kitchen。
- 这些组件全部由用户在本机按需下载，路径与版本随 `marker.json` 记录；不随安装包分发。
- PyTorch（BSD-3-Clause）、diffusers（Apache-2.0）、CUDA 运行时（NVIDIA EULA）、comfy-kitchen（MIT）分别遵循各自许可。

## 3. 运行时与开源依赖

| 组件 | 用途 | 许可 | 项目地址 |
|---|---|---|---|
| ONNX Runtime / onnxruntime-directml | 本地 ONNX 推理与 DirectML 加速 | MIT | https://github.com/microsoft/onnxruntime |
| ONNX Runtime GPU / CUDA 12 / cuDNN 9 运行时（可选组件） | 用户在软件内按需下载的 NVIDIA GPU 加速组件（`onnxruntime-gpu`、`nvidia-*-cu12` wheel 运行时 DLL） | MIT（ONNX Runtime）；NVIDIA CUDA / cuDNN 组件受 NVIDIA 最终用户许可协议约束 | https://onnxruntime.ai / https://developer.nvidia.com/cuda-toolkit / https://developer.nvidia.com/cudnn |
| NumPy | 数值与张量运算 | BSD-3-Clause | https://numpy.org |
| Pillow | 图像读取、裁剪与保存 | MIT-CMU / HPND | https://python-pillow.org |
| OpenCV（opencv-python-headless） | 高斯模糊、彩色细节融合 | Apache-2.0 | https://opencv.org |
| CustomTkinter | 现代化 Tk 桌面界面 | MIT | https://github.com/TomSchimansky/CustomTkinter |
| tkinterdnd2 | 文件拖放（TkDND） | MIT | https://github.com/Eliav2/tkinterdnd2 |
| Requests / urllib3 | 多线路分段下载 | Apache-2.0 / MIT | https://requests.readthedocs.io |
| Python | 运行时（打包时附带） | PSF License | https://www.python.org |
| PyInstaller | 生成 Windows 可执行程序（构建工具） | GPL-2.0-or-later with bootloader exception | https://pyinstaller.org |
| DirectML | Windows GPU 加速运行时（随 onnxruntime-directml 分发） | MIT | https://github.com/microsoft/DirectML |
| Inno Setup 简体中文语言文件 | 安装向导界面（构建资源，未修改） | 随 Inno Setup 翻译项目分发 | https://github.com/kira-96/Inno-Setup-Chinese-Simplified-Translation |

可选 CUDA 加速组件不在安装包内，仅在用户主动点击下载时从 PyPI 镜像获取，并固定到具体 wheel 版本与 SHA-256；下载与使用该组件即表示同意 NVIDIA CUDA / cuDNN 的最终用户许可条款。

各组件完整的许可文本随其发行包提供，也可从上述官方仓库获取。模型下载地址固定到不可变修订版本；应用内显示每个文件的预期大小与 SHA-256，并在每次下载完成后强制校验。

## 4. 图像素材

使用说明中的演示输入图片来自本机 Windows 自带壁纸素材；该素材仅用于功能演示，不随可执行程序分发，也不属于本软件资产。无需任何联网账户即可离线使用已下载的模型处理图片。
