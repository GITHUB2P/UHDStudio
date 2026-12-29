<div align="center">
  <img src="assets/logo.png" width="96" height="96" alt="超清工坊 Logo">
  <h1>超清工坊 · UHDStudio</h1>
  <p><strong>免费、本地运行的 Windows AI 图片超分工具</strong></p>
  <p>把模糊照片、截图与低分辨率素材重建得更清晰。集成六款超分模型，支持 DirectML / CUDA / CPU，图片不上传云端。</p>
</div>

> **本软件完全免费分享，不收取任何费用。** 图片、模型与处理记录都保存在本机，没有账户、遥测或云端上传。

## 下载安装

前往 **[Releases](https://github.com/GITHUB2P/UHDStudio/releases/latest)** 下载最新版本（当前 **v1.7.21**）：

| 文件 | 说明 |
|---|---|
| `UHDStudio-Setup-1.7.21.exe` | Windows x64 安装包（推荐），按向导安装 |
| `UHDStudio-1.7.21-Source.zip` | 对应版本完整源代码 |

安装后打开桌面或开始菜单中的 **超清工坊**。首次运行请进入「模型中心」下载所需模型权重（安装包不包含模型权重）；软件内自动测速国内镜像与官方源，支持断点续传和 SHA-256 校验。

## 软件简介

**超清工坊（UHDStudio）** 是一款面向 Windows 10/11 的本地图片超分辨率桌面软件，使用 Python + CustomTkinter 构建，支持 JPG / PNG / WebP / BMP / TIFF。软件把多款开源超分模型整合进同一个工作台，针对不同图片类型提供从轻量通用到生成式重建的多种选择：

- **VOSR 2.0**：1.4B 一步生成式超分，提供轻量 INT4 与标准 INT8 两档权重，原生 4×，细节重建自然。
- **Real-ESRGAN x4plus**：轻量通用，普通电脑用 CPU 也能运行，适合日常照片、风景与人像。
- **4x-UltraSharp V2**：DAT2 架构，重点强化文字、界面截图与锐利边缘（仅限非商业使用）。
- **Kandinsky ImageSR 2.0 / 4B INT8 ConvRot**：4B 扩散式重建模型，支持 1× / 2× / 4×，适合复杂纹理与高质量重绘；INT8 量化版显著降低显存与下载体积。

### 核心特性

- **六款模型，倍率自适配**：切换模型自动显示其支持的放大档位（VOSR 2.0 4×；Real-ESRGAN 2×/4×；UltraSharp V2 2×/3×/4×；Kandinsky 1×/2×/4×），并按模型分别记住上次选择。
- **本地隐私**：无需登录、无遥测、不上传图片；模型、配置与历史记录都保存在本机。
- **交互式对比画布**：原图 / 成品 / 左右对比，滚轮缩放至 16×、右键拖动平移，拖动分屏竖线逐像素对比细节。
- **批量任务队列**：一次添加多张图片，常驻推理进程复用已加载模型；支持暂停、继续、取消、重试与断点恢复；退出软件时自动清理已结束的队列记录。
- **模型中心与高速下载**：国内镜像自动测速、16 路分片下载、断点续传与 SHA-256 校验；可选 CUDA 加速组件（约 1.72 GB），按需安装 PyTorch AI 运行时。
- **现代界面体验**：浅色云白 / 深色墨青双主题、中英文一键切换、WinUI 3 圆角窗口外观；v1.7.20 起拖动缩放窗口稳定 60fps。
- **完整处理记录**：自动保存成品缩略图、模型 / 倍率 / 尺寸 / 耗时，可随时重新载入画布或进行成品对比。

<details>
<summary><strong>查看 v1.6.0 – v1.6.12 更新记录</strong></summary>

一款 Windows 桌面图片超分软件：在本地调用真实的 **VOSR 2.0（1.4B，一步生成式超分）** 模型，并支持 **Real-ESRGAN**、**4x-UltraSharp V2**、**Kandinsky ImageSR 2.0** 与 **Kandinsky 4B INT8 ConvRot**，共六款超分模型，把模糊图片重建得更清晰。各模型按自身能力提供不同的可选放大倍率档位；在软件内即可从多个线路高速下载模型，自动选择最快可用镜像。**v1.6.0** 在四模型基础上新增按模型独立的倍率档位：切换到哪个模型，工作区就只显示该模型支持的倍数按钮，并按模型分别记住上次选择。**v1.6.1** 在此基础上专门重做了界面性能：首个窗口约 1 秒出现，页面切换与列表刷新不再销毁重建控件，历史记录与「最近成品」改为复用行控件。**v1.6.2** 把工作区页头的标题与说明移入左下角信息卡，并顺带承载模型状态，整块页头高度让给对比画布。**v1.6.3** 换成浅色扁平界面（白卡 + 1px 细描边 + 蓝色强调），卡片容器由 Canvas 圆角控件改为原生扁平帧，页面切换与首屏构建更快。**v1.6.4** 修掉拖动窗口时出现的黑块与画面撕裂：拖动期间页面保持原尺寸、松手后一次重排，预览大图也改为停止拖动后再合成。**v1.6.5** 把窗口换成 Windows 11 的 WinUI 3 系统窗口外观：由 DWM 合成圆角窗口、细描边与 Mica 云母标题栏，标题栏文字颜色跟随浅色主题，不再使用 Tk 传统的直角窗口边框。**v1.6.6** 把画布底部的缩放工具条（滚轮缩放提示、缩小/放大/适应）移入「超清画布」页头，原来被工具条占住的那一条高度交还给对比画布，同一窗口下对比图可视高度再多出约 54 px。**v1.6.7** 去掉工作区各面板的描边与面板之间的空隙，「超清画布」「输出设置」「最近成品」拼成一整块连续的白面，输出设置列随窗口宽度按比例伸缩（约 28%，302–460 px），放大画布时不再出现一条条分割线和灰色缝。**v1.6.8** 把工作区四周的页边距彻底清零：页头/画布/输出设置/最近成品直接贴住侧栏与窗口四边，四个方向不再留 28/22/18 px 的灰色边框带，同一窗口下可比对面积再大一圈。**v1.6.9** 统一所有控件的圆角半径（按控件高度 9/10/12/14/16 px 分档）：倍数按钮、模型卡、页头分段按钮、缩放小按钮、输入框与设置页下拉框的边框都改得更圆润，选中态蓝框随圆角贴合，不再出现方角夹圆底的观感。**v1.6.10** 把选中态的描边从 1 px 加到 2 px：倍数按钮、超分模型按钮、页头「原图/对比/成品」两端弧线不再比上下横条细，整圈蓝框粗细一致；同时整体字号上调一档（正文 10→11、11→12、12→13），小字更易读，模型中心的统计条也相应加高 10 px 以免切字。**v1.6.11** 新增第二套「深色 · 墨青」配色（近黑蓝底 + 薄荷绿强调 + 深青选中底，取自应用自身的深色界面截图），设置页新增「界面外观」可在浅色云白与深色墨青之间切换（写入 config.json 的 theme，重开软件生效，卡片里带「立即重启」）；同时把选中态统一改成浅底无描边，倍数按钮、模型按钮、页头分段与侧栏导航不再画蓝框；顺带修好标题栏着色——DWM 属性原先打在 Tk 的子窗口上、对非客户区不生效，现在改为取根窗口 HWND，标题栏由 Mica 改为跟随主题的卡片色，深色下不再出现一条白条。**v1.6.12** 修好深色主题下选项菜单的显示：CustomTkinter 的下拉原本是原生 `tk.Menu`，文字颜色取自内置浅色调色板，在墨青主题里是深灰压深底几乎看不见，且 Windows 会给它描一圈白边；现在全部选项菜单改用自绘弹层（`ui/dropdown.py`），与卡片同底色、同描边、同悬停/选中填充，当前值用「浅底 + 无描边」标出，支持点击外部或 Esc 关闭。

</details>

## 效果速览

以 `bili.png`（384×512）为例，使用 **Kandinsky 4B INT8 ConvRot（界面显示 Kandinsky INT8）4×** 放大到 1536×2048；左侧为原图，右侧为超分成品。

![工作区：bili.png 原图与 Kandinsky INT8 4× 超分成品对比](docs/screenshots/workspace-result.png)

## 功能亮点

- **六款超分模型 + 按模型独立倍率档位**：
  - **VOSR2 轻量版 INT4 / 标准版 INT8**：真实的生成式超分，不是传统插值滤镜。使用 `moonbox-dev/VOSR-ONNX` 发布的四个 ONNX 图：DINOv2 图像编码器、Qwen VAE 编码/解码器（2D）与 1.4B LightningDiT 一步重建引擎；并实现 64px 羽化重叠、512px 分块推理与 VOSR 默认的小波色彩校正。**仅提供 4×（1 档）**。
  - **Real-ESRGAN（x4plus）**：约 64 MB 的 RRDBNet 单图 ONNX 模型，轻量通用，普通电脑用 CPU 也能跑，适合人像、风景与日常照片。**提供 2× / 4×（2 档）**；4× 为模型原生输出，2× 由原生 4× 成品经 Lanczos 缩放得到。
  - **4x-UltraSharp V2**：约 49 MB 的 DAT2 单图 ONNX 模型，重点强化文字、界面截图与锐利边缘；首次加载约需 20 秒，建议使用 GPU 加速。**提供 2× / 3× / 4×（3 档）**；4× 为原生输出，2× / 3× 由原生 4× 成品经 Lanczos 缩放得到。**仅限非商业使用（CC BY-NC-SA 4.0）**。
  - **Kandinsky ImageSR 2.0**：4B DiT + FLUX.1-schnell VAE 的单步扩散式重建模型，提供 **1× / 2× / 4×（3 档）**；权重约 7.5 GB，需要约 10 GB 显存，首次使用时需按需安装 PyTorch AI 运行时（约 4.4 GB）。
  - **Kandinsky 4B INT8 ConvRot（Kandinsky INT8）**：Kandinsky Lab 官方 `Kandinsky-ImageSR-2.0-INT8-ConvRot` 4B 量化模型（INT8 ConvRot 权重约 3.7 GiB），复用 4B 原版的配置与 FLUX.1-schnell VAE，同样支持 **1× / 2× / 4×（3 档）**；与 4B 版共用 PyTorch AI 运行时，首次使用量化权重时按需补装 `comfy-kitchen` 量化组件（约 90 MB）。
  - 两款经典模型采用与 VOSR 相同的分块 + 羽化融合推理框架，支持 CPU / DirectML / CUDA，并由同一套任务队列、输出设置与历史记录管理。
- **两套配色**：默认「浅色 · 云白」（白卡 + 细描边 + 蓝强调），可选「深色 · 墨青」（近黑蓝底 + 薄荷绿强调 + 深青选中底）。在设置 →「界面外观」切换，写入 `config.json` 的 `theme`；Tk 无法热重绘整棵控件树，所以保存后按提示重开软件（或点卡片里的「立即重启」）生效。两套主题都走同一套语义色令牌，选中态统一为「浅底 + 无描边」。
- **倍率随模型切换**：工作区「放大倍数」区域显示的按钮数量严格等于当前模型支持的档位数（VOSR2 为 1 个、Real-ESRGAN 为 2 个、4x-UltraSharp V2 为 3 个、Kandinsky 2.0 与 Kandinsky INT8 为 3 个）；切换模型时按钮组、输出尺寸、操作按钮与说明同步刷新；每个模型分别记住上次选择的倍率（保存在 `config.json` 的 `scale_by_model` 中），新模型默认 4×。任务队列、历史记录、输出文件名（如 `photo_RealESRGAN_2x.png`、`shot_UltraSharpV2_3x.png`、`photo_KandinskyINT8_4x.jpg`）与对比画布角标都会记录实际所选倍率。
- **模型中心**：INT4、INT8、Real-ESRGAN、4x-UltraSharp V2、Kandinsky ImageSR 2.0 与 Kandinsky 4B INT8 ConvRot 六款模型均可一键下载、暂停、继续和移除；模型文件来自固定修订版本并按发布者 SHA-256 校验，安装包不包含模型权重；两款 Kandinsky 模型首次下载时会按需安装共用的 PyTorch AI 运行时，Kandinsky INT8 首次推理时按需补装 comfy-kitchen 量化组件。
- **高速下载引擎**：
  - 自动同时测速国内镜像 A、国内镜像 B 与 Hugging Face 官方源，选择最快可用线路；
  - 默认 16 路并发 HTTP Range 分片（8 MiB/片），支持 8 / 12 / 16 / 24 路；
  - 断线自动重试、跨镜像回退、低速线路自动切换；
  - 取消后保留分片，下次点击继续；已下载字节不会重下；
  - 合并前检查全部分片，合并后校验 SHA-256，再原子替换为正式文件。
- **可选 CUDA 加速组件（v1.4.0 新增）**：在「模型中心」顶部即可查看组件状态，未安装时点击「下载」直接从华为云、清华或 PyPI 镜像测速并下载 8 个固定版本组件包（共约 1.72 GB，需约 3.2 GB 可用磁盘空间），支持暂停/断点续传、SHA-256 校验与失败自动回退，解压后原子替换到安装目录的 `cuda_runtime`；安装后「自动（优先使用 GPU）」模式会在检测到 NVIDIA 显卡驱动时自动优先使用 CUDA GPU，无需重启软件，可随时在模型中心「移除」。设置页的推理设备仍固定为三项（自动 / 仅 CPU / DirectML），CUDA 不单独列为手动模式。
- **看得见的差异（增强）**：对比视图只保留一条可拖动的纯白竖线，不再有圆形手柄遮挡细节；鼠标滚轮或 − / + 按钮可在 1×（适应）到 16× 之间缩放，按住右键拖动可平移放大的图片，方便逐像素对比原图与超分成品。“适应”一键复位。针对超大图片（如 100 MP 以上的 4× 成品）优化了预览加载：优先读取 JPEG 缩略图、按需裁剪与缓存图块，缩放/拖动不再卡顿或错位。也可单独查看原图/成品，或把历史成品重新载入画布。
- **多任务排队处理（新增）**：在「任务队列」一次多选图片，或把当前图片「加入队列」/「优先处理此图」。队列按顺序逐张处理，显示每张缩略图、倍率、进度、等待/处理中/完成/失败/取消状态；支持暂停队列、继续、取消当前、重试失败任务、移除排队任务、清理已结束记录。队列保存在本机 `queue.json`，关闭软件后未开始的任务会保留，下次可继续；每次退出软件时会自动清除已结束（完成 / 失败 / 取消）的队列记录，成品与处理记录不受影响。模型在常驻推理进程中只加载一次并跨任务复用，显著减少连续处理的时间。
- **本地与隐私**：图片、模型、处理记录均在本机；没有账户、遥测或云端上传。输出支持 PNG（无损）与 JPG（高质量 4:4:4），可保存到自定义输出目录或**与源图片同目录**（重名自动追加序号，不覆盖原图）。
- **可取消的推理**：模型在独立的持久子进程中运行，主界面保持响应，可随时取消当前图片任务；取消只中断当前推理，不会损坏原图或模型。
- **多种推理后端 + 稳定 GPU 调度**：自动检测 DirectML / 可选 CUDA，并为每种加速器维护**按图白名单**——未安装 CUDA 组件时，VOSR2 只有两种精度共用且验证稳定的图像编码器与高清解码器放到 DirectML GPU，一步重建与 VAE 编码在 CPU；安装了 CUDA 组件且检测到 NVIDIA 驱动时，自动模式优先用 CUDA 运行 VOSR2 全部四个模型步骤，Real-ESRGAN 与 4x-UltraSharp V2 也会优先使用 CUDA（其次 DirectML，最后 CPU）。若某个加速器仍发生异常（如 v1.1.0 标准版 INT8 的 `MLOperatorAuthorImpl` / `DmlExecutionProvider` 初始化崩溃），任务会自动切换 CPU 重试当前任务，并在本轮后续任务中优先使用 CPU。CPU 线程数匹配物理核心；VOSR2 多图块时启用 GPU 编码 → CPU 一步重建 → GPU 解码的三阶段并行流水线（数值与顺序路径逐像素一致，驱动不支持并发时自动回退顺序路径）。

## 界面预览

| 模型中心 | 本机推理进度 |
|---|---|
| ![模型中心](docs/screenshots/models.png) | ![处理进度](docs/screenshots/progress.png) |

| 处理记录 | 超分对比 |
|---|---|
| ![处理记录](docs/screenshots/history.png) | ![对比成品](docs/screenshots/workspace-result.png) |

![可缩放对比：只保留竖线，滚轮缩放、右键拖动平移](docs/screenshots/zoom-compare.png)

![多任务队列：暂停、继续、取消与重试](docs/screenshots/queue-running.png)

## 直接使用

从 [GitHub Releases](https://github.com/GITHUB2P/UHDStudio/releases/latest) 下载安装包（同一版本也提供完整源码包）。安装后双击桌面或开始菜单的 **超清工坊** 即可。

1. 首次使用进入 **模型中心**，在六款模型卡片中选择要用的模型（VOSR2 轻量版 INT4 / 标准版 INT8，轻量通用的 Real-ESRGAN / 4x-UltraSharp V2，或扩散式重建的 Kandinsky ImageSR 2.0 / INT8），点击「下载模型」。建议国内网络保持「智能加速」与 16 线程。若电脑配有 NVIDIA 显卡，还可在模型中心顶部点击「下载」安装可选的 **CUDA 加速组件**（约 1.72 GB）。Kandinsky 模型首次下载时会先自动安装独立的 PyTorch AI 运行时（约 4.4 GB），两款 Kandinsky 模型共用。
2. 回到 **图像超分**，拖入 JPG / PNG / WebP / BMP / TIFF 图片，或点击「选择图片」。
3. 在「放大倍数」区域选择当前模型支持的档位：VOSR2 只有 4×；Real-ESRGAN 可选 2× / 4×；4x-UltraSharp V2 可选 2× / 3× / 4×；Kandinsky 2.0 / INT8 可选 1× / 2× / 4×。切换模型后倍率按钮会自动变为该模型支持的档位，并恢复该模型上次选择的倍率。点击「开始超清放大」立即优先处理当前图；点击「加入队列」会把当前图按当前模型与倍率放入后台队列。也可以进入 **任务队列** 点击「添加图片」一次多选，或一次拖入多张图片。
4. 在 **设置** 中可选择输出位置（自定义输出文件夹或与源图片同目录）与输出格式（PNG 无损 / JPG 高质量）。完成后在画布上拖动白色竖线对比原图与成品；滚轮或 − / + 缩放（最高 16×），右键拖动查看放大后的局部，“适应”复位。成品文件名为「原图文件名_模型_倍率」（如 `photo_VOSR2_4x.png`、`photo_RealESRGAN_2x.png`、`shot_UltraSharpV2_3x.png`），不再附加处理日期或时间戳；同一目录出现同名成品时自动追加 `_2`、`_3`。点击「打开源图片文件夹」会直接打开所在文件夹并选中当前源图片。也可在 **处理记录** 里重新查看。首次安装默认模型目录为 `D:\UHDStudio\models`，默认输出目录为 `%USERPROFILE%\Pictures\UHDStudio\OUT`（可在设置中更改）。界面支持在 **设置 → 界面外观 → 界面语言** 中切换「中文 / English」，保存后自动重启界面生效。

## 模型与下载数据

| 版本 | 名称 | 可选倍率（档位） | 大小（二进制） | 建议显存 | 特点 / 相对质量 |
|---|---|---|---|---|---|
| INT4 | VOSR2 轻量版 | 4×（1 档，原生） | 约 1.36 GiB（1,462,017,035 字节） | 约 4.5 GB | 一步生成式；30.6 / 30.1 dB PSNR*（Set14 / BSD100） |
| INT8 | VOSR2 标准版 | 4×（1 档，原生） | 约 1.82 GiB（1,959,076,039 字节） | 约 5.5 GB | 一步生成式；36.7 / 35.1 dB PSNR*（Set14 / BSD100） |
| Real-ESRGAN | Real-ESRGAN x4plus | 2× / 4×（2 档） | 约 64 MB（67,051,650 字节） | 约 1–2 GB，也可纯 CPU | RRDBNet 通用照片超分，轻量稳定 |
| UltraSharp V2 | 4x-UltraSharp V2 | 2× / 3× / 4×（3 档） | 约 49 MB（51,800,517 字节） | 约 2 GB，建议 GPU | DAT2 高细节，文字 / 截图边缘锐利；首次加载较慢 |
| Kandinsky 2.0 | Kandinsky ImageSR 2.0 | 1× / 2× / 4×（3 档） | 约 7.54 GiB（8,097,600,164 字节） | 约 10 GB（BF16） | 4B DiT + FLUX VAE，扩散式重建，纹理与文字更强 |
| Kandinsky INT8 | Kandinsky ImageSR 2.0 INT8 ConvRot | 1× / 2× / 4×（3 档） | 约 3.88 GiB（4,170,148,860 字节） | 约 8–9 GB（INT8 ConvRot） | 4B INT8 ConvRot 量化 DiT + FLUX VAE，画质接近 4B 原版、权重约减半 |

\* VOSR 质量数值来自 `moonbox-dev/VOSR-ONNX` 模型卡，是相对 fp32 参考流水线的一致性，不等同于传统 PSNR 指标。VOSR 是生成式模型，会补充看似合理的细节；用于纪实证据、医疗或需要严格保真的场景前请自行评估。两款经典模型为确定性单图模型，不使用“细节种子”。Real-ESRGAN 与 4x-UltraSharp V2 的 2× / 3× 档位会先完整运行原生 4× 推理，再用 Lanczos 缩放到目标尺寸（与官方 outscale 做法一致，保留模型重建的细节）；VOSR2 不做任何非原生倍率缩放。

模型仓库与许可：

- **VOSR 2.0**：<https://huggingface.co/moonbox-dev/VOSR-ONNX>，固定修订版本 `46811283f2b767d9d634cdd3d8e465594712df61`，Apache-2.0。四个文件为 `vae_encoder/model.onnx`、`vae_decoder/model.onnx`、`image_encoder/model.onnx`、`transformer/model.onnx`。
- **Real-ESRGAN x4plus**：<https://huggingface.co/skillsafe-ai/realesrgan-x4plus>，固定修订版本 `107475e49b7d46412cc966481efccc3500955801`，文件 `model.onnx`，BSD-3-Clause。
- **4x-UltraSharp V2**：<https://huggingface.co/Kim2091/UltraSharpV2>，固定修订版本 `2d1db39ff692c111da92112d49f833e4ad7035ae`，文件 `4x-UltraSharpV2_fp32_op17.onnx`，CC BY-NC-SA 4.0（**仅限非商业使用**，作者 Kim2091）。
- **Kandinsky ImageSR 2.0**：<https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0>，固定修订版本 `8282a763d733ca85c05ec239f0b8056b8248c0bd`，MIT（VAE 来自 FLUX.1-schnell，Apache-2.0）。
- **Kandinsky 4B INT8 ConvRot**：权重来自 <https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot>（固定修订版本 `5e70a96166b13154cad9f773d1fc3d66a27f3946`，`Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors`，4,002,479,920 字节）；配置与 VAE 复用 <https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0>（固定修订版本 `8282a763d733ca85c05ec239f0b8056b8248c0bd`）。MIT（VAE 来自 FLUX.1-schnell，Apache-2.0）；量化推理依赖 `comfy-kitchen`（MIT）。

SHA-256 硬编码在 [`registry.py`](src/uhd_studio/registry.py) 中，与来源仓库 LFS 元数据一致；下载完成后不匹配会丢弃损坏文件并提示重试。模型完整文件保留在 `<模型目录>/<int4|int8>/<组件>/model.onnx` 与 `<模型目录>/<realesrgan|ultrasharp>/model/model.onnx`，旁边 `.verified.json` 记录校验信息。

下载镜像可在「模型中心」或「设置」里选择：智能加速（默认）、国内加速 A（hf-mirror.net）、国内加速 B（hf-mirror.com）、Hugging Face 官方源。某个分段出错时会依次轮换可用镜像并保留已写字节；网络恢复后再次点击下载即从断点继续。模型完整文件保留在 `<模型目录>/<int4|int8>/<组件>/model.onnx`，旁边 `.verified.json` 记录校验信息。

## 系统要求与性能

- Windows 10/11 x64，建议 1920×1080 或更高分辨率；界面会适配较矮的笔记本屏幕（自动隐藏最近成品条）。
- 内存建议：16 GB。ONNX Runtime 载入 INT4 全部四个图时，本机单图块推理峰值工作集约 4.9 GB。
- 显卡：非必需。随包运行时为 `onnxruntime-directml`，可自动使用 DirectML 支持的部分；也可在设置中选择「仅 CPU」。Real-ESRGAN 与 4x-UltraSharp V2 在未安装 CUDA 组件时会优先使用 DirectML GPU，无可用 GPU 时回退 CPU。如需让 VOSR2 的一步重建引擎及经典模型都使用 NVIDIA GPU，可在模型中心下载可选的 CUDA 加速组件（约 1.72 GB，安装后占用约 2.5 GB；需要 NVIDIA 显卡及驱动、CUDA 12 兼容环境）。
- 磁盘：VOSR2 模型约 1.4–1.9 GB，Real-ESRGAN 约 64 MB，4x-UltraSharp V2 约 49 MB，Kandinsky ImageSR 2.0 约 8.1 GB、Kandinsky INT8 ConvRot 约 4.2 GB（两款共用按需安装的 AI 运行时约 4.4 GB，INT8 额外按需补装约 90 MB 的 comfy-kitchen 组件）；CUDA 组件下载期间峰值临时占用约 3.2 GB（替换旧组件时需同时容纳旧组件），安装包本身不包含模型权重与 CUDA 组件。
- 模型首次加载会读取相应权重：VOSR2 约 1.4–1.9 GB（DirectML 首次初始化需数秒），Real-ESRGAN 约 1.5 秒，4x-UltraSharp V2 约 20 秒；常驻推理进程会跨任务复用已加载模型。
- **速度参考（实测）**：Intel Core i5-12450H / 16 GB / 无独立显卡，128×128→512×512（1 个图块）。INT4：队列首个任务约 29 秒（含模型加载与 DirectML 初始化），模型驻留后同一队列的后续任务约 21.5 秒。INT8 标准版在该机器上约 23 秒（单图块，含模型加载约 4.7 秒，安全图级 GPU 调度）。另一组 ONNX Runtime 1.24.4 探测中（不含首次加载）：Real-ESRGAN 在 DirectML 下 128×128 图块约 1.2–1.4 秒、256×256 图块约 4.5–5.0 秒，CPU 下 128×128 图块约 7.1 秒、64×64 图块约 2.4 秒；4x-UltraSharp V2 在 DirectML 下首次运行需多约 10 秒编译内核，稳态 128×128 图块约 4.3–4.7 秒、256×256 图块约 18–20 秒，CPU 下 128×128 图块约 15.0 秒、64×64 图块约 5.1 秒。更大的图片按重叠切块，例如 512×512 输入在 VOSR2 上会产生 25 个图块，CPU/核显上需要更久；推荐在支持的独立 GPU 上处理大图。
- 以上为实测参考，不同 CPU、GPU、内存和驱动会显著不同。多任务队列始终一次只运行一个重推理任务，避免多个任务同时占用显存导致 OOM；队列暂停会保留未开始的任务，取消会立即终止当前推理并自动继续下一个排队任务。

## 目录与便携模式

用户数据目录是 `%LOCALAPPDATA%\UHDStudio`（配置、记录 `history.json`、队列 `queue.json` 与 GPU 图级调度缓存 `acceleration_plan.json`）。首次安装时默认模型目录为 `D:\UHDStudio\models`，默认输出目录为 `%USERPROFILE%\Pictures\UHDStudio\OUT`；已有配置文件中的路径保持不变。可在设置里更改模型目录、输出位置（自定义或源图片同目录）与输出格式（PNG/JPG）。可选 CUDA 组件安装在软件安装目录的 `cuda_runtime`（卸载软件时会一并删除），下载缓存位于同目录的 `.cuda_download`。若想重新探测 GPU 是否支持某个图，可在退出软件后删除 `acceleration_plan.json`，下次启动会重新自动探测。

便携模式：运行 `UHDStudio.exe --data-dir D:\MyUHDStudioData` 可把所有配置、模型与记录放在指定目录。也可以设环境变量 `UHDSTUDIO_HOME`。

## 命令行（可选）

命令行入口使用与管理界面相同的下载器和推理流水线，适合脚本或验证：

```powershell
# 下载并校验 INT4 模型（16 路并发，自动测速选路）
python -m uhd_studio.cli --data-dir D:\UHDStudioData download-model --precision int4 --model-dir D:\UHDStudioData\models --connections 16

# 下载 Real-ESRGAN 或 4x-UltraSharp V2 模型
python -m uhd_studio.cli --data-dir D:\UHDStudioData download-model --precision realesrgan --model-dir D:\UHDStudioData\models --connections 16
python -m uhd_studio.cli --data-dir D:\UHDStudioData download-model --precision ultrasharp --model-dir D:\UHDStudioData\models --connections 16

# 4× 原生放大（可指定输出格式 jpg / png）
python -m uhd_studio.cli --data-dir D:\UHDStudioData upscale `
  --input .\photo.png --output .\photo_VOSR2_4x.png `
  --scale 4 --precision int4 --model-dir D:\UHDStudioData\models --provider auto --output-format png

# 使用 Real-ESRGAN 2× 放大（也支持 --scale 4）
python -m uhd_studio.cli --data-dir D:\UHDStudioData upscale `
  --input .\photo.png --output .\photo_RealESRGAN_2x.png `
  --scale 2 --precision realesrgan --model-dir D:\UHDStudioData\models --provider auto

# 使用 4x-UltraSharp V2 3× 放大（可选 2 / 3 / 4）
python -m uhd_studio.cli --data-dir D:\UHDStudioData upscale `
  --input .\screenshot.png --output .\screenshot_UltraSharpV2_3x.png `
  --scale 3 --precision ultrasharp --model-dir D:\UHDStudioData\models --provider auto
```

`--scale` 仅在当前模型的档位内有效：VOSR2 只接受 `4`；Real-ESRGAN 接受 `2` / `4`；4x-UltraSharp V2 接受 `2` / `3` / `4`。传入不支持的组合会直接报错并列出可选倍率。

打包后的 `UHDStudio.exe` 也可以作为命令行入口：`UHDStudio.exe --cli upscale --input ... --output ... --scale 4 --precision int4 --provider auto`；由于是窗口程序，需要 JSON 进度输出时请使用源码 CLI。`python -m uhd_studio --page models --data-dir ...` 可直接打开模型中心。

## 从源码运行与构建

需要 Python 3.11–3.14（推荐 3.12）64 位。CPU 环境：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m uhd_studio
```

若需要 DirectML 自动加速，使用 `requirements-gpu.txt` 创建环境（不要与 CPU 版 `onnxruntime` 同时安装）：

```powershell
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-gpu.txt
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Python .\.venv-gpu\Scripts\python.exe
```

`build.ps1` 会生成图标并用 PyInstaller 生成 `dist\UHDStudio\UHDStudio.exe`（onedir，启动快，便于直接压缩分发），同时调用 `tools\package_source.py` 在 `release` 目录生成对应版本的源代码压缩包 `UHDStudio-<版本>-Source.zip`。每次更新发布都应让安装包与源码包成对打包。安装包可由 `installer\UHDStudio.iss` 用 Inno Setup 编译。

运行自动化测试：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

测试覆盖分块位置/羽化权重/极小图反射填充、VOSR2 原生 4× 输出尺寸及其他倍率拒绝、按模型倍率档位/默认值/非法倍率归一化与按模型持久化、经典模型 2×/3× Lanczos 出图及 resample 进度、固定随机种子的可复现性、并行流水线与顺序路径的逐字节一致性、队列持久化/崩溃恢复、PNG/JPG 输出与透明度处理、输出位置解析、CUDA 组件检测/动态加载、CUDA 下载器的线路解析、暂停续传、SHA-256 校验、失败回滚与磁盘空间检查，以及模型下载器的本地 Range 服务取消/续传测试、多模型注册表/下载路径/输出命名与单图分块引擎测试。

## 代码结构

| 路径 | 说明 |
|---|---|
| `src/uhd_studio/registry.py` | 模型固定修订版本、文件大小/SHA-256、镜像与倍率定义 |
| `src/uhd_studio/downloader.py` | 多线路测速、16 路 Range 分片、暂停续传、重试、合并与校验 |
| `src/uhd_studio/export.py` | PNG/JPG 输出保存（快速 PNG、4:4:4 高质量 JPEG、透明合成白底） |
| `src/uhd_studio/cuda_runtime.py` | 可选 CUDA 组件目录、驱动检测、DLL 注册与动态加载 |
| `src/uhd_studio/cuda_downloader.py` | CUDA 组件固定版本包、镜像测速、分片续传、SHA-256 校验与原子安装 |
| `src/uhd_studio/inference.py` | VOSR2 分块推理与单图 GAN 分块/羽化引擎、图级 GPU 加速计划、物理核心线程、CUDA/DirectML/CPU 回退 |
| `src/uhd_studio/worker.py` | 常驻推理子进程（模型跨任务复用）与单任务 CLI worker |
| `src/uhd_studio/task_store.py` | 多任务队列持久化与中断恢复 |
| `src/uhd_studio/config.py` | 配置、输出目录/格式、历史记录与缩略图 |
| `src/uhd_studio/ui/preview.py` | 可缩放/平移的画布与纯竖线对比视图 |
| `src/uhd_studio/ui/queue_page.py` | 多任务队列页面与逐任务进度/操作 |
| `src/uhd_studio/ui/` | CustomTkinter 界面：工作区、任务队列、模型中心、记录、设置 |
| `tools/` | 图标生成、界面自动化截图/端到端验证脚本、版本资源 |
| `tests/test_core.py`、`tests/test_features_140.py`、`tests/test_models_150.py` | 核心、v1.4.0、v1.5.0 与 v1.6.0 按模型倍率档位单元/集成测试 |

## 已知限制与说明

- VOSR2 是生成式模型，细粒度纹理（文字、人脸、远景小物体）可能被合理重建但并非对原始场景的逐像素还原，请勿将其当作无损放大或取证工具。
- **4x-UltraSharp V2 采用 CC BY-NC-SA 4.0 许可，仅限非商业使用**；如将本软件用于商业用途，请改用 VOSR2 或 Real-ESRGAN（BSD-3-Clause）等许可兼容的模型。两款经典模型为确定性输出，不使用细节种子；4x-UltraSharp V2 首次加载约需 20 秒，DirectML 首次运行还需编译内核，属正常现象。
- 队列一次只运行一个重推理任务（其余排队等待，避免显存 OOM）；输出支持 PNG 与 JPG，透明通道输入导出 JPG 时会合成到白色背景。
- 可选 CUDA 组件仅在「自动」模式且检测到 NVIDIA 驱动时自动启用；未安装组件或没有 N 卡时会按 DirectML / CPU 依次回退，不会影响基本使用。
- 倍率档位说明：VOSR2 只做原生 4×；Real-ESRGAN 的 2× 与 4x-UltraSharp V2 的 2× / 3× 会先生成原生 4× 再缩放到目标尺寸，因此耗时与 4× 相同，但输出文件尺寸更小；不支持 1×、5×、6×、8× 或其他未列出的倍率。
- 极大尺寸输入（例如 4K 原图直接 4×）会占用大量内存和非常长的 CPU 时间，建议先在 GPU 机器上处理或先裁切/降低输入尺寸；2× / 3× 仍需经过内部 4× 重建阶段，内存占用不会因目标倍率变小而减少。
- VOSR 2.0 的四个 ONNX 图固定按 512px 图块工作；软件严格按该约束切块并融合，未对模型图做修改。
- 下载源的可达性取决于你的网络；默认的智能测速会在国内镜像与官方源之间自动选择。
- 当前安装包为本地构建，未使用商业代码签名证书；部分电脑首次运行时可能显示 Windows SmartScreen 的“未知发布者”提示。

## 许可

软件原创代码采用 MIT License；VOSR 2.0 权重与 ONNX 转换采用 Apache-2.0；Real-ESRGAN x4plus 权重采用 BSD-3-Clause；4x-UltraSharp V2 权重采用 CC BY-NC-SA 4.0（仅限非商业使用）；第三方运行库许可见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。模型来源：<https://huggingface.co/moonbox-dev/VOSR-ONNX>、<https://huggingface.co/skillsafe-ai/realesrgan-x4plus>、<https://huggingface.co/Kim2091/UltraSharpV2>；VOSR 原始研究：<https://github.com/cswry/VOSR>。

**v1.6.13** 把「最近成品」从画布下方整条横栏搬到右侧「输出设置」的空白处：改成纵向卡片列表、缩略图与名称/倍率/时间排成一行，卡片条数按右栏当前可用高度自动增减（窗口越高显示越多，最矮时只留一两张），空出来的整条高度全部交给对比画布。

**v1.7.0** 新增 **Kandinsky ImageSR 2.0**（4B DiT + FLUX VAE，支持 1×/2×/4× 扩散式重建）的放大支持。它与之前的 ONNX 模型不同，需要 PyTorch 运行时，因此采用「按需下载」：主安装包保持轻量，首次在模型中心点下载时，软件会在模型目录旁自动装配一个独立的 `ai_runtime`（CPython 3.12 + PyTorch 2.9.1 CUDA 12.8 + diffusers），先测速选最快镜像再安装运行时，随后下载 8.1 GB 权重并校验 SHA-256，全程在后台线程推进、进度与阶段在下载面板实时可见，支持取消；已装模型但缺少运行时时，模型卡会单独提示「补装 AI 运行时」。推理通过常驻子进程服务进行，模型只加载一次，出图进度按步回报，成品写盘采用临时文件替换，不阻塞界面。

**v1.7.1** 修好 Kandinsky 放大时进度条长时间停在 22% 的问题：官方 pipeline 只在整张图算完才返回，原先只有「开始」和「完成」两个进度点；现在推理进程在每算完一个扩散图块时回报一次，进度从 22% 平滑爬到 90%（图块数按 pipeline 自身的切块规则预先算好），图块之间还有心跳补位，所以 1× 这种只切一块的情况也不会假死；同时按已完成比例给出剩余时间。升级时只替换运行时里几 KB 的推理脚本，不会重下 4.4 GB 的 PyTorch。

**v1.7.2** 把 Kandinsky 的两个调参口子放出来：工作台右栏新增「重建强度」滑杆（0–8，默认 4，下拉即时保存，选 Kandinsky 时替代无意义的「细节种子」位置），数字越大越偏向重新生成纹理、越小越贴原图；设置页新增「AI 模型高级参数」，可调输出切块尺寸（512–1536 px）与块间重叠比例（10%–35%）。当前 Kandinsky 2.0 权重是 baked 结构、固定 1024 px，切块会被运行时自动校正并在进度里提示，换成非 baked 权重后才真正生效；重叠比例立即生效，调大接缝更平滑但图块变多、耗时上升（25%→35% 同图从 9 块变 16 块）。参数随任务入队保存，队列里换值也各按各的算。

**v1.7.3** 新增「成品对比」页：左右各挑一张成品并排看，每侧标题直接写清各自的超分模型与倍数（例如 Kandinsky ImageSR 2.0 `4×` 对 `2×`），下拉菜单列出全部成品、按时间倒序，两个下拉互相独立，所以能拿不同模型或不同倍率直接对打；两侧都可点图或按「打开成品」跳原图，窗口缩放时自动按比例重排。处理记录每行新增「成品对比」按钮，点一下就把该成品放进左栏；同时删掉侧栏那张卡片里多余的模型清单文案。

**v1.7.4** 按实际操作习惯重做成品对比：删掉独立的「成品对比」页，改成在处理记录里点任意一条成品的「成品对比」把它设为基准（该行按钮变「取消选择」、边框高亮，其余各行按钮自动变「去对比」），再点另一条的「去对比」就直接跳回超清画布，用中间的分割竖线左右对照两份成品，两侧角标分别写明各自的超分模型与倍数，顶部按钮同步变成「左侧 / 对比 / 右侧」；文件已丢失的成品会拦下并提示，基准选中状态在页面间来回切换时保留。

**v1.7.5** 修复 CUDA 加速组件下载完成后安装报「拒绝访问」（WinError 5）的问题：旧逻辑要把整个 `cuda_runtime` 目录改名备份再换上新目录，而 Windows 只要还开着该目录下的 DLL 目录句柄（例如推理刚跑过，或被安全软件扫描占用），目录改名就会被拒绝。现在改名失败时自动改为把新组件逐文件合并进原目录，再按清单校验完整性，不再依赖目录级改名；合并失败才提示关闭推理任务或重启，且旧组件会保留在 `runtime_old` 里不会丢。

**v1.7.6** 修复 1.7.2 之后除 Kandinsky 外的四个模型（VOSR2 轻量/标准、Real-ESRGAN、4x-UltraSharp V2）一放大就报错的问题：后台推理进程当时把 Kandinsky 专用的「重建强度 / 切块尺寸 / 重叠比例」三个参数无差别传给了所有引擎，而 ONNX 引擎的 `upscale()` 不接受这些参数，于是直接抛 `TypeError`。现在会先检查引擎签名，只传它支持的参数：Kandinsky 仍拿到全部三个调参口，其余模型只传倍率与种子。四个模型均已实测可正常出图。

**v1.7.7** 成品对比改为一次性操作：在处理记录里选好基准、点另一条的「去对比」跳进超清画布后，基准选中状态立即自动取消；返回处理记录时所有行的按钮都恢复成「成品对比」，不会再留着上一轮的「取消选择 / 去对比」。如果因为任务正忙或成品文件丢失没能跳转，基准会保留，方便直接重试。

**v1.7.8** 工作台右栏底部原来那行「图片仅在本机处理，不会上传云端」换成「重置画布」按钮：一键清掉当前载入的原图、成品或双成品对比，回到空画布状态（输出尺寸、主按钮、放大状态同步复位），方便换图重来；正在处理时会拦下并提示，画布本来就空时也会提示。隐私说明仍保留在侧栏「本地推理」卡片里。

**v1.7.9** 新增单实例运行：同一台电脑同一登录会话只允许一个 VOSR2 窗口，重复双击桌面快捷方式、开始菜单或任务栏图标时，第二个进程会直接退出，并把已打开的窗口从最小化恢复、提到最前，不再开出第二个界面；重启主题时旧窗口先退出并释放实例锁，新进程再接管。关闭提醒改为每次关窗都确认：空闲时问「确定要关闭 VOSR2 超清工坊吗？」，有下载或处理任务时额外提示退出会中断当前任务、排队中的图片会保留。

**v1.7.10** 成品文件名精简为「模型_倍率」，如 `VOSR2_4x.png`、`RealESRGAN_2x.png`、`KandinskySR2_4x.png`，不再拼接源文件名和日期时间戳；同目录重名时自动追加 `_2`、`_3` 区分。「打开源图片文件夹」改为调用 Windows Shell 定位接口，直接打开源图所在目录并选中该源图片，带空格或中文的路径也能准确选中。

**v1.7.11** 按实际命名习惯修正成品名：保留原图文件名，格式为「原图文件名_模型_倍率」，如 `photo_2026-04-08_03-34-33_KandinskySR2_1x.jpg`，只在末尾追加模型与倍率，不再带处理日期和时间戳；同目录重名仍自动追加 `_2`、`_3`。

**v1.7.12** 软件更名为「超清工坊」：窗口标题、侧栏品牌、设置页关于卡片、关闭确认框、启动失败提示、`--version` 与安装包/快捷方式名称都去掉了「VOSR2」前缀（模型名如 VOSR 2.0、VOSR2 轻量版/标准版保持不变）。设置页关于卡片补全了全部四款模型名称（VOSR 2.0、Real-ESRGAN x4plus、4x-UltraSharp V2、Kandinsky ImageSR 2.0）及各自权重许可，并注明「本软件完全免费分享，不收取任何费用」。任务队列每次关闭退出软件时自动清除已结束的队列记录（完成 / 失败 / 取消），未开始与处理中的任务、成品文件和处理记录都保留。

**v1.7.13** 安装与进程命名统一改为 `UHDStudio`：任务管理器进程名、启动程序文件名改为 `UHDStudio.exe`，安装目录改为 `UHDStudio`（默认 `%LOCALAPPDATA%\Programs\UHDStudio`），快捷方式名与软件显示名仍为「超清工坊」。页面切换去掉空白断层：冷页面构建时保留当前页面并在其上显示加载提示，新页面完成布局与刷新后再整页一次性切换；同时提前在空闲时预热各页，切页更顺滑。修复对比画布滚轮缩放抖动：缩放时保持指针下的画面锚点连续，适配轴不再中途回中跳位；画布底图改为原地复用更新，不再每步删光重画。

**v1.7.14** 彻底修复对比画布滚轮缩放仍抖动：固定超清画布页头与缩放工具条高度，消除缩放按钮刷新瞬间少 2 px 导致画布高度 766↔768 反复变化、重绘被反复取消并延后跳帧的问题；滚轮每档约 30 ms 内按当前倍率平滑重绘，不再跳级或上下抖动。

**v1.7.15** 新增 **Kandinsky 轻量版**（官方 `kandinskylab/Kandinsky-ImageSR-2.0-Flash`，2B Flash）：模型中心新增第 6 张模型卡片，支持国内 ModelScope / hf-mirror 镜像测速下载、5 个文件固定 SHA-256 校验与「设置当前模型」；与 4B 版共用已安装的 PyTorch AI 运行时（升级时会自动同步小体积推理脚本与包文件，不重装 PyTorch）。工作台模型栏与阶梯按钮新增「Kandinsky 轻量版」，支持 1× / 2× / 4×、重建强度与切块重叠调参；成品命名使用 `原图文件名_KandinskyLite_<倍率>`，处理记录、成品对比标题与画布角标均区分 2.0 与轻量版。轻量版走单次共享潜空间 + VAE 分块路径，推理进度改为按 VAE 图块与 47 层 DiT 逐段回报，不再停在 22% 后直接跳到结束；同时优化下载测速探针改用最大权重文件，修正 AI 运行时已装时模型卡仍显示「+ 运行时」的问题。

**v1.7.16** 对 **Kandinsky 轻量版**做画质调优：显存充足时自动启用整图 VAE 直通（不再把 1536×2048 等常见 4× 成品切成 1024 px 块再羽化拼接），消除图块拼接造成的细节发虚与塑料感；解码前临时把 4 GB DiT 权重挪到内存，解码完自动放回显存，算力与显存占用更均衡。修复无 NATTEN 环境下轻量版局部注意力边界掩码偏移的问题（图像边缘会误看窗口外的远处像素），与官方邻域注意力语义保持一致；进度条同步改为「整图 VAE 编码/解码 + 47 层 DiT」共 49 步连续回报，显存不足或超大图仍自动回退 1024 px 分块。设置页高级参数说明同步注明整图 VAE 策略。

**v1.7.17** 将 **Kandinsky 轻量版（Flash 2B）**替换为官方 **Kandinsky-ImageSR-2.0-INT8-ConvRot（4B INT8 ConvRot）**，与 ComfyUI 模板使用的量化模型一致：模型中心卡片、工作台模型按钮、设置页说明与关于卡片统一更名为「Kandinsky INT8」，成品命名使用 `原图文件名_KandinskyINT8_<倍率>`；下载器支持同一模型混合下载「基础 4B 仓库的配置 / VAE」与「INT8 ConvRot 仓库的量化 DiT 权重」，5 个文件固定 SHA-256 校验，ModelScope 与 hf-mirror 线路均已验证；运行时依赖新增 `comfy-kitchen>=0.2.42,<1`，旧版已装运行时会保留 PyTorch 并在首次使用 INT8 模型时自动补装该量化组件；推理进程识别 ConvRot 权重后走 `load_quantized_pipeline`，保留 1× / 2× / 4×、重建强度、切块重叠与图块进度回报。升级时旧配置里的 `precision=kandinsky_flash` 与倍率自动迁移到 `kandinsky_int8`，历史成品记录仍按「Kandinsky 轻量版」显示；旧 Flash 模型目录不会被自动删除。实测 384×512→1536×2048 6 个图块推理约 15.6 秒（RTX 5070 Ti，含加载 21.8 秒），画质明显优于 Flash 2B 并接近 4B BF16。

**v1.7.21** 全面统一 `UHDStudio` 命名：GitHub 仓库、本地项目文件夹、安装器文件（`installer\UHDStudio.iss`）、安装包（`UHDStudio-Setup-<版本>.exe`）与源码包（`UHDStudio-<版本>-Source.zip`）、Python 包目录（`src\uhd_studio` / `uhd_studio`）、应用类名、用户数据目录（`%LOCALAPPDATA%\UHDStudio`）以及环境变量前缀（`UHDSTUDIO_*`）全部由旧命名迁移为 `UHDStudio`；模型名称（VOSR 2.0、VOSR2 轻量版/标准版）保持不变。

**v1.7.20** 优化界面拖拽缩放卡顿：Tk 的 `TkTopLevel` / `TkChild` 窗口类此前带有 `CS_HREDRAW | CS_VREDRAW` 重绘标志，拖动窗口边缘时 Windows 会在每一帧重绘全部可见子窗口（界面控件较多的页面达 100–260 个），实测扩宽时帧间隔约 35.5 ms（约 28fps）。现启动时为当前进程清除这两个窗口类的整窗重绘标志，Tk 与 CustomTkinter 仍在控件尺寸变化时正常自绘，拖拽扩宽帧间隔稳定在 16.1 ms（60fps），页面布局仍在松手后一次性重排，不产生残影或黑块。

**v1.7.19** 三项更新：① **修复安装包缺失 `onnxruntime-directml` 组件**：`build.ps1` 构建前强制校验构建环境已安装 `onnxruntime-directml` 且包含 `DmlExecutionProvider`，PyInstaller 以 `--collect-all onnxruntime` 完整收集 ONNX Runtime 及其 DirectML 运行时，构建后自动校验 `onnxruntime.dll`、`DirectML.dll`、`onnxruntime_providers_shared.dll` 与 `onnxruntime_pybind11_state.pyd` 均已进入产物，全新安装即可运行 Real-ESRGAN、4x-UltraSharp V2 与 VOSR2 等 ONNX 模型。② **新增中英文切换**：设置页「界面外观 → 界面语言」支持中文 / English，保存后自动重启界面生效（正在运行的任务不被打断）；覆盖侧栏、工作台、模型中心、任务队列、处理记录、设置及主要状态/错误提示，模型名与推理设备名同步翻译，「1 档可选」、剩余时间等动态文案也能按当前语言显示。③ **首次安装默认路径**：模型目录默认 `D:\UHDStudio\models`，自定义输出目录默认 `%USERPROFILE%\Pictures\UHDStudio\OUT`（旧配置已有路径保留不变）。

**v1.7.18** 优化 **Kandinsky INT8（4B INT8 ConvRot）**推理速度：ConvRot 线性层不再被强制走 eager 参考实现，改为按显卡架构探测并启用 comfy-kitchen CUDA 内核（不支持的显卡/内核自动回退 eager）；Kandinsky 自注意力改走 Diffusers 原生 cuDNN SDPA 后端；已烘焙的调制表路径去掉逐层 BF16→FP32→BF16 往返拷贝，DiT 主循环保持在激活精度内计算。同图 384×512→1536×2048（6 个图块，RTX 5070 Ti）实测重建耗时由 15.6 秒降至约 6.3 秒，含运行时就绪的总耗时由 21.8 秒降至约 12.5 秒；1×/2× 重建均约 1.9 秒；与 1.7.17 成品对比 PSNR 约 45.4 dB，画质保持一致。
