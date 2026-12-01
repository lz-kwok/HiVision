# 🌟 EasyVision

<div align="center">

![Tauri 2](https://img.shields.io/badge/Tauri-2.x-24C8DB?style=for-the-badge&logo=tauri&logoColor=white)
![YOLO26](https://img.shields.io/badge/Ultralytics-YOLO26-00C9A7?style=for-the-badge&logo=yolo&logoColor=black)
![RF-DETR](https://img.shields.io/badge/Transformer-RF--DETR-FF6F00?style=for-the-badge&logo=pytorch&logoColor=white)
![Google MediaPipe](https://img.shields.io/badge/Google-MediaPipe-4285F4?style=for-the-badge&logo=google&logoColor=white)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX_Runtime-WebGPU%2FWasm-005CED?style=for-the-badge&logo=onnx&logoColor=white)
![Whisper](https://img.shields.io/badge/ASR-Faster--Whisper-black?style=for-the-badge&logo=openai&logoColor=white)
![React 18](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![TypeScript 5](https://img.shields.io/badge/TypeScript-5.x-3178C6?style=for-the-badge&logo=typescript&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

<p align="center">
  <b>下一代端侧自进化多模态 AI 视觉感知、交互与实时微调桌面系统</b><br>
  <i>Next-Gen Self-Evolving Edge AI Vision, Multimodal Interaction & Real-Time Fine-Tuning Studio</i>
</p>

[English](#-english-overview) | [简体中文](#-项目全景与愿景) | [快速上手](#-快速上手) | [核心架构](#%EF%B8%8F-技术栈与架构) | [微调工作台](#-自进化增量微调工作台)

</div>

---

## 🎬 交互演示与实录

<div align="center">
  <img src="docs/demo-preview.gif" alt="EasyVision Demo Preview" width="85%" style="border-radius: 12px; box-shadow: 0 8px 32px rgba(0,0,0,0.4);" />
</div>

> 📺 **完整高画质实操演示视频**：内置于 [`docs/demo.mp4`](docs/demo.mp4)。
> 本地体验支持口播语音驱动、SOT 目标自动追踪捕获、新类别（如玩具玩偶）快速标定训练与 0 重启热重载即时生效。

---

## 📖 项目全景与愿景

传统边缘视觉检测系统长期受困于三个核心痛点：
1. **模型类别固化**：COCO 80 类无法涵盖现实中无穷无尽的专属定制物体（如个性手办、特定工件、自研产品、桌面随身小物件）；
2. **训练链路繁冗断层**：通常需手动录制视频、抽帧、在外部标注工具打标、转格式、上传至 GPU 服务器离线训练数小时、再转换模型部署，**无法在交互现场即学即用**；
3. **交互割裂**：操作依赖鼠标键盘反复点按，缺乏与 3D 手势骨骼与语音意图的自然多模态融合。

**EasyVision** 重新定义了**端侧多模态视觉计算与自进化交互**的标准范式：
- 采用 **Tauri 2 + Rust** 超轻量宿主容器，结合 **WebGPU / SIMD Wasm** 硬件加速，实现百 FPS 级的纯离线端侧推理；
- 首创**「标定 -> 亚像素视觉追踪抓拍 -> 增量微调 -> 热重载上线」**全流程闭环自进化工作台（Annotation & Fine-Tuning Studio），现场仅需 **30~60 秒**，无需重启客户端，即可让 AI 视觉模型掌握全新的现实目标；
- 原生融合 **YOLO26 + RF-DETR Transformer** 竞技场模型矩阵、**MediaPipe 21 点手部与 478 点面部网格**、单右手卡尺平移双模态标定手势、以及 **Web Speech + 本地 Faster-Whisper** 离线降级语音控制。

---

## ✨ 核心特性

### 1. ⚔️ 多模型端侧竞技场 (Multi-Model Arena View)
- **多模型同台竞技**：支持单屏沉浸视觉检测与**左右分屏竞技场模式（Arena Mode）**，在真实场景中直观对比各检测器的预测框、时延与置信度：
  - **Ultralytics YOLO26 系列**（`yolo26n` / `yolo26s`）：新一代端侧 SOTA 目标检测模型，WebGPU 加速下推理仅需 8~18ms。
  - **RF-DETR Nano**（`rfdetr_nano`）：基于 Transformer 架构的前沿实时检测器，为密集遮挡与复杂长尾场景提供更稳健的注意力上下文。
  - **Google MediaPipe Tasks**：预置经典轻量级检测器（`EfficientDet-Lite0/Lite2`、`SSD MobileNet V2`），秒级无感降级。
- **动态性能标牌 (Performance HUD)**：动态显示检测帧率 (FPS)、端侧推理耗时 (ms) 及硬件委托执行后端（`WebGPU` 或 `Wasm SIMD`）。

### 2. 🧬 自进化增量微调工作台 (Incremental Fine-Tuning Studio)
无需搭建云端 GPU 集群，直接在桌面客户端内实现目标全生命周期自闭环演进：
1. **单点种子框定**：支持鼠标框选或手势隔空标定初始目标；
2. **自适应抓拍采集**：启动高帧率视觉追踪抓拍指定样本数（如 30~50 帧不同姿态）；
3. **样本集质检画廊**：集成类别过滤选择器、大图灯箱预览（带坐标框重合校验）以及类别防误触安全删除（`DELETE /api/classes/<cname>`）；
4. **后台增量极速微调**：轻量级后台进程自动执行迁移学习与自适应 Epoch 微调，动态导出至本地 ONNX；
5. **0 重启热重载 (Hot-Reloading)**：模型导出完成瞬间，前端无感更新推理 Session，立即开始高置信度识别新物体！

### 3. 🎯 SOT + MOT 混合双轨追踪自动标定引擎
- **Fast Hybrid SOT (单目标视觉追踪器)**：
  - 创新融合 **BGR 3 通道核心区域 (74% 前景) + HSV 颜色空间直方图反向投影**，抗光照突变能力提升 40%；
  - 内置 **2D 亚像素二次极值拟合 (Sub-Pixel Quadratic Peak Interpolation)** 与速度惯性自回归预测，在目标平移、旋转与尺度变化中保持高精居中；
  - 采用**二进制 JPEG 直传通信协议**（`/api/tracker/update`），追踪单帧网络与计算总耗时 **< 10ms**；
  - 抓拍数量达到设定上限后，种子框自动渐隐淡出，不留冗余视觉残留。
- **Ultralytics YOLO26 MOT (多目标多色动态跟踪)**：
  - 后端深度整合 `OC-SORT` 与 `ByteTrack` 多目标关联追踪算法（`/api/mot/track`）；
  - **多目标专属色谱映射**：每个被追踪的目标均分配独立的视觉识别色框与标签徽章（`TARGET_PALETTE`）；
  - 支持直接点击锁定指定 `Track ID`，实现大动态位移下的零漂移连续抓拍与批量自动标注。

### 4. ✋ 双模态单手标定隔空手势控制器 (Dual-Mode Gesture Controller)
为脱离键鼠的自由标定设计，基于单手手势几何拓扑实现微米级尺寸标定与空间移动：
- **卡尺尺寸调节模式 (Caliper Size Mode)**：
  - 右手拇指与食指呈「捏合/卡尺」开合形态，动态拉伸选框的宽或高；
  - 具有**轴向独占性判定**与 **1 秒静止自动锁定机制**，防止调整时误抖；
- **相对平移拖拽模式 (Index Drag Mode)**：
  - 仅伸出食指（拇指自然收拢），以食指指尖为 1:1 相对位移矢量平移候选框，指尖回缩或静止 1 秒自动锁定锚点；
- **双手交接自适应**：单手手持物体进入采集区时，系统自动识别并由另一侧空手接管控制器，杜绝操作冲突。

### 5. 🎙️ 语音智能控制与离线 Whisper 自愈降级 (Dual-Engine Speech)
- **在线 Web Speech API**：默认采用高响应度浏览器原生语音识别，支持「开始抓拍」、「停止跟踪」、「切换模型」、「重置选框」等中文语音指令解析。
- **本地 Faster-Whisper 离线自愈兜底**：
  - 当检测到公网连接中断或浏览器语音识别异常时，系统自动无缝降级至本地 Python 运行的 `faster-whisper-base` 离线模型；
  - 纯前端自主实现的 16kHz WAV 重采样低开销编码器（`wavEncoder.ts`），流式录制即时上传，实现真正的 **100% 离线脱网运行**。

### 6. 💎 VisionOS 极客磨砂玻璃交互 (Frosted-Glass Glassmorphism UI)
- 界面全面拥抱 VisionOS 风格的高级半透明磨砂毛玻璃材质（`backdrop-blur-md`）；
- 屏幕右侧浮动控制面板、底部竞技场多模型切换 Dock、右上角手势识别状态 HUD 与实时训练遥测终端（`TRAINER TELEMETRY`）和谐共生，信息层次分明且不遮挡主视频流。

### 7. 🔍 静态图单框分割计数与端侧模型蒸馏飞轮 (Static Visual Counter & Cut-Paste Distillation)
- **单框即搜与高精度实例分割**：支持上传本地图片、`Ctrl+V` 粘贴截图或一键抓取摄像头定格帧。仅需框选 1 个目标，后端 **SAM 2.1 Tiny + 2×2 重叠切片 FastSAM + DINOv2 掩码池化密集特征** 引擎即可自动匹配并分割全图同类目标，实时输出像素级分割掩码、编号框、中心计数点与总数 HUD。
- **高抗干扰特征算法**：融合 `INTER_AREA` 核心内部特征池化、**6×6×6 联合 3D CIE Lab 色彩与明度签名**、**自动双通道背景原型对比抑制**以及 **Mask-IoU + Box-IoU 双重 NMS**，有效抑制背景网格与异形干扰。
- **交互式精修与全能导出**：支持 0ms 实时相似度阈值滑块、补画 `+正样本` 覆盖多姿态、点击误检框 `×` 剔除 `-负样本`，并支持导出带分割掩码的 PNG 标注图与 JSON 盘点报告。
- **SAM 掩码 Cut-Paste 裂变 → 60 FPS 端侧蒸馏**：
  - 点击 **「掩码裂变 40 张 + 蒸馏 YOLO26」**，系统自动利用 SAM 2.1 分割掩码抠取羽化前景并执行 Telea 背景修复（Inpainting），在本地裂变合成 40 张随机旋转、缩放、光照扰动与防重叠遮挡的合成训练集；
  - 自动触发 YOLO26n 增量微调并 **0 重启热重载** 至主界面 WebGPU 引擎，直接将静态图零样本识别能力蒸馏为 **60 FPS 实时视频流检测模型**。

---

## 🛠️ 技术栈与架构

### 1. 技术选型表

| 层次划分 | 技术选型 | 说明与优势 |
|:---|:---|:---|
| **宿主客户端** | [Tauri 2](https://v2.tauri.app/) (Rust) | 超轻量级本地客户端，安装包小、冷启动快、系统内存占用仅 ~40MB |
| **前端交互层** | React 18 + TypeScript 5 | 高性能状态驱动、严格类型定义、组件解耦 |
| **构建与样式** | Vite 6 + Tailwind CSS | 秒级 HMR 模块热替换、模块化原子样式、深色磨砂玻璃 UI |
| **端侧 AI 推理** | [ONNX Runtime Web](https://onnxruntime.ai/) | WebGPU 硬件张量加速引擎，自动向下回退多线程 SIMD Wasm |
| **感知算法库** | [@mediapipe/tasks-vision](https://ai.google.dev/edge/mediapipe)<br>[@mediapipe/tasks-audio](https://ai.google.dev/edge/mediapipe) | 21 点手部骨骼、478 点面部 3D 网格、手势分类 HUD 与音频分析 |
| **SOTA 检测矩阵**| Ultralytics YOLO26 / RF-DETR Nano | 前沿实时检测器，单模型 ONNX 端侧高效并发 |
| **本地训练引擎** | Python 3.11 + PyTorch + OpenCV | 嵌入式自愈训练服务（Port 8765），执行 SOT/MOT 追踪、数据抓拍与增量微调 |
| **离线语音转写** | Faster-Whisper (OpenAI) | 本地离线 ASR 语音模型，脱网指令解析即时响应 |

### 2. 系统核心数据流架构

```mermaid
flowchart TD
    subgraph Client["EasyVision 桌面客户端 (Tauri 2 + React 18)"]
        Cam["摄像头采集 (60 FPS)"] --> Canvas["离屏渲染与画布合成"]
        Cam --> MP["Google MediaPipe 视觉引擎"]
        Cam --> ONNX["ONNX Runtime Web (WebGPU)"]
        
        MP --> Hand["21 点手势骨骼 & 空间标定手势识别"]
        MP --> Face["478 点面部网格与五官气泡"]
        
        ONNX --> Arena["竞技场推理: YOLO26 / RF-DETR"]
        Hand --> GestureCtrl["卡尺开合调大小 / 食指平移拖拽框"]
        
        Voice["麦克风输入"] --> ASR_Switch{"Web Speech API 可用?"}
        ASR_Switch -->|"是"| OnlineASR["在线即时语音识别"]
        ASR_Switch -->|"否"| WavEnc["前端 16kHz WAV 编码器"]
        WavEnc --> OfflineASR["本地 Faster-Whisper 兜底"]
        
        GestureCtrl --> BoundingBox["候选目标种子框"]
    end

    subgraph Server["本地自进化训练引擎 (Python 3.11 Daemon :8765)"]
        BoundingBox -->|"1. 初始化追踪"| SOT_Init["/api/tracker/init"]
        Cam -->|"2. 二进制 JPEG 视频帧 (时延低于 10ms)"| SOT_Update["/api/tracker/update (BGR+HSV 亚像素拟合)"]
        SOT_Update -->|"3. 高精度位置反馈"| BoundingBox
        SOT_Update -->|"4. 自动抓拍样本集"| Dataset["本地样本集存储与增强"]
        
        Dataset --> FineTune["YOLO26 迁移学习增量微调"]
        FineTune --> ExportONNX["导出 yolo26n_custom.onnx"]
    end

    ExportONNX -->|"5. 零重启热重载通知"| ONNX
```

---

## 🚀 快速上手

### 环境要求

- **操作系统**：Windows 10/11 (x64) 或 macOS / Linux
- **Node.js**：`>= 18.0.0`
- **Rust 工具链**：`>= 1.77.0`（用于编译 Tauri 2 原生桌面程序）
- **Python 环境**：Python 3.10 / 3.11（用于本地训练与 SOT 追踪后台，建议使用独立 venv）
- **GPU 驱动**：支持 DirectX 12 / Vulkan / Metal 以开启最高性能 WebGPU 加速

### 1. 源码克隆与前端依赖安装

```bash
git clone https://github.com/lz-kwok/mediapipe-desktop.git
cd mediapipe-desktop

# 安装前端运行依赖
npm install
```

### 2. 配置本地 Python 训练环境

推荐将虚拟环境与依赖缓存严格隔离于指定存储盘（如 `J:\Cache`），避免污染 C 盘：

```bash
# 创建并激活虚拟环境（以 Windows PowerShell 为例）
python -m venv J:\Cache\venvs\mediapipe_env
J:\Cache\venvs\mediapipe_env\Scripts\Activate.ps1

# 安装微调与追踪核心依赖
pip install ultralytics opencv-python faster-whisper onnx onnxruntime torch torchvision
```

### 3. 一键启动本地开发与交互

#### 方式 A：启动 Tauri 桌面客户端（推荐）
```bash
npm run tauri dev
```
> 💡 **提示**：启动时，系统内置的 Vite 插件会自动检测并智能拉起后台 Python 训练引擎（运行于 `127.0.0.1:8765`），实现端侧与后端的一键协同。

#### 方式 B：轻量级浏览器调试模式
```bash
# 窗口 1：单独启动后台训练服务
npm run trainer

# 窗口 2：启动前端 Web 服务
npm run dev
```
在现代浏览器中访问 `http://localhost:1420` 即可直接体验完整功能。

### 4. 生产二进制打包

运行以下指令将编译高度优化的原生可执行文件（`.msi` / `.exe`）：
```bash
npm run tauri build
```
打包生成的可分发文件将位于 `src-tauri/target/release/bundle/`。

---

## 📂 项目结构全景

```text
mediapipe-desktop/
├── docs/                             # 项目演示静态资源与实操视频
│   ├── demo.mp4                      # 完整功能演示实录视频
│   ├── demo-preview.gif              # README 动态演示动图
│   └── poster.jpg                    # 视频封面图
├── public/
│   └── models/                       # 纯离线预置端侧 AI 模型与引擎
│       ├── hand_landmarker.task      # MediaPipe 21 点手部骨骼模型
│       ├── face_landmarker.task      # MediaPipe 478 点面部 3D 网格模型
│       ├── gesture_recognizer.task   # MediaPipe 手势分类识别模型
│       ├── efficientdet_lite0.tflite # 轻量级备用检测模型
│       ├── yolo26n.onnx              # Ultralytics YOLO26 Nano 基础模型
│       ├── yolo26s.onnx              # Ultralytics YOLO26 Small 高精模型
│       ├── yolo26n_custom.onnx       # 增量自进化微调产出的定制目标模型
│       ├── rfdetr_nano.onnx          # 前沿 Transformer 架构目标检测模型
│       └── wasm/                     # MediaPipe 核心 SIMD Wasm 二进制运行时
├── src/
│   ├── components/                   # React UI 组件
│   │   ├── CameraView.tsx            # 核心视频流捕获、离屏渲染与分屏竞技场
│   │   ├── RightControlPanel.tsx     # 悬浮磨砂玻璃综合控制台与微调工作台入口
│   │   ├── GestureHUD.tsx            # 右上角手势识别状态与历史记录面板
│   │   ├── AnnotationModal.tsx       # 自进化微调工作台弹窗（画廊、抓拍、训练遥测）
│   │   ├── StaticCounterModal.tsx    # 静态图单框分割计数与 Cut-Paste 蒸馏工作室
│   │   └── FloatingPill.tsx          # 底部多模型竞技场快捷切换胶囊
│   ├── hooks/                        # 业务逻辑与状态驱动 Hooks
│   │   ├── useCamera.ts              # 硬件摄像头枚举、动态开流与镜像管理
│   │   ├── useMediaPipe.ts           # MediaPipe 多视觉管线主循环与引擎协同
│   │   └── useAudioTranscriber.ts    # 语音听写主调度（Web Speech + Whisper 兜底）
│   ├── utils/                        # 核心算法与数学工具库
│   │   ├── drawing.ts                # 亚像素级几何连线、多色目标色谱、发光气泡与 EMA 消抖
│   │   ├── gestureBoxController.ts   # 单手卡尺拉伸与食指拖拽双模态手势状态机
│   │   ├── yoloDetector.ts           # YOLO26 ONNX WebGPU 推理管线与 NMS 筛选
│   │   ├── rfDetrDetector.ts         # RF-DETR Transformer 检测器端侧推理适配
│   │   ├── voiceCommandParser.ts     # 自然语音控制指令模式匹配器
│   │   └── wavEncoder.ts             # 纯前端 16kHz 单声道 WAV 降采样重采样音频编码器
│   ├── App.tsx                       # 应用根组件与全局状态管理
│   ├── main.tsx                      # 前端挂载入口
│   └── index.css                     # 全局样式与 Tailwind 毛玻璃视觉配置
├── src-tauri/                        # Tauri 2 原生 Rust 容器
│   ├── Cargo.toml                    # Rust 依赖声明
│   ├── tauri.conf.json               # 客户端窗口尺寸、CSP 与系统权限声明
│   └── src/lib.rs                    # Rust 后台进程监控与系统接口
├── trainer/                          # Python 本地自进化训练、静态图分割匹配与跟踪服务
│   ├── server.py                     # SOT/MOT 追踪、静态图匹配蒸馏接口、增量训练与 Whisper 服务
│   ├── static_matcher.py             # SAM 2.1 + FastSAM + DINOv2 掩码池化与背景对比抑制匹配引擎
│   ├── cutpaste_synthesizer.py       # SAM 掩码羽化抠图、Telea 背景修复与 Cut-Paste 合成增广引擎
│   └── start_trainer.ps1             # 独立隔离运行环境一键启动脚本
├── package.json                      # 项目前端依赖与 NPM Scripts
├── vite.config.ts                    # Vite 6 构建配置与训练服务自愈插件
└── README.md                         # 项目中文与英文说明文档
```

---

## 🎮 交互指南与控制清单

### 1. 悬浮磨砂控制面板操作说明

| 控件模块 | 功能描述 | 状态与效果 |
|:---|:---|:---|
| **📷 摄像头与镜像** | 动态枚举系统物理摄像头与切换画面镜像 | 即时生效，支持多路输入设备热切换 |
| **✋ 骨骼关键点** | 开启/关闭 21 点手部 3D 骨骼连线 | 彩色指关节发光连线，支持双手交叉捕获 |
| **✌️ 手势识别 HUD**| 开启右上角悬浮手势 HUD | 识别点赞、比心、剪刀手、握拳等分类及滚屏历史 |
| **👤 3D 面部网格** | 开启面部拓扑追踪 | 支持五官轮廓（Contour）与 478 点全 3D 拓扑网格切换 |
| **🏷️ 多色目标框** | 开启目标识别跟随标牌 | 多目标专属配色框，支持中英文双语名称对照与置信度跟随 |
| **⚔️ 竞技场模式** | 开启左右分屏双模型 PK | 左侧主检测器 vs 右侧对比模型（FPS 与时延同台对比） |
| **🔬 微调工作台** | 打开自进化微调工作室窗口 | 启动种子框追踪、批量样本抓拍、一键增量训练 |
| **🎯 静态图计数** | 打开静态图视觉匹配与计数窗口 | 单框触发 SAM 2.1 分割计数、阈值精修与 Cut-Paste 蒸馏 |
| **🎙️ 语音控制** | 开启实时音频监听与指令解析 | 语音触发拍照、开始/停止追踪、切换模型引擎 |

### 2. 隔空手势标定技巧 (Gesture Controls)

- **卡尺开合（调节大小）**：伸出食指与拇指成卡尺状，间距拉大选框变宽/高，间距缩小编小；保持静止 1 秒自动锁定。
- **食指平移（移动选框）**：仅伸出食指（拇指回缩贴紧手掌），指尖在空间中移动，选框 1:1 同向跟随平移；食指回缩贴拢或静止 1 秒自动锁定。
- **自动手部交接**：单手拿着待检测物体放入摄像头前，只需用另一只空闲手做出手势，系统会自动识别并无缝交接控制权。

---

## 🌐 English Overview

**EasyVision** is a bleeding-edge desktop system for **real-time on-device multimodal AI perception, interactive visual tracking, and self-evolving incremental fine-tuning**.

### Key Highlights
- **Engine Arena**: Side-by-side split-screen comparison between **Ultralytics YOLO26** and **RF-DETR Nano Transformer** with sub-15ms WebGPU latency.
- **Fast Hybrid SOT Tracking**: 3-channel BGR core + HSV color histogram backprojection with 2D sub-pixel quadratic peak interpolation for sub-10ms binary tracking.
- **Ultralytics YOLO26 MOT**: Embedded `OC-SORT` and `ByteTrack` trackers with distinct color bounding boxes (`TARGET_PALETTE`) and click-to-lock zero-drift continuous burst labeling.
- **Self-Evolving Loop**: Bounding-box selection $\to$ automated motion burst capture $\to$ on-device fine-tuning $\to$ zero-restart hot-reloading within 60 seconds.
- **Dual-Mode Gesture Controller**: Caliper pinch resizing and single-finger displacement drag with 1-second auto-lock and seamless hand handoff.
- **Offline Whisper Fallback**: Web Speech API with seamless failover to local `faster-whisper-base` via a pure-frontend 16kHz WAV streaming encoder.
- **Static Visual Counter & Mask-Driven Distillation**: One-shot instance segmentation & counting (`SAM 2.1 Tiny` + `2×2 Tiled FastSAM` + `DINOv2` interior mask-pooled matching + `3D CIE Lab` & background contrastive suppression), featuring interactive +/- exemplar refinement and one-click **SAM Mask Cut-Paste synthesis** that distills a single static photo into a 60 FPS hot-reloaded `YOLO26n` edge detector.
- **VisionOS Glassmorphism**: Sleek frosted-glass floating docks, gesture HUDs, and live telemetry consoles.

---

## 🤝 参与贡献

我们极其欢迎来自开源社区的代码贡献、Bug 报告与特性建议！
1. Fork 本仓库并克隆到本地
2. 创建您的专属特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交代码变更 (`git commit -m 'feat: Add some AmazingFeature'`)
4. 推送分支到 GitHub (`git push origin feature/AmazingFeature`)
5. 开启一个 Pull Request

---

## 📄 开源许可证

本项目采用 [MIT License](LICENSE) 开源许可协议。保留所有技术架构与代码权利，欢迎自由商用与深度二开。
