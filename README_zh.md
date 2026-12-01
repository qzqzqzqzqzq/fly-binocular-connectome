<p align="center"><a href="./README.md">English</a> | <strong>简体中文</strong></p>

# 果蝇双目连接组视觉

本项目基于 **MaleCNS v1.0** 果蝇视叶连接组（99,188 个神经元、1,239 万条有向边），通过漏积分动力学和岭分类读出进行静态数字识别、双目 3D 运动判断和深度解码。Three.js 交互演示展示五个独立测试样本的刺激、复眼输入和网络活动。

<p align="center"><img src="./assets/hero_demo.gif" alt="双目 3D 演示"></p>

[在线 3D 交互演示](https://qzqzqzqzqzq.github.io/fly-binocular-connectome/) · [核心结果](#核心结果) · [实验图解](#实验图解) · [复现](#复现)

## 核心结果

| 测试任务 | 真实有符号连接组 | 原始像素 | 右眼单目 | 跨半球断连 | 去除抑制符号 |
|---|---:|---:|---:|---:|---:|
| 静态 MNIST（5A） | **98.23%** | **85.91%** | 97.87% | 98.32% | 86.17% |
| 双目 3D 深度（5B） | **78.00%** | 72.075% | **55.70%** | 77.375% | 77.70% |

数据取自 5A 的 `summary.json`（`ridge[].test_accuracy`）和 5B 的 `accuracies.csv`（`depth_test`）。各连接组模型对照采用 ρ = 1.5。5B 像素基线使用双眼所有帧。断连组移除跨半球边，保留双眼输入和两侧读出。去抑制符号组对有符号权重取绝对值。在同为右侧读出的深度对照中，完整连接为 72.05%，断连为 55.70%。

## 实验图解

### 六边形小眼采样与双目映射

每只眼在六边形格点上采样刺激，并将采样值送到对应的 L1/L2 输入。

![双目六边形输入映射](./assets/binocular_mapping.png)

### 跨半球断连与权重符号对照

对照实验分别改变跨半球连边和权重符号。损伤图对比右眼遮挡和加噪声条件下的读出。

![右眼受损对照](./assets/damage_comparison.png)
![静态 MNIST 对照](./assets/static_comparison.png)

### 三维双目运动序列

五种运动轨迹分别生成左右眼输入，深度读出分为近、中、远三档。

![双目运动输入序列](./assets/sample_stereo_clips.png)

## 复现

```text
src/       建图、动力学、基准实验和本地推理服务
docs/      静态网页入口及五个预计算样本
assets/    图表与演示 GIF
```

运行 `python -m http.server 8000 --directory docs`，打开 `http://127.0.0.1:8000/` 播放五个样本。显示几何和神经活动采用量化值，预测和分类得分来自原始岭分类器。果蝇外形为示意模型，点云基于变换后的连接组坐标。

本地推理使用 Python 3.11，通过下方命令安装依赖。训练脚本使用 CUDA，请安装适合本机的 CUDA 版 PyTorch 2.5.1 和 TorchVision 0.20.1，并为重新生成的数组预留数十 GB 空间。

从 [MaleCNS v1.0 下载页](https://male-cns.janelia.org/download/)获取以下三个 Feather 表，放入 `data/raw/`。MNIST 由脚本按需下载。

- `body-annotations-male-cns-v1.0-minconf-0.5.feather`
- `body-neurotransmitters-male-cns-v1.0.feather`
- `connectome-weights-male-cns-v1.0-minconf-0.5.feather`

```sh
python -m pip install -r requirements.txt
python src/build_right_optic_lobe.py
python src/build_binocular_optic_lobe.py
python src/run_stage5a_binocular_static.py
python src/run_stage5b_binocular_3d.py
python src/serve_stage5b_binocular_3d_story.py
```

打开 `http://127.0.0.1:8003/` 使用本地推理。如果已有生成好的输入和模型，将环境变量 `FLY_RESEARCH_ROOT` 设为该实验目录，再运行最后一条命令。服务将几何审计写入当前代码仓库的 `results/`。

## 致谢

感谢 Janelia FlyEM 和 MaleCNS v1.0 的贡献者公开 [MaleCNS 连接组](https://male-cns.janelia.org/)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。感谢 [Flyvis](https://github.com/TuragaLab/flyvis) 提供基于连接组约束的视觉建模思路。样本刺激使用 Yann LeCun、Corinna Cortes 和 Christopher J. C. Burges 提供的 [MNIST](https://yann.lecun.com/exdb/mnist/) 数字。Three.js 和 OrbitControls 随附其 [MIT 许可证](./docs/THREE-LICENSE.txt)。

*说明：部分数据处理流程和 Three.js 可视化代码使用了 AI 辅助编程工具。*
