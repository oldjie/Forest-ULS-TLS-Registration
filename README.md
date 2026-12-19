# Forest ULS–TLS Registration

将森林场景的地基激光雷达（TLS）点云配准到机载激光雷达（ULS）坐标系。输入一对以米为单位的点云，输出一个 4×4 刚体变换矩阵。整个流程在 CPU 上运行，无需训练权重。

地基扫描通常能看到树干侧面，机载扫描则以林冠为主。两侧点密度和可见区域差异很大。默认流程先在俯视图上搜索水平位移和航向角，再用多尺度 ICP 求解六自由度位姿。可选的精修模块利用树干、枝条、局部表面和三维占用分布提供额外约束。

## 安装

在仓库根目录执行以下命令。建议使用 Python 3.10–3.12 和独立虚拟环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

测试使用合成点云，不需要下载数据。

## 配准一对点云

支持 LAS、LAZ 和形状为 `(N, 3)` 的 NumPy 数组文件。第一个文件为源点云，第二个文件为目标点云。

```bash
forestreg tls.laz uls.laz -o transform.txt
```

默认假设两侧 Z 轴均朝上，横滚角和俯仰角差异较小。若姿态差异较大，可用 `--fpfh` 增加三维特征匹配候选。若已有初值，可用 `--initial` 跳过全局搜索。两者互斥。

```bash
forestreg tls.laz uls.laz --fpfh --refine -o coarse_to_fine.txt
forestreg tls.laz uls.laz --initial transform.txt --refine --occupancy -o refined.txt
```

初值与输出均为原始坐标系下的空格分隔文本矩阵，最后一行为 `0 0 0 1`。对列向量有 **p_uls = R p_tls + t**。对每行一个点的 NumPy 数组，可直接使用以下写法。

```python
import numpy as np

T = np.loadtxt("transform.txt")
xyz = np.load("tls.npy")
aligned = xyz @ T[:3, :3].T + T[:3, 3]
np.save("aligned.npy", aligned)
```

## 方法

1. **采样与坐标处理**。分块读取 LAS/LAZ，在 TLS 的 8 cm 和 ULS 的 10 cm 体素内保留最接近格心的实际回波。分别减去点云质心，求解后按 `t_world = c_uls + t_local - R @ c_tls` 恢复平移。
2. **全局搜索**。将垂直高度跨度和对数点数投影到俯视栅格，每隔 10° 旋转源点云，通过 FFT 相关峰估计水平位移。用低分位高程差初始化垂直位移。可选的 FPFH 分支使用两种尺度和多次 RANSAC 生成候选。
3. **多尺度 ICP**。依次使用 60、30、15 cm 体素，以 Huber 损失抑制较大的点到平面残差。每轮按双向近邻距离对候选排序，分别统计不同高度层的匹配程度，减小密集区域对排序的影响。
4. **线与面精修**（`--refine`）。在 45 cm 和 90 cm 邻域内做主成分分析，保留两个尺度上方向一致且线性度高的结构。将点到直线的残差投影到两个正交方向，迭代求解刚体增量。随后用 TLS 回波估计面元法向和置信度，按法向与切向设置不同的距离尺度，使用 L-BFGS-B 优化 ULS 观测点在面元模型下的似然。
5. **空间块校正**（`--occupancy`）。在目标坐标系中选取空间块，通过三维体素相关为每块提取多个位移峰。随机采样候选并迭代重加权，估计多个空间块共同支持的刚体修正。支持不足时保留原位姿。

精修候选还需改善双向几何评分才会被采用。该评分使用参与配准的点云，无法独立证明绝对位姿精度。对于低重叠、重复林分或地形差异明显的场景，建议检查叠加后的树干截面和地面高程。程序即使在误匹配时也可能输出合法矩阵。

## 实现与资源

| 模块 | 功能 |
| --- | --- |
| [pipeline.py](forestreg/pipeline.py) | 串联各阶段、筛选候选并恢复原始坐标 |
| [registration.py](forestreg/registration.py) | 俯视图相关、FPFH、ICP 和双向评分 |
| [lines.py](forestreg/lines.py) | 多尺度线特征与点到线优化 |
| [surfel.py](forestreg/surfel.py) | 面元建模、似然及解析梯度 |
| [occupancy.py](forestreg/occupancy.py) | 局部三维相关与刚体一致性估计 |

本仓库提供单对点云的通用实现。全局检索与候选筛选经过简化，未包含历史实验的逐场景策略、四折空间留出和半体素偏移复核。分块读取后仍需在内存中合并采样点、建立近邻索引。大范围点云建议先裁剪到可能重叠的区域，确认默认流程后再启用精修。

可使用 [ForestReg 数据集](https://huggingface.co/datasets/lewisciro66/ForestReg) 中同一场景的 TLS 和 ULS 文件。相关论文为 [Benchmarking ULS-TLS Point Cloud Registration Algorithms in Forest Environments](https://doi.org/10.1109/TGRS.2025.3569061)。本仓库不分发点云或预训练模型。

项目代码采用 [MIT 许可证](LICENSE)。[Open3D](https://www.open3d.org/)、[SciPy](https://scipy.org/)、[NumPy](https://numpy.org/)、[laspy](https://laspy.readthedocs.io/) 及外部数据遵循各自的许可条款。
