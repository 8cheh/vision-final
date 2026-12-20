# 水下数字识别与门框测距

## 大致说明

从 [AquaVision 水下视觉采集](https://green-leaf-55cb.ovo-wxy07.workers.dev/) 获取水下画面，用 YOLO11n 定位并识别 0～9。6 和 9 的牌面下方有下划线，标注时保留这一特征。数据按采集会话整段划分为 `train` / `val` / `test`，推理视频单独录制。

数字模型训练使用 `imgsz=960`，关闭左右翻转和随机擦除，避免破坏数字朝向和下划线。最终评估与推理固定 `imgsz=1280`。选做部分检测门框，并估计光轴深度 `Z` 和水平角 `theta`。

## 项目结构

```text
data.yaml                 # 数字数据集配置
dataset/                  # 数字 YOLO 数据与划分
scripts/                  # 采集、划分、训练、评估、推理
reports/                  # 统计、曲线、混淆矩阵、错误案例
weights/                  # digits_best.pt、gate_best.pt
outputs/                  # 数字推理视频
optional_gate/            # 门框检测、测距、方位角与结果
videos/raw/               # 原始采集视频
```

原始数据和采集视频较大，未放入仓库时放到 `dataset/images/`、`dataset/labels/`、`optional_gate/dataset/images/`、`optional_gate/dataset/labels/` 和 `videos/raw/`。

## 训练结果

数字模型 `weights/digits_best.pt`，独立测试集 167 张，`imgsz=1280`，置信度 0.25，IoU 匹配 0.5：

| 指标 | 数值 |
| --- | ---: |
| Precision | 0.961 |
| Recall | 0.958 |
| mAP50 | 0.964 |
| mAP50-95 | 0.840 |

| 数字 | GT | 正确 | 错分类 | 漏检 | 误检 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 27 | 27 | 0 | 0 | 1 |
| 1 | 28 | 28 | 0 | 0 | 0 |
| 2 | 14 | 13 | 0 | 1 | 1 |
| 3 | 26 | 25 | 1 | 0 | 2 |
| 4 | 25 | 24 | 0 | 1 | 2 |
| 5 | 23 | 23 | 0 | 0 | 1 |
| 6 | 26 | 24 | 2 | 0 | 1 |
| 7 | 22 | 22 | 0 | 0 | 1 |
| 8 | 26 | 25 | 0 | 1 | 2 |
| 9 | 29 | 28 | 0 | 1 | 0 |

6 与 9 互混为 0。验证集 `imgsz=1280`：Precision 0.981，Recall 0.992，mAP50 0.990，mAP50-95 0.873。

门框模型 `weights/gate_best.pt`，独立测试集 52 张：Precision 0.973，Recall 0.999，mAP50 0.994，mAP50-95 0.993。

主验收视频：`outputs/digit_infer_demo.mp4`。门框推理视频：`optional_gate/outputs/gate_infer_a.mp4`、`optional_gate/outputs/gate_infer_b.mp4`。
