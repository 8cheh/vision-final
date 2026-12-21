# 水下数字识别与门框测距

本项目使用 [AquaVision 水下视觉采集网站](https://green-leaf-55cb.ovo-wxy07.workers.dev/) 获取视觉素材，训练用于定位和识别数字 **0～9** 的 YOLO 模型，并完成可选门框检测、深度估计和水平角计算。

- 仓库：<https://github.com/8cheh/vision-final>
- 数字模型：[`weights/digits_best.pt`](weights/digits_best.pt)
- 门框模型：[`weights/gate_best.pt`](weights/gate_best.pt)

## 交付概览

| 内容 | 交付物 |
| --- | --- |
| 数据集与划分 | [`data.yaml`](data.yaml)、[`dataset/split_report.json`](dataset/split_report.json)、[`reports/dataset_stats.md`](reports/dataset_stats.md) |
| 数字标注示例 | [`reports/label_examples/`](reports/label_examples/) |
| 数字训练配置与曲线 | [`reports/train/digits_args.yaml`](reports/train/digits_args.yaml)、[`reports/train/digits_results.png`](reports/train/digits_results.png) |
| 数字评估与对比 | [`reports/eval/digits_test_summary.json`](reports/eval/digits_test_summary.json)、[`reports/eval/digits_test_confusion_matrix.png`](reports/eval/digits_test_confusion_matrix.png)、[`reports/compare/digits_imgsz.json`](reports/compare/digits_imgsz.json) |
| 错误分析 | [`reports/error_analysis.md`](reports/error_analysis.md) |
| 数字推理视频 | [`outputs/digit_infer_demo.mp4`](outputs/digit_infer_demo.mp4)、[`outputs/digit_infer_a.mp4`](outputs/digit_infer_a.mp4)、[`outputs/digit_infer_b.mp4`](outputs/digit_infer_b.mp4) |
| 门框选做成果 | [`optional_gate/camera_params.md`](optional_gate/camera_params.md)、[`optional_gate/outputs/gate_infer_a.mp4`](optional_gate/outputs/gate_infer_a.mp4)、[`optional_gate/outputs/gate_infer_b.mp4`](optional_gate/outputs/gate_infer_b.mp4) |

## 1. 素材获取与数据集

数字素材使用仿真下视相机采集，包含清水、青绿、弱光和浑浊画面，以及不同高度、左右偏移、倾角和多数字同时出现的场景。采集时沿黄绳多次往返，因此会覆盖近景、中距和小目标。

- 数字图像尺寸：`1280 x 720`
- 数字类别：`0～9`
- `6` 和 `9` 的标注框覆盖整张号牌，并保留牌面下方用于区分二者的下划线。
- 按采集会话划分 `train`、`val`、`test`；同一会话中的相似画面不会跨集合。
- 最终推理视频使用单独录制的素材，不参与训练、验证和测试。
- 在原有 5 个训练会话之外，只追加 `digit_train_06` ~ `digit_train_15`。验证集和测试集保持不变。

```bash
python scripts/collect_digits.py --frames-only
python scripts/collect_digits.py --extra-train
python scripts/build_dataset.py
```

| 集合 | 图片数 | 标注框数 | 多数字图片 | 负样本 |
| --- | ---: | ---: | ---: | ---: |
| Train | 1786 | 2518 | 733 | 120 |
| Val | 168 | 248 | 74 | 8 |
| Test | 167 | 246 | 73 | 8 |

完整逐类统计见 [`reports/dataset_stats.md`](reports/dataset_stats.md)。标注质量示例位于 [`reports/label_examples/`](reports/label_examples/)；其中 [`qa_digit_6.jpg`](reports/label_examples/qa_digit_6.jpg) 和 [`qa_digit_9.jpg`](reports/label_examples/qa_digit_9.jpg) 展示了下划线保留情况。

门框数据按采集会话划分：

| 集合 | 图片数 | 门框框数 |
| --- | ---: | ---: |
| Train | 384 | 780 |
| Val | 26 | 54 |
| Test | 52 | 108 |

## 2. 环境安装

推荐使用独立虚拟环境：

```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate

python -m pip install -r requirements.txt
python -m playwright install chrome
```

项目默认使用 CPU；如本机具备可用 GPU，可将命令中的 `--device cpu` 修改为对应设备。

## 3. 模型训练

### 数字检测

最终方案使用 `YOLO11n`：

```bash
python scripts/train.py \
  --data data.yaml \
  --model yolo11n.pt \
  --epochs 40 \
  --batch 8 \
  --imgsz 960 \
  --device cpu \
  --project runs/train \
  --name digits_yolo11n_v3 \
  --workers 4 \
  --patience 15 \
  --fliplr 0 \
  --flipud 0 \
  --degrees 10 \
  --mosaic 0.5 \
  --erasing 0.0 \
  --cls 1.0 \
  --close-mosaic 10
```

参数选择：

- `YOLO11n`：参数量与计算量较小，适合 CPU 训练和视频推理。
- `imgsz=960`：原图为 `1280 x 720`；第一轮使用 `640` 时小号牌会被进一步缩小，影响 `5/3`、`6/8` 和下划线识别。
- `batch=8`：兼顾 CPU 内存占用与训练速度。
- `epochs=40`、`patience=15`：配合预训练权重和早停；本次训练跑满 40 epoch，约 8.73 小时，最佳权重来自第 39 轮。
- `fliplr=0`：左右翻转可能破坏数字朝向及 `6/9` 的区分特征。
- `erasing=0`：避免随机擦除去掉 `6/9` 下方的下划线。
- `degrees=10`、`mosaic=0.5`、`cls=1.0`：覆盖号牌倾角，降低小目标过度缩放，并提高分类损失权重。

第一轮对照方案使用 `imgsz=640`、`fliplr=0.5`、`erasing=0.4`、`mosaic=1.0`；验证集 mAP50 为 `0.843`，`5` 的召回为 `0.391`，`6` 的 mAP50 为 `0.440`。

- 训练曲线：[reports/train/digits_results.png](reports/train/digits_results.png)
- 完整训练配置：[reports/train/digits_args.yaml](reports/train/digits_args.yaml)
- 最终权重：[weights/digits_best.pt](weights/digits_best.pt)

### 门框检测

```bash
python scripts/train.py \
  --data optional_gate/dataset/data.yaml \
  --model yolo11n.pt \
  --epochs 30 \
  --batch 8 \
  --imgsz 640 \
  --device cpu \
  --project optional_gate/runs/train \
  --name gate_yolo11n
```

门框为单类、目标较大，沿用 `imgsz=640` 和默认增强。门框验证集指标为 Precision `0.997`、Recall `1.000`、mAP50 `0.995`、mAP50-95 `0.994`。

- 最终权重：[weights/gate_best.pt](weights/gate_best.pt)
- 训练曲线：[optional_gate/reports/train/gate_results.png](optional_gate/reports/train/gate_results.png)

## 4. 验证集对比与独立测试

### 输入尺寸对比

方案在独立测试集评估前确定：

```bash
python scripts/compare.py \
  --weights weights/digits_best.pt \
  --data data.yaml \
  --variable imgsz \
  --values 640 960 1280 \
  --device cpu \
  --out runs/compare/digits_val
```

| 输入尺寸 | Precision | Recall | mAP50 | mAP50-95 | CPU 耗时 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 0.996 | 0.988 | 0.985 | 0.904 | 44.4 ms/张 |
| 960 | 0.996 | 0.999 | 0.995 | 0.960 | 76.7 ms/张 |
| 1280 | 0.997 | 0.996 | 0.989 | 0.945 | 117.0 ms/张 |

对照数据位于 [`reports/compare/digits_imgsz.json`](reports/compare/digits_imgsz.json)。`960` 的 mAP50 和 mAP50-95 更高；按最终工作点置信度 `0.25`、IoU 匹配 `0.5` 复查验证集时，`1280` 为漏检 1、误检 1，`960` 为漏检 1、误检 9。最终推理和评估固定使用 `imgsz=1280`。

### 独立测试集

```bash
python scripts/evaluate.py \
  --weights weights/digits_best.pt \
  --data data.yaml \
  --split test \
  --imgsz 1280 \
  --conf 0.25 \
  --iou-match 0.5 \
  --device cpu \
  --out runs/eval/digits_test
```

逐类统计使用置信度阈值 `0.25`、IoU 匹配阈值 `0.5`。

独立测试集共 167 张，Precision `0.983`，Recall `0.981`，mAP50 `0.976`，mAP50-95 `0.932`，CPU 约 `122 ms/张`。

| 数字 | GT | 正确 | 错分类 | 漏检 | 误检 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 27 | 27 | 0 | 0 | 0 |
| 1 | 28 | 28 | 0 | 0 | 0 |
| 2 | 14 | 13 | 0 | 1 | 1 |
| 3 | 26 | 26 | 0 | 0 | 0 |
| 4 | 25 | 24 | 0 | 1 | 1 |
| 5 | 23 | 23 | 0 | 0 | 0 |
| 6 | 26 | 26 | 0 | 0 | 1 |
| 7 | 22 | 22 | 0 | 0 | 0 |
| 8 | 26 | 25 | 0 | 1 | 2 |
| 9 | 29 | 29 | 0 | 0 | 0 |

重点检查结果：错分类为 `0`；`6→9` 和 `9→6` 均为 `0`。漏检和误检主要来自贴边残牌，以及 `digit_test_01_0027.jpg` 的标注框偏移。

- 完整逐类统计：[reports/eval/digits_test_summary.json](reports/eval/digits_test_summary.json)
- 混淆矩阵：[reports/eval/digits_test_confusion_matrix.png](reports/eval/digits_test_confusion_matrix.png)
- 错误案例与改进：[reports/error_analysis.md](reports/error_analysis.md)
- 测试集错例：[reports/error_analysis/test_1280/](reports/error_analysis/test_1280/)

验证集使用相同参数时，Precision `0.997`、Recall `0.996`、mAP50 `0.989`、mAP50-95 `0.945`；逐类重点结果为 `5=23/23`、`6=26/26`、`9=21/21`。

门框独立测试集共 52 张，Precision `0.973`、Recall `0.999`、mAP50 `0.994`、mAP50-95 `0.993`。评估命令：

```bash
python -c "from ultralytics import YOLO; YOLO('weights/gate_best.pt').val(data='optional_gate/dataset/data.yaml', split='test', imgsz=640, conf=0.25, device='cpu')"
```

门框评估产物位于 [`optional_gate/reports/eval/`](optional_gate/reports/eval/)。

## 5. 完整推理视频

数字推理：

```bash
python scripts/infer_video.py \
  --weights weights/digits_best.pt \
  --source videos/raw/digit_infer_demo.webm \
  --out outputs/digit_infer_demo.mp4 \
  --imgsz 1280 --conf 0.25 --device cpu

python scripts/infer_video.py \
  --weights weights/digits_best.pt \
  --source videos/raw/digit_infer_a.webm \
  --out outputs/digit_infer_a.mp4 \
  --imgsz 1280 --conf 0.25 --device cpu

python scripts/infer_video.py \
  --weights weights/digits_best.pt \
  --source videos/raw/digit_infer_b.webm \
  --out outputs/digit_infer_b.mp4 \
  --imgsz 1280 --conf 0.25 --device cpu
```

主验收视频覆盖数字 `0～9`，每类包含近景、中距或高处小目标画面，并展示多个数字同时出现的场景。视频画面保留检测框、数字类别和置信度。

可播放链接：

- [主演示视频](https://github.com/8cheh/vision-final/blob/main/outputs/digit_infer_demo.mp4)
- [推理视频 A](https://github.com/8cheh/vision-final/blob/main/outputs/digit_infer_a.mp4)
- [推理视频 B](https://github.com/8cheh/vision-final/blob/main/outputs/digit_infer_b.mp4)

抽查帧位于 [`reports/video_samples/`](reports/video_samples/)。

门框推理：

```bash
python optional_gate/infer_gate.py \
  --weights weights/gate_best.pt \
  --source videos/raw/gate_infer_a.webm \
  --out optional_gate/outputs/gate_infer_a.mp4 \
  --imgsz 640 --conf 0.25 --device cpu

python optional_gate/infer_gate.py \
  --weights weights/gate_best.pt \
  --source videos/raw/gate_infer_b.webm \
  --out optional_gate/outputs/gate_infer_b.mp4 \
  --imgsz 640 --conf 0.25 --device cpu
```

门框视频画面显示位置、置信度、深度 `Z` 和水平角 `theta`。

- [门框推理视频 A](https://github.com/8cheh/vision-final/blob/main/optional_gate/outputs/gate_infer_a.mp4)
- [门框推理视频 B](https://github.com/8cheh/vision-final/blob/main/optional_gate/outputs/gate_infer_b.mp4)
- 相机参数与近似假设：[optional_gate/camera_params.md](optional_gate/camera_params.md)
- 抽查帧：[optional_gate/reports/video_samples/](optional_gate/reports/video_samples/)

深度使用相机焦距和门框名义尺寸估计：宽度计算 `Z = fx × 1.5 / w`，高度计算 `Z = fy × 1.2 / h`；水平角为 `theta = atan((u-cx)/fx)`，向右为正。当前推理使用宽高估计值的平均值作为展示深度，并记录两个方向的估计值。

## 6. 项目目录

```text
data.yaml                         # 数字数据集配置
dataset/                          # 数字标注、划分与统计
scripts/                          # 数据构建、训练、评估、推理
reports/                          # 曲线、混淆矩阵、统计、错例与视频抽查
weights/                          # 数字与门框最终权重
outputs/                          # 数字推理视频及逐帧统计
optional_gate/                    # 门框数据、训练、评估、推理与参数说明
videos/raw/                       # 原始采集视频（未提交到仓库）
```

## 7. 大文件与放置说明

仓库保留模型权重、评估报告、推理视频和抽查帧。原始采集数据和视频未直接提交；重新运行完整流程时，请按以下结构放置：

- 数字图像与标注：`dataset/images/`、`dataset/labels/`
- 门框图像与标注：`optional_gate/dataset/images/`、`optional_gate/dataset/labels/`
- 原始采集视频：`videos/raw/`

虚拟环境、缓存、训练运行目录、密钥和原始媒体均已在 [`.gitignore`](.gitignore) 中排除。
