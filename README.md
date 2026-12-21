# 水下数字识别与门框测距

从 [AquaVision 水下视觉采集](https://green-leaf-55cb.ovo-wxy07.workers.dev/) 获取画面，训练 YOLO 模型定位并识别 0～9，并完成门框检测、深度和水平角估计。

仓库：https://github.com/8cheh/vision-final

## 素材获取与划分

- 数字场地使用下视相机，沿黄绳采集 10 块号牌。号牌顺序可打乱，倾角和左右位置会变化。
- 6 和 9 的牌面下方有下划线，标注框覆盖整张号牌，保留这一特征。
- 采集时覆盖不同高度、左右偏移、清水 / 青绿 / 弱光 / 浑浊，以及同一画面中的多个数字。
- 按采集会话整段划分 `train` / `val` / `test`，同一会话的画面不跨集合。
- 最终推理视频单独录制，不参与训练、验证和测试划分。
- 在原有 5 个训练会话之外，只追加 `digit_train_06` ~ `digit_train_15`。验证集和测试集保持不变。

```bash
python scripts/collect_digits.py --frames-only
python scripts/collect_digits.py --extra-train
python scripts/build_dataset.py
```

数字数据集统计见 `reports/dataset_stats.md`。当前划分为 train 1786 张 / 2518 框，val 168 张 / 248 框，test 167 张 / 246 框。标注示例见 `reports/label_examples/`，其中 `qa_digit_6.jpg`、`qa_digit_9.jpg` 保留了下划线。

门框素材与结果放在 `optional_gate/`。门框按会话划分为 train 384 张 / 780 框，val 26 张 / 54 框，test 52 张 / 108 框。

## 环境安装

```bash
python -m pip install -r requirements.txt
python -m playwright install chrome
```

当前训练在 CPU 上进行。若本机有可用 GPU，可把后续命令中的 `--device cpu` 改成对应设备。首次训练会自动下载 `yolo11n.pt`。

## 训练

数字模型最终方案：

```bash
python scripts/train.py --data data.yaml --model yolo11n.pt --epochs 40 --batch 8 --imgsz 960 --device cpu --project runs/train --name digits_yolo11n_v3 --workers 4 --patience 15 --fliplr 0 --flipud 0 --degrees 10 --mosaic 0.5 --erasing 0.0 --cls 1.0 --close-mosaic 10
```

选择理由：

- `YOLO11n`：参数量和计算量小，适合本机 CPU 训练和后续视频推理。
- `imgsz=960`：原图 1280×720，号牌中位宽度约 45 px。第一轮 `imgsz=640` 后号牌只剩二十像素左右，5/3、6/8 和下划线更难分。
- `batch=8`：在 CPU 内存和速度之间折中。
- `epochs=40`、`patience=15`：配合预训练权重和早停。本次跑满 40 epoch，约 8.73 小时，最佳权重来自第 39 轮。
- `fliplr=0`、`erasing=0`：左右翻转会破坏数字朝向，随机擦除可能去掉 6/9 下划线。
- `degrees=10`、`mosaic=0.5`、`cls=1.0`：覆盖号牌倾角，减弱 Mosaic 造成的进一步缩小，并提高分类损失权重。

第一轮对照命令：`imgsz=640`，默认 `fliplr=0.5`、`erasing=0.4`、`mosaic=1.0`。该轮验证集 mAP50 为 0.843，5 的召回 0.391，6 的 mAP50 为 0.440。

训练曲线：`reports/train/digits_results.png`。配置：`reports/train/digits_args.yaml`。最终权重：`weights/digits_best.pt`。

门框模型：

```bash
python scripts/train.py --data optional_gate/dataset/data.yaml --model yolo11n.pt --epochs 30 --batch 8 --imgsz 640 --device cpu --project optional_gate/runs/train --name gate_yolo11n
```

门框是单类、目标较大，沿用 `imgsz=640` 和默认增强。30 epoch 约 0.68 小时。验证集 best.pt：Precision 0.997，Recall 1.000，mAP50 0.995，mAP50-95 0.994。权重：`weights/gate_best.pt`。曲线：`optional_gate/reports/train/gate_results.png`。

## 评估与对比

验证集对比输入尺寸，方案在测试前确定：

```bash
python scripts/compare.py --weights weights/digits_best.pt --data data.yaml --variable imgsz --values 640 960 1280 --device cpu --out runs/compare/digits_val
```

| imgsz | Precision | Recall | mAP50 | mAP50-95 | ms/张 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 0.996 | 0.988 | 0.985 | 0.904 | 44.4 |
| 960 | 0.996 | 0.999 | 0.995 | 0.960 | 76.7 |
| 1280 | 0.997 | 0.996 | 0.989 | 0.945 | 117.0 |

960 的 mAP50 和 mAP50-95 更高。按最终工作点置信度 0.25、IoU 匹配 0.5 复查验证集时，1280 为漏检 1、误检 1；960 为漏检 1、误检 9。最终推理和评估固定 `imgsz=1280`。对比结果：`reports/compare/digits_imgsz.json`。

独立测试集评估：

```bash
python scripts/evaluate.py --weights weights/digits_best.pt --data data.yaml --split test --imgsz 1280 --conf 0.25 --iou-match 0.5 --device cpu --out runs/eval/digits_test
```

逐类统计使用置信度阈值 `0.25`、IoU 匹配阈值 `0.5`。

独立测试集 167 张：Precision 0.983，Recall 0.981，mAP50 0.976，mAP50-95 0.932。CPU 约 122 ms/张。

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

错分类为 0。6 与 9 互混为 0。漏检和误检主要来自贴边残牌，以及 `digit_test_01_0027.jpg` 的标注框偏移。混淆矩阵：`reports/eval/digits_test_confusion_matrix.png`。完整数字：`reports/eval/digits_test_summary.json`。

验证集 1280：Precision 0.997，Recall 0.996，mAP50 0.989，mAP50-95 0.945。5 为 23/23，6 为 26/26，9 为 21/21。

错误案例、原因和改进见 `reports/error_analysis.md`。测试集错例图在 `reports/error_analysis/test_1280/`。

门框独立测试：

```bash
python -c "from ultralytics import YOLO; YOLO('weights/gate_best.pt').val(data='optional_gate/dataset/data.yaml', split='test', imgsz=640, conf=0.25, device='cpu')"
```

测试集 52 张：Precision 0.973，Recall 0.999，mAP50 0.994，mAP50-95 0.993。曲线和预测拼图在 `optional_gate/reports/eval/`。

## 推理视频

```bash
python scripts/infer_video.py --weights weights/digits_best.pt --source videos/raw/digit_infer_demo.webm --out outputs/digit_infer_demo.mp4 --imgsz 1280 --conf 0.25 --device cpu
python scripts/infer_video.py --weights weights/digits_best.pt --source videos/raw/digit_infer_a.webm --out outputs/digit_infer_a.mp4 --imgsz 1280 --conf 0.25 --device cpu
python scripts/infer_video.py --weights weights/digits_best.pt --source videos/raw/digit_infer_b.webm --out outputs/digit_infer_b.mp4 --imgsz 1280 --conf 0.25 --device cpu
```

主验收视频覆盖 0～9，每类都有近景、中距和高处小目标，并包含多数字同框，例如 5/1/3。画面显示检测框、类别和置信度。抽查帧见 `reports/video_samples/infer_demo_sheet.jpg`。

可播放链接：

- [outputs/digit_infer_demo.mp4](https://github.com/8cheh/vision-final/blob/main/outputs/digit_infer_demo.mp4)
- [outputs/digit_infer_a.mp4](https://github.com/8cheh/vision-final/blob/main/outputs/digit_infer_a.mp4)
- [outputs/digit_infer_b.mp4](https://github.com/8cheh/vision-final/blob/main/outputs/digit_infer_b.mp4)

门框推理：

```bash
python optional_gate/infer_gate.py --weights weights/gate_best.pt --source videos/raw/gate_infer_a.webm --out optional_gate/outputs/gate_infer_a.mp4 --imgsz 640 --conf 0.25 --device cpu
python optional_gate/infer_gate.py --weights weights/gate_best.pt --source videos/raw/gate_infer_b.webm --out optional_gate/outputs/gate_infer_b.mp4 --imgsz 640 --conf 0.25 --device cpu
```

画面显示门框位置、置信度、深度 `Z` 和水平角 `theta`。样例帧见 `optional_gate/reports/video_samples/`。贴近镜头时，单根红杆偶发被框成大门框，深度会明显偏小。

可播放链接：

- [optional_gate/outputs/gate_infer_a.mp4](https://github.com/8cheh/vision-final/blob/main/optional_gate/outputs/gate_infer_a.mp4)
- [optional_gate/outputs/gate_infer_b.mp4](https://github.com/8cheh/vision-final/blob/main/optional_gate/outputs/gate_infer_b.mp4)

## 目录说明

```text
data.yaml
dataset/                  # 数字 YOLO 数据与划分
scripts/                  # 采集、划分、训练、评估、推理
reports/                  # 统计、标注示例、错误分析、曲线和对比
weights/                  # digits_best.pt、gate_best.pt
outputs/                  # 数字推理视频
optional_gate/            # 门框检测、测距与方位角
videos/raw/               # 原始采集视频
```

## 大文件放置

仓库保留训练权重和推理视频。原始数据和采集视频较大，未直接放入仓库。本地已有这些文件；若从仓库重新运行训练或推理，请放到：

- `dataset/images/`、`dataset/labels/`
- `optional_gate/dataset/images/`、`optional_gate/dataset/labels/`
- `videos/raw/`

## 相机参数

门框测距使用的焦距、主点和近似假设见 `optional_gate/camera_params.md`。
