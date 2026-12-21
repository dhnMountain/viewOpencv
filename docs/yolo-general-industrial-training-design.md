# YOLO 通用训练与工业场景设计

> 2026-12-21。目标：把应用内「标注 → 训练 → 使用」从只支持 **检测框** 扩展成
> **任务通用、数据通用、流程统一** 的工业视觉训练平台，同时给出可在工业环境落地的
> 场景全景。参考 Ultralytics、Cognex、Anomalib(PatchCore) 公开资料（见文末）。

## 1. 核心结论

- **"通用训练"不是训练一个万能模型**，而是同一套界面/数据/训练/部署流程，支持多种任务类型；
  每个具体场景 = 一个数据集 + 一个模型（从 COCO 预训练权重微调）。
- 通用性来自四层：
  1. **任务通用**：detect / segment / classify / pose / OBB /（可选）anomaly
  2. **数据通用**：框、多边形、关键点、旋转框、整图标签都能录入与管理
  3. **训练通用**：按数据集任务自动选基础权重、数据导出格式、指标口径
  4. **产出统一**：训练完自动导出 ONNX + sidecar → 模型库 → 对应推理算子 + 命中规则
- 工业上 YOLO 给不了 mm 级的精密测量（需要标定+几何/3D），也做不了 OCR 本身；
  常用范式是 **YOLO 粗定位/分类 → ROI 裁剪 → 现有测量、色度、OCR、匹配算子精检**。

## 2. 任务类型 × 工业用途

| 任务 | 标注方式 | 基础权重 | 推理算子 | 典型输出 / 判定 | 工业典型场景 |
|---|---|---|---|---|---|
| **检测 detect** | 矩形框 | `yolo11n.pt` | `yolo_detect`（已有） | `count/best/classes/boxes`；有缺陷即 NG，或与装配清单数量比对 | 划痕/裂纹/污渍/缺件/错件/异物/漏装；计数；安全帽、反光衣、人员闯入 |
| **分割 segment** | 多边形（≥3 点） | `yolo11n-seg.pt` | 新增 `yolo_seg` | 掩膜 + `area`、长宽、缺陷占比；面积阈值判定 | 裂纹长度/面积、污渍范围、异形轮廓、接触/重叠工件的实例分离计数、焊缝/胶路/涂布区域 |
| **分类 classify** | 整图打类（无需画框） | `yolo11n-cls.pt` | `yolo_cls`（已有） | `class` + `confidence`，与期望类别比对 | 正反面、有无、良品/不良品初筛、材质/表面等级、AOI 误报复核 |
| **姿态 pose** | 关键点（模板定义 kpt 名）+ 框 | `yolo11n-pose.pt` | 新增 `yolo_pose` | 关键点坐标 → 角度/距离/位置关系；角度阈值判定 | 拨杆/开关角度、锁扣闭合、连接器引脚弯曲、风扇/旋钮方向、人员作业姿态（工效/安全） |
| **旋转框 OBB** | 旋转矩形（中心+宽高+角度） | `yolo11n-obb.pt` | 新增 `yolo_obb` | 旋转框 + `cx/cy/w/h/angle`，给抓取/纠偏 | 斜放的长条件/线缆、倾斜标签、字符行方向、晶圆/电子元件、包装箱/包裹朝向 |
| **异常检测 anomaly**（可选，无监督） | 只标 OK/NG（训练只用 OK） | PatchCore(Anomalib) | 新增 `yolo_anomaly` 或独立算子 | 异常分数 + 热力图 + OK/NG | 缺陷样本极少、新产品试产、手机玻璃/织物/药片/金属件表面；"只给良品就能上线" |
| 跟踪 track（视频） | — | `yolo11n.pt` + 跟踪器 | 视频管线 | 轨迹计数、逐帧复核 | 传送带件数、缺件漏检、跨帧确认 |

### 场景 → 任务选择建议

- 缺陷**位置和类别**都重要 → detect（快、稳、易上手）
- 缺陷是**不规则形状**、要量**面积/长度** → segment
- 只关心**整件 OK/NG、正反面、类型** → classify（最省标注成本）
- 需要**角度、姿态、拿取坐标** → pose / OBB / detect+中心点
- **没缺陷样本**、只有良品 → anomaly（无监督）

## 3. 行业场景全景

| 行业 | 检测/分割 | 分类 | 定位/姿态/OBB | 备注 |
|---|---|---|---|---|
| 3C 电子 / 手机 | 外壳划痕、脏污、崩边、玻璃裂纹、错装漏装、polarity 错位 | 良品/不良、机型识别 | 屏幕/盖板方向、标签歪斜 | 高速 ≥10 件/秒，需高帧率 |
| PCB / PCBA / 半导体 | 元件缺失/偏移/立碑、焊点少锡虚焊、崩角、晶圆颗粒 | AOI 误报复核 | 字符行/条码方向、晶圆倾斜 | 常与 AOI 串联过滤误报 |
| 汽车 / 焊装 / 零部件 | 焊缝缺陷、漆面颗粒/色差、轮辋/注塑件划伤、漏装螺栓 | 零件等级 | 车身/车门抓取姿态、装配到位 | 与机器人、PLC、MES 联动 |
| 锂电 / 光伏 | 极片颗粒、划痕、暗斑、隔膜褶皱、电池外壳划伤、光伏电池隐裂 | 电芯外观等级 | 极片/电芯堆叠定位、极耳方向 | 漏检代价极高，要求漏检率极低 |
| 钢铁 / 金属加工 | 钢带/铝板/卷材表面划痕、氧化皮、压痕、焊管焊缝 | 表面等级 | 长条缺陷 OBB 角度 | 高速、强反光；需专光源 |
| 纺织 / 薄膜 / 皮革 | 孔洞、断经、褶皱、污点、花纹缺陷 | 瑕疵类型 | 缺陷形态 OBB | 纹理表面，PatchCore 异常检测常用 |
| 食品 / 饮料 | 包装漏封、封口夹料、异物、破损 | 品类识别 | 液位、瓶盖歪斜（检测/OBB） | 卫生环境、不锈钢防护 |
| 医药 / 医疗器械 | 泡罩缺粒、破损、胶囊外观、装量、标签错漏 | 良品/不良 | 标签位置、批号区域定位（+OCR） | 合规追溯，GMP |
| 物流 / 仓储 | 包裹检测、破损、分隔、堆垛缺件 | 盒型/包裹类型 | 包裹朝向 OBB、抓取点 | 与分拣路径联动 |
| 建筑施工 / 矿山 / 铁路 / 电力 | 安全帽/反光衣/越界/攀爬、设备缺陷、皮带异物 | 场景分类 | 人员姿态、设备朝向 | YOLO 已在这些领域有成熟案例 |
| 通用装配防错 | 保险丝/继电器/螺钉/连接器/线束有无、颜色顺序 | 装配体 OK/NG | 拨杆/锁扣角度、引脚弯曲 | 与装配清单计数比对，漏装即 NG |

### 常见判定模式（推理侧）

1. **数量规则**：`count == 清单数量` 才 OK（缺件/多件）；`count > 0 → NG`（划痕/异物）
2. **类别规则**：`class == 期望类`（正反面、机型）；指定 `classFilter` 只看某类
3. **置信度阈值**：`best >= conf`，按误检/漏检代价调阈值
4. **几何规则**：分割 `area/长度`、关键点夹角、OBB 角度 超限 → NG
5. **坐标输出**：`boxes[].cx/cy`（已有）→ 机器人抓取/纠偏；OBB 加 `angle`

## 4. 当前实现与目标差距

已实现（M1）：数据集/类别/图片/框标注 CRUD；画框标注；`yolo_detect` 训练（`base=yolo11n.pt`）；
`yolo_detect`/`yolo_cls` 推理；自动导出 ONNX + sidecar；模型库；用模型建方案。
**缺口**：数据集没有任务类型概念；标注只有框；worker 只导 detect；推理只有 detect/cls；
模型评估/版本对比简单。

## 5. 通用化改造设计

### 5.1 数据模型

`dataset.meta.json` 增加：

```json
{ "task": "detect", "kptNames": [], "splitVal": 0.2 }
```

`task ∈ {detect, segment, classify, pose, obb, anomaly}`。标注 JSON 按任务扩展：

| task | labels/<uid>.json |
|---|---|
| detect（兼容现有） | `{"boxes":[{"cls":0,"x":..,"y":..,"w":..,"h":..}]}` |
| segment | `{"polygons":[{"cls":0,"points":[[x,y],...]}]}` |
| obb | `{"obbs":[{"cls":0,"cx":..,"cy":..,"w":..,"h":..,"angle":..}]}` |
| pose | `{"boxes":[{...,"kpts":[[x,y,2],...]}]}`（kpt 数与 `kptNames` 一致） |
| classify | `{"classId": 0}`（单标签；可选 `classIds` 多标签） |
| anomaly | 不存框；`{"ok": true}`（训练只用 OK，NG 仅用于验证） |

兼容：detect 现有接口与数据不需要迁移；旧数据集默认 `task=detect`。

### 5.2 标注工作区（DatasetWorkspace.vue）

- 新建数据集时选「任务类型」；任务决定工具栏与画布交互：
  - detect：现有拖拽画框 / 移动 / 8 点缩放
  - segment：点击加顶点，双击/回车闭合，显示顶点/边；选中可拖点；也可拖拽快速出凸包近似
  - obb：拖拽画旋转框 + 旋转手柄
  - pose：先画框，再按顺序点关键点（右侧列出 `kptNames` 与实际坐标）
  - classify：隐藏画布，改为每个图片的一排类别按钮/快捷键（按类别直接标注）
  - anomaly：每图只需「OK/NG」按钮；训练只喂 OK，NG 仅用于验证
- 校验与数据集健康度：
  - 类别存在且样本数均衡（某类 < 5 张给警告）
  - 已标注率、无标注图（可当背景负样本）
  - 框最小尺寸、度数越界自动裁剪
  - 重复图片（感知哈希）；可做训练/验证集分层切分

### 5.3 训练 worker（tools/yolo_train_worker.py）

- 任务 → 导出格式映射：
  - detect：`cls cx cy w h`
  - segment：`cls x1 y1 x2 ...`（多边形≥3 点，按坐标归一化）
  - obb：`cls x1 y1 ... x4 y4`（四角点顺时针，归一化）
  - pose：`cls cx cy w h` + `kx ky kv ...`；data.yaml 写 `kpt_shape: [n,3]` 与 `flip_idx`
  - classify：目录结构 `train/<类名>/xxx.jpg`、`val/<类名>/xxx.jpg`（无需 labels）
  - anomaly：不导出 YOLO；走 PatchCore 训练流程（见 5.6）
- 基础权重按任务自动匹配：`yolo11n.pt / -seg.pt / -cls.pt / -pose.pt / -obb.pt`
  （后续可切 `yolo26n*`：NMS-free、CPU 更快，Ultralytics 称 CPU 延迟较 YOLO11n 低 37%–43%）
- 超参：epochs、imgsz、batch、device、模型尺寸(n/s/m/l/x)；小样本建议预训练 + 冻结/低 lr
- 指标：
  - detect/seg/obb/pose：mAP50、mAP50-95、P/R、每类 AP
  - classify：top1/top5 acc、每类混淆
- 导出：ONNX static (dynamic=False, nms=False)，sidecar 加 `task`、`classes`、`labels`、
  `kptNames`、`imgsz`、`metrics`、`datasetId`、`createdAt`。

### 5.4 推理算子（backend/src/engine/ops_ai.h）

复用现有 `yolo_detect` 的 letterbox/解码框架（`buildYoloBlob` 等），按后处理分叉：

| 算子 | 输出去处 stats | 绘制 |
|---|---|---|
| `yolo_detect`（已有） | count/best/classes/boxes[cx,cy] | 框 + 标签 |
| `yolo_seg`（新增） | 掩膜/多边形、`area`、`maxArea`、`areaRatio`、boxes | 半透明掩膜 + 轮廓 |
| `yolo_obb`（新增） | 旋转框 `angle/cx/cy/w/h`、count、classes | 旋转矩形 + 角度标记 |
| `yolo_pose`（新增） | `kpts`（像素坐标）、矩形框、count | 框 + 骨架连线/关键点 |
| `yolo_cls`（已有） | `class/confidence/expected/hit` | 文字叠加 |
| `yolo_anomaly`（后续） | `score/heatmap` | 热力图叠加 |

前端 `ParamPanel`：按节点的算子过滤模型任务；`PreviewPanel` 叠加 masks/OBB/关键点渲染。

### 5.5 模型库与评估

- 模型项元数据：`task`、`datasetId`、`metrics`、`createdAt`、`labels`、`imgsz`
- 模型库页签：按任务筛选、显示指标、对比多个模型、删除
- 训练完成对话框：指标卡（按任务不同）+ 「用此模型创建方案」

### 5.6 无监督异常检测（可选任务 anomaly）

- 训练：仅 OK 样本，`anomalib` 的 PatchCore（wide_resnet50_2，coreset 采样、最近邻距离）
  → 保存特征库/内存模型 + `threshold`（由 OK 样本分数分布得出）
- 推理：异常分数 + 像素级热力图 → 阈值判 OK/NG；可在 ONNX 导出或独立 Python 服务/算子调用
- 适用：缺陷样本稀缺、试产阶段；对光照敏感 → 固定光源/遮罩、定位对齐预处理

## 6. 路线图（建议）

| 阶段 | 内容 | 优先级 |
|---|---|---|
| **P0 现在** | 任务字段 + 标注模式框架（detect 先行兼容）+ 任务感知的 worker/模型 sidecar | 必修 |
| **P1 最快收益** | classify（整图打标 + 训练 + 模型库）、segment（多边形标注 + yolo_seg 推理/掩膜） | 高 |
| **P2** | OBB、pose（关键点标注 + 角度/骨架渲染）、每类指标 + 混淆矩阵 | 中 |
| **P3** | anomaly（PatchCore，良品训练）、模型对比/回滚、COCO/YOLO 数据集导入导出、SAM 辅助标注 | 中 |
| **P4 部署** | ONNX Runtime / OpenVINO / TensorRT / RKNN 导出，任务化（RK3568 等边缘） | 按需 |

## 7. 边界与工程注意事项

- **样本决定上限**：YOLO 学习数据里的外观，不是规则阈值；每类缺陷要有样本，正常品当负样本。
- **小目标/大图**：高分辨率或切图推理（imgsz 加大 / 滑窗）；微小缺陷需要微距、光源。
- **长尾与不平衡**：每类至少数十张起；错分代价决定阈值；持续回流现场 NG 图迭代。
- **光照/反光/透明**：先光学（光源、偏振、遮光罩），再算法；固定机位与标定。
- **许可证**：Ultralytics 为 AGPL-3.0 或企业授权；商业闭源交付需评估 License。
- **与 3D 结合**：高度/体积/平面度等需 3D 相机；2D YOLO 负责外观与定位。
- **精度指标口径**：mAP 是公开数据集口径，不等于产线检出率；上线前用产线样本测漏检/过杀。

## 8. 参考来源（2026-12 检索）

- Ultralytics《用于缺陷检测的计算机视觉》《用于装配件和标签的 AI 视觉检测》:
  https://www.ultralytics.com/zh/solutions/computer-vision-in-manufacturing/defect-detection
  https://ultralytics.com/zh/solutions/computer-vision-in-manufacturing/visual-inspection
- Ultralytics 制造业视觉: https://www.ultralytics.com/zh/solutions/ai-in-manufacturing
- Ultralytics 电池制造计算机视觉: https://www.ultralytics.com/zh/blog/battery-manufacturing-is-being-reinvented-by-computer-vision
- Ultralytics YOLO26 新特性（NMS-free、ProgLoss+STAL、CPU 提速）:
  https://ultralytics.com/zh/news/ultralytics-redefines-state-of-the-art-vision-ai-with-yolo26
- Cognex 机器视觉系统类型与用途 / 缺陷检测 / 行业方案:
  https://www.cognex.com/zh-cn/tools-and-resources/starter-guides/machine-vision/types-of-machine-vision-systems
  https://www.cognex.com/zh-cn/applications/automated-defect-detection
  https://cognex.com/en/industries
- Anomalib PatchCore 无监督缺陷检测（正常样本建模）参考:
  https://sensecraft.seeed.cc/ai-lab/zh/projects/industrial-parts-qc-patchcore
- 工业视觉应用综述（2D/3D、行业场景）:
  https://www.gongkong.com/Info/202607/1214.html
- 基于 YOLOv11 的轴孔装配位姿（分割 + 姿态）:
  https://lib.git.edu.cn/articlesearch/web_searchingDetail?id=2031621063621
