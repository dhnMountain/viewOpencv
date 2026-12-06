# Vision Node

节点式 OpenCV 视觉应用：**Electron + Vue 3 + Element Plus + Vue Flow** 前端，**C++17 + OpenCV 5.0** 后端。
后端直采图片 / 视频，OpenCV 单步算子封装为节点，拖拽串成流水线，逐帧串行处理并实时回显。

## 现在能做什么

- 通过画布上的**数据源节点**载入**图片**或**视频**（播放 / 暂停 / 单步 / 拖动进度 / 循环）
- 从左侧算子库**拖拽或双击**添加节点，自动接到链尾；连线可手改（单入单出校验）
- 节点卡片上**直接调参**（滑块），右侧面板调全部参数；改参 70ms 去抖后热更新
- 每个节点显示**单帧耗时**，模板节点显示命中数与最高分
- **样本库**：数据源 / 模板 / 掩膜三个子页；从预览区框选建模板、上传模板/掩膜、删除；示例生成的图片与视频自动加入数据源，点击即可重新载入；拖模板到画布即生成匹配节点
- **方案管理**：新建 / 切换 / 删除，本地持久化；导出 `vision-node-project` v2 包（图 + 引用资产 + 轮廓模型，模型内嵌缩略图），导入时自动重建资产/模型并改写节点 id；仍兼容旧版纯图 JSON
- **运行 / 暂停**：视频源播放控制，图片源重新执行整条链路
- 两侧面板**悬浮 / 固定两种形态**：默认收起为图标条，鼠标移入展开并覆盖画布；点「📌 固定」后占据布局宽度，画布自动让出空间
- 数据源节点显示**缩略图**（图片取原图、视频取当前帧，由 `/api/source/thumb` 提供）
- **系统设置**（顶栏齿轮）：线程数 / OpenCL / IPP / SIMD 开关，附可验证的性能基准；线程数 0 = 自动使用全部逻辑核。关于页展示构建信息与 CPU 指令集；诊断页导出能力探针 JSON
- **相机几何**（顶栏准星）：棋盘内参标定 → 平面标定（2/3/4/N 点，像素↔世界）→ 位姿估计 → 去畸变 → 立体匹配（极线/单应/三角化）→ 内参分解，内参存 `data/calib/camera.json`，平面标定存 `data/calib/plane/`
- 结果经 WebSocket 二进制帧实时回显，含帧号 / 分辨率 / 总耗时

## 算子库

180 个算子，按 23 个分类注册（含 7 个复合、4 个双图、2 个序列算子和 1 个逻辑、2 个通信算子）。`GET /api/operators` 返回全部定义（含参数 schema、默认值、取值范围、控件类型），前端算子库据此自动分组渲染，新增算子无需改前端。

| 分类 | 算子 |
|---|---|
| 色彩 (9) | 灰度化、反色、色彩空间转换、通道提取、伪彩色、去色增强、通道交换、去马赛克、通道插入 |
| 增强 (15) | 伽马校正、直方图均衡、亮度对比度、锐化、归一化、色调映射、细节增强、边缘保持、风格化、铅笔素描、颜色迁移、光照变更、纹理平滑、像素运算、噪点注入 |
| 滤波 (12) | 高斯模糊、均值模糊、中值滤波、双边滤波、方框滤波、Gabor 纹理、非局部去噪、均值漂移、快速模糊、平方和滤波、局部方差、可分离滤波 |
| 边缘 (8) | Canny 边缘、Sobel 梯度、拉普拉斯、Scharr 梯度、线段检测、空间梯度、角点特征向量、预角点响应 |
| 形态学 (4) | 形态学、距离变换、连通域、漫水填充 |
| 阈值 (3) | 二值化、颜色范围、区域阈值 |
| 分割 (2) | GrabCut 分割、分水岭 |
| 形状 (16) | 凸包、最小外接圆、拟合椭圆、最小外接矩形、多边形逼近、矩特征、点在轮廓内、凸缺陷、轮廓填充、直线拟合、最小外接三角形、轮廓筛选、顶点数逼近、凸包相交、旋转矩形相交、最小凸多边形 |
| 几何 (12) | 缩放、旋转、翻转、裁剪、边框填充、透视校正、极坐标展开、金字塔采样、转置/旋90、重映射、亚像素取块、相机去畸变 |
| 检测 (22) | 轮廓检测、直线检测、圆检测、二维码、Harris 角点、Shi-Tomasi 角点、FAST 角点、斑点检测、MSER 区域、ORB 特征点、SIFT 特征点、亚像素角点、棋盘格角点、ArUco 标记、霍夫直线（标准）、角点响应图、圆点标定板、生成 ArUco 标记、点集霍夫、棋盘格校验、棋盘清晰度、颜色有无 |
| 测量 (12) | 灰度面积、颜色面积、灰度比对、宽度测量、间距/节距、线线测量、平行线测量、线圆测量、圆圆测量、点线测量、点点测量、多卡尺阵列 |
| 识别 (3) | 字符识别（固定字库 OCR）、读码识别（QR + EAN/UPC）、线序检测 |
| 定位 (3) | 目标定位、角度定位、标定转换 |
| 匹配 (16) | 特征匹配、SIFT 特征匹配、模板匹配、灰度匹配、轮廓匹配、多模板匹配、快速匹配、高精度匹配、位置修正、目标切片、形状匹配、颜色反投影、直方图比较、PSNR 质量、结构相似性、图像哈希 |
| 视频 (11) | 帧差、背景建模 MOG2、背景建模 KNN、稠密光流、LK 稀疏光流、CamShift 跟踪、均值漂移跟踪、运动平均、相位相关位移、ECC 配准、多帧累积 |
| 分析 (11) | 直方图、图像统计、颜色聚类、频谱、积分图、投影曲线、DCT 低频、频域滤波、相位谱、DCT 压缩、极值位置 |
| 绘制 (3) | 文字标注、形状标注、标记点 |
| 修复 (2) | 图像修复、TV-L1 去噪 |
| 复合 (7) | 边缘提取、二值化清理、斑点计数、特征有无、自动增强、形状定位、码识别 |
| 逻辑 (1) | 条件判定（读取上游结果总线，输出 OK/NG） |
| 通信 (2) | 结果输出（结果总线写 JSONL 或 POST 到 HTTP 接口）、机器人输出·模拟 |
| 双图 (4) | 双图混合（12 种逐像素运算）、图像拼接（横/竖）、无缝克隆、乘积累积 |
| 序列 (2) | 多帧去噪、HDR 合成 |

> 视频类算子（帧差 / 背景建模 / 光流 / 跟踪 / 运动平均 / 相位相关 / ECC 配准 / 多帧累积）依赖跨帧状态，按帧顺序执行才有效；单张图片上仅首帧结果。
> 重算子：`TV-L1 去噪`（约 730 ms）、`SIFT`（约 430 ms）、`特征匹配`（约 340 ms）、`轮廓匹配`（约 200 ms，640×400 / ±45° / 6 档尺度，模型已缓存）、`GrabCut`（约 0.5 s）、`DFT`（约 200 ms）。内置轮廓示例为 **20 个 100px 圆角阶梯物体（左 50×100 + 右 50×50 垂直居中，中心 40px 白色实心圆）/ 1280×1024 白底 / ±180°，5×4 布局**，默认 `minScore=0.4` 约 0.15 s，0.9 严格路径约 0.25–0.3 s；示例关闭红色中心点。 `minScore > 0.4` 会自动启用严格搜索（顶层角度 5°、位置 2px，候选更多），0.45–0.9 各档阈值下示例 20 个目标均能全部召回。大图或高计算量场景的顶层粗搜可交给 OpenCL：3900×3500 / 360 目标测试中 GPU 粗搜约 0.15 s、整帧约 0.34 s，纯 CPU 20 线程约 0.97 s / 1.16 s（首次 kernel 编译另计 1–2 s）。
> 视觉工具链：灰度面积 / 颜色面积 / 灰度比对 / 颜色有无 / 斑点计数 / 特征有无 / 宽度测量 / 间距节距 / 线序检测 / 读码识别 / 字符识别统一输出原始值，并把每个节点的 `stats` 写入结果总线；各测量/识别工具支持内置判定（`judgeEnable + judgeField/judgeOp/judgeLow/judgeHigh`，OCR/读码用 `expectedText/expectedCount`），启用时节点直接显示 OK/NG；`条件判定` 节点继续用于跨工具/多字段复杂逻辑，按 `source + field` 读取并输出 OK/NG；`结果输出` 节点把本帧结果总线写入 JSONL 文件或 POST 到 HTTP 接口（可设最小间隔），作为产线对接的出口。前五个测量/检测工具支持在预览上连续框选多个矩形 ROI 和屏蔽区，逐 ROI 输出 `rois[]`（屏蔽区 `exclude:true` 从统计中排除）；内置「多 ROI + 屏蔽区」示例可一键复现。颜色面积提供「红/绿/蓝/黄」四个单色示例（每个后接条件判定节点）、「颜色面积·四色」（四个 color_area + 四个条件判定节点，一次输出四色 OK/NG），以及「颜色面积·黑/白」两个示例（独立黑白圆场景，各接条件判定节点；黑用低 V、白用低 S 高 V）。
> 颜色有无多色示例（2026-12-06）：新增灰底红/绿/蓝/黄/黑/白六色圆斑场景 `ex-colorpresence-multi-scene.png`，六个示例分别用对应 ROI + HSV 范围检测一种颜色，面积占比 43.6%、present=true、OK；另有 `ex-colorpresence-missing-scene.png` 缺蓝场景，「颜色有无·缺蓝」在蓝色 ROI 内占比 0%、present=false、NG。黑白分别用 `V≤50` 和 `S≤40 && V≥220` 识别；每个示例后接条件判定 `present equals 1`。
> 特征有无示例重构（2026-12-06）：原示例是 3 个零件、2 个有 logo、1 个缺失，`expectedCount=3`，所以 count=2 → present=false → NG，这是刻意演示“缺特征”。现在拆成「特征有无·全部」（3/3，OK）、「特征有无·缺一个」（2/3，NG）、「特征有无·单件」（ROI 只框一个零件，expectedCount=1，OK）三个示例；输出新增 `missingCount`、`presentRatio`。VM 特征匹配做有无时常用“ROI + 最小分数 + 匹配个数≥1/期望个数”，单件 ROI 是最常见用法。特征有无结果图默认用橙色点绘制匹配特征点（`drawPoints=true`、`pointRadius=2`），绿色轮廓显示匹配区域，便于观察特征是否真正命中。
> 宽度/节距/线序（2026-12-06 新增）：`width_measure` 增加一维滤波、7 种单结果边缘对模式（first/last/widest/narrowest/strongest/weakest/nearest）、理想宽度与宽度偏差、最小边缘分数，仍输出 `widthPx/widthMM/edge1/edge2/edgeScore`；`spacing_measure` 用一根卡尺跨过整排目标，按非重叠边缘对输出 `widths/gaps/pitches` 及 `pitchMean/Min/Max/Range/Std`，支持 9 种 pairMode、`expectedCount` 数量判定和节距判定，内置「间距/节距」8 针示例（2.40 mm 宽 / 6.00 mm 节距）与「缺针」NG 示例；`color_sequence` 通过 ROI 背景估计、Lab 前景分割、HSV 颜色分类和按 X/Y 排序检测线序，输出 `sequence/sequenceCodes/expected/match/firstMismatch/items[]`，支持预设颜色和 `colorMode=custom + customColors` 自定义 HSV 范围/标签；内置「线序检测」红绿蓝黄黑白示例与黄蓝互换 NG 示例。宽度/间距节点的卡尺线、检测边缘和边缘对会叠加在预览图上，卡尺端点仍用百分比参数编辑。
> 几何测量（P2，2026-12-06）：`fit_line` / `hough_lines` 统一输出按长度降序的 `lines[]`（端点、角度、长度、残差/分数），`hough_circles` 输出 `circles[]`；`line_line_measure` 通过 `lineSourceA/B + lineIndexA/B` 订阅上游直线，输出 `distancePx/MM`、`minDistance`、`angleDiff`、`intersectionX/Y`、`parallel`；`parallel_line_measure` 在 ROI 内用 Canny + HoughLinesP 自动找一对平行边，输出槽宽、角度差、`parallelismPx/MM`，适合槽宽/缝宽/平行边距。内置「平行线测量」「平行线测量·超差」「线线测量」三个示例：槽宽 80 px/8.00 mm 时 OK，84 px/8.40 mm 时 NG；线线测量示例用 `hough_lines → line_line_measure` 验证结果总线订阅。
> 几何测量族（P3，2026-12-06）：`min_circle` / `hough_circles` 统一输出按半径降序的 `circles[]`；`line_circle_measure` 输出圆心到直线垂距/垂足，`circle_circle_measure` 输出圆心距/半径差/边缘间隙/相交标志，`point_line_measure` 输出点到线距离/垂足/侧别，`point_point_measure` 输出距离/ΔX/ΔY/角度。点来源可读取 `points[]`、`items[]`（centerX/Y、cx/cy）或 `circles[]`。`caliper_array` 沿一条基线均匀放置 N 个卡尺，每个卡尺按固定角度扫描一个目标，输出逐卡尺宽度、均宽/极差、阵列节距和数量判定；内置「多卡尺阵列」示例（8 针，2.39 mm / 节距 6.00 mm）。内置「线圆测量」示例用 `hough_lines → min_circle → line_circle_measure` 验证几何结果总线。
> 彩色斑点计数（2026-12-06）：`blob_count` 增加 `colorMode=gray/single/multi`。`single` 用 `colorPreset`（红/橙/黄/绿/青/蓝/紫/黑/白）或自定义 HSV 范围提取单色斑点；`multi` 用 ROI 边框背景估计 + Lab 前景分割 + 逐斑点 HSV 分类，可一次统计多种颜色，`colorFilter` 可按 `black,white` 等过滤，输出 `colorCounts`。内置「斑点计数·彩色」（12 个六色圆斑）、「斑点计数·黑白」（4 个）、「斑点计数·黑/白」（各 2 个）示例，黑白均按 HSV 的 S/V 约束识别；灰度「斑点计数」示例保持兼容。
> 特征/形状匹配重构（2026-12-06）：`feature_match` 重构为 VisionMaster 风格的边缘特征模板匹配，复用轮廓匹配内核，支持特征模型训练/掩膜/建模 ROI、搜索 ROI、角度/尺度范围、极性、对比度、特征尺度、最小分数、最大匹配数、重叠抑制、排序、`expectedCount` 和内置判定；原 SIFT 局部特征实现迁移为独立节点 `sift_match`（SIFT 特征匹配），保留多实例聚类 + RANSAC 单应。`shape_match` 增加 ROI、`minScore`、角度/尺度过滤、中心/最小外接矩形/尺度输出、排序/重叠抑制、`expectedCount` 和判定，保留 `hu1/hu2/hu3` 与旧 `limit` 兼容。示例改为 3 个旋转/缩放目标：特征匹配（边缘，`minScore=0.9` 仍 3/3 命中）、SIFT 特征匹配 3/3 命中，形状示例 3 个三角形 + 1 个圆形干扰项，命中 3 个三角形。
> 定位族（2026-12-06）：新增「目标定位」`target_locate` 和「角度定位」`angle_locate`。目标定位是 `feature_match` 的 VM 风格简化入口，继续用边缘特征模板输出 X/Y/角度/尺度/分数，默认期望 1 个目标；角度定位自带基线 + 卡尺 + 亚像素边缘 + 鲁棒直线拟合，支持单线、双线夹角和角平分线，输出角度/原点/残差/内点并写入位姿总线。内置「目标定位」「角度定位·直边」「角度定位·角平分线」示例；单线实测约 -18.00°、RMS 0.09px，角平分线约 -90.00°、夹角 79.61°。`shape_match` 也补齐了位姿总线输出，可接位置修正。
> 平面标定与标定转换（2026-12-06）：新增 2/3/4/N 点平面标定，支持相似（平移+旋转+均匀尺度）、仿射、单应（透视）和最小二乘，输出矩阵/RMS/最大残差/逐点残差/尺度/旋转，标定存 `data/calib/plane/<id>.json`。相机几何面板新增「平面标定」页，可手动填写图像点/世界点、从当前图像点击取点、求解、保存/载入/删除；后端提供 `/api/calib/plane*` 接口。新增 `calib_transform` 节点读取定位位姿和平面标定，输出 `xMM/yMM/angleWorld` 并写入独立的 `ctx.worldPoses`，不覆盖像素位姿；支持 `flipX/flipY/angleOffset` 和多目标 `poseIndex`。
> 角度定位运动视频（2026-12-06）：新增 `/api/examples/angle-motion`，纯 C++/OpenCV 每次生成 360 帧 1280×800 的 360° 旋转直角件 PNG + 10fps MP4（帧存 `data/sequences/angle_motion_360`，视频存 `data/videos`，附 `ground_truth.json`）。角度定位新增 `searchMode=auto`：Canny + HoughLinesP 找最长直边，再用 24 个卡尺精修；用边缘亮侧定向，输出 0~360° 有向角。实测 360/360 帧命中，最大误差 0.0202°、平均 0.0058°、RMS ≤0.0961px、24/24 内点。结果预览改为更大的绿色箭头/绿色拟合线，左上角黑底绿字大标签；内置示例「角度定位·旋转直角件」每次点击都会重新生成；`tools/verify_angle_motion.py --example angle` 可一键复验。
> 角度定位角平分线运动视频（2026-12-06）：新增 `/api/examples/bisector-motion`，每次生成 360 帧 1280×800、10fps 的 90° 亮楔形整周旋转视频（帧存 `data/sequences/bisector_motion_360`）。`searchMode=auto` 扩展为自动双线：找两条不同方向的最长直线，分别用 24 卡尺精修；`outputMode=bisector` + `bisectorSide=bright` 在四条平分线方向中采样选亮侧，输出连续 0~360° 角，夹角保持 90°。场景整体偏 -45°，第 0 帧两条边为 -45°/+45°，角平分线初始值为 0°，随后连续转到 359°。实测 360/360 帧命中，最大误差 0.0173°、平均 0.0060°、RMS ≤0.1132px、48/48 内点。内置示例「角度定位·旋转角平分线」每次点击都会重新生成；`tools/verify_angle_motion.py --example bisector` 可复验。
> 圆角度标定（2026-12-06）：`angle_locate` 新增 `searchMode=circle`：HoughCircles 找圆，再用 72 条径向卡尺精修圆心/半径；选最大圆 A 和明显更小的第二个圆 B，用 A→B 圆心向量定义 0~360° 有向角。新增静态图片示例「圆角度标定·图片」（大圆 r64 + 右侧小圆 r24，初始 0°）和 360° 视频示例「圆角度标定·旋转」。视频由 `/api/examples/circle-angle-motion` 每次生成 360 帧 1280×800、10fps（`data/sequences/circle_angle_motion_360` + `data/videos`），第 0 帧小圆在右侧、角度 0°。实测 360/360 帧命中，最大误差 0.0230°、平均 0.0045°；`tools/verify_angle_motion.py --example circle` 可复验。
> 模拟机器人通信（2026-12-06）：新增 `robot_output` 节点，读取上游 `worldPoses`（标定转换后 mm/世界坐标）或 `poses`（像素位姿），按 JSON/ASCII 生成机器人报文并**直接显示在节点卡片**，不建立真实网络连接。参数：位姿来源/序号、报文格式、角度 `360/signed`、角度补偿、`requireOk`；输出 `seq/valid/ok/x/y/angle/unit/frame/payload/bytes`，节点卡片显示完整 payload 和已发送状态。内置「机器人输出·模拟」示例：圆角度标定 → 机器人输出，节点上可直接看到 `{"seq":1,"valid":1,"ok":1,"x":450.0,"y":300.0,"angle":0.0,"unit":"px","frame":"image"}`。接真实机器人时在同一层替换 TCP/Modbus 传输即可。
> 手动4点标定示例（2026-12-06）：新增模拟图 `ex-manualcalib4-scene.png`（900×600 深色背景 + 四个白色十字标记，位于 (100,100)/(800,100)/(800,500)/(100,500)）和内置示例「手动4点标定图」。示例**不自动标定**：加载图片后，用户打开「相机几何 → 平面标定」，在「从当前图像取点」对话框里用鼠标依次点击四个十字（默认点击取点模式），世界坐标填 (0,0)/(80,0)/(80,50)/(0,50) mm，求解 4 点单应后保存为 `manual_demo`；点击取点会自动清掉初始空白行，表格只保留实际点击的 4 个点。生成示例后的提示消息会给出完整步骤，用户可以完整看到标定取点、求解和保存的过程。
> 手动标定·特征匹配输出示例（2026-12-06）：新增模拟图 `ex-manualfeature-scene.png`，只包含一个旋转 12° 的不规则四边形（带缺口和亮斑），替代原来的 3 个特征目标。内置示例「不规则矩形特征匹配输出」搭建 `特征匹配 → 条件判定 → 标定转换（calibId=manual_demo）→ 机器人输出（模拟，gateSource=条件判定）`，需先完成「手动4点标定图」并保存 `manual_demo`，未保存时标定转换节点会提示缺少标定。实测特征匹配 count=1、best=0.9817、角度 -12.002°；点击取点后标定转换约 `xMM=40.36/yMM=24.88/angleWorld=-13.10°`（80×50 mm 非等比映射），机器人报文 `angle=346.90°、unit=mm、frame=world、gateOk=1`。条件判定 NG 时 `gateSource` 使机器人输出 `ok=0`；`POST /api/calib/point` 仍保留用于 ROI 找圆心取点。
> 多目标特征匹配运动视频（2026-12-06）：新增 `/api/examples/feature-motion`，每次生成 360 帧 1280×800、10fps MP4（帧存 `data/sequences/feature_motion_360`，视频存 `data/videos`，附逐帧 `ground_truth.json`）。每帧 4 个不规则四边形，角度按 5° 步进且四者互不相同，位置围绕四个区域漂移；同一次绘制生成 `mark.png` 模板并注册为「示例·多目标特征模板」。内置示例「多目标特征匹配·旋转」用 `feature_match`（±180°/5°、固定尺度、期望 4 个）→ 条件判定（count==4）→ 标定转换（`manual_demo`，输出全部 4 个目标的 mm 坐标/角度）→ 机器人输出（世界位姿门控）。需先完成「手动4点标定图」并保存 `manual_demo`；标定沿用 900×600 标定图的 80×50 mm 范围，1280×800 视频边缘目标坐标为单应外推。实测 360/360 帧均命中 4 个，平均 60.9 ms/帧，最大 67.9 ms；第 0 帧第 1 个目标 `xMM=17.038/yMM=14.977/angleWorld=-80.72°`，机器人报文 `unit=mm, frame=world, gateOk=1`。
> 标定绘制颜色（2026-12-06）：`calib_transform` 的十字标记、方向箭头和坐标标签由黄色改为绿色（与匹配框同一 `accentColor`），便于和特征匹配结果一起观察。
> 灰度比对增强（2026-12-06）：`gray_compare` 支持 ROI/多 ROI + 屏蔽区，新增 `diffMode=abs/signed`、过暗/过亮阈值、`minDiffArea`、差异去噪核和差异点显示。差异区域用橙色轮廓圈出，abs 模式差异像素标红；signed 模式过暗标蓝、过亮标红，并按 `maxDiffPoints` 抽样绘制差异点。内置「灰度比对」全图示例（暗污差异点可见）和「灰度比对·ROI」示例（ROI 内 signed 差异占比判定 NG）；ROI 通过预览区矩形框选/参数面板添加。
> 匹配族现在包含 灰度匹配 / 轮廓匹配 / 多模板匹配 / 快速匹配 / 高精度匹配 / 位置修正 / 目标切片；多模板匹配支持参数面板多选模板资产，为每个模板缓存独立轮廓模型，逐模板取最优并按分数汇总，输出 `bestAsset`/`bestTemplate` 与带模板标签的 `items[]`；后三者共用轮廓匹配内核。轮廓匹配支持「训练模板」对话框（匹配点、建模 ROI、矩形/自由画笔/多边形掩膜、点级擦除、阈值/链长/极性/速度/特征尺度、特征点预览；阈值支持手动/每层自动/模板固定）、命名模型列表与导入导出（`data/models/contour`，模型内嵌缩略图/掩膜预览，模板资产删除后仍可匹配）、预览框选/任意掩膜搜索 ROI、最小覆盖率二次校验、`drawPoints` 诊断点、`drawAngle` ROI 角度标注、`drawIndex` 序号标注和 `mm/px` 物理尺寸输出。框选搜索 ROI 时预览自动叠加青色 Sobel 边缘图，工具栏眼睛按钮可随时开关。结果预览支持最高 **3200%** 缩放、以光标为锚点的滚轮缩放和 **1:1 原始像素**；放大后边缘图自动提升到源分辨率，并在 400% 以上切换为像素化显示，避免浏览器插值把小目标放大成一团糊；ROI 边框用屏幕坐标绘制并持续显示，不会被 zoom 拉粗。结果预览新增「查看输出」下拉，可切换查看任意中间节点；预览 `draw=false` 的轮廓匹配节点时，前端会叠加识别框、序号和相对模板角度，不影响下游位置修正的干净输出。最右侧图标条在结果预览固定按钮下方为每个处理节点提供图标按钮（鼠标悬浮显示节点名），点击图标弹出可拖动、可关闭的实时图像窗口，多个节点可同时查看。轮廓匹配结果按 `sort` 排序并带 `#1..#N` 序号，`drawIndex=false` 可关闭序号；位置修正新增「修正个数」参数（0=自动，沿用旧布局），设置 >0 时从序号 #1 开始修正前 N 个目标，1 输出单张摆正图，>1 输出带 #序号 的网格，可直接核对修正的是哪几个目标。顶层粗搜可在 OpenCL 设备上并行评分，精修走 CPU 多线程；结果会返回 `searchMs / refineMs / nmsMs / oclUsed` 便于核对。训练后的位姿可通过 `位置修正` 摆正；`layout=tile` 输出多目标网格，再接 `目标切片` 逐个测量。`相机去畸变` 节点读取几何面板保存的标定参数。

轮廓匹配、灰度面积、颜色面积、宽度测量、特征有无、斑点计数、灰度比对、颜色有无的流程、示例和逐参数调参说明见 **[docs/vision-operator-workflows.md](docs/vision-operator-workflows.md)**；
完整的作用说明、参数表、OpenCV API 对照与实测耗时见 **[docs/opencv-api-reference.md](docs/opencv-api-reference.md)**；
OpenCV 还有哪些能力没用上、怎么加进项目，见 **[docs/opencv-gap-analysis.md](docs/opencv-gap-analysis.md)**；
要把剩余 API 全部接入的分阶段方案见 **[docs/api-coverage-plan.md](docs/api-coverage-plan.md)**。
覆盖率的度量用 `python tools/cv_coverage.py`（`--scope all` 含 GUI/编解码等全部模块）。

## 目录

```
vision-app/
├─ CMakeLists.txt
├─ start-app.bat            桌面应用启动（Electron）
├─ start.bat                浏览器模式启动（后端 + 默认浏览器）
├─ backend/src/
│  ├─ main.cpp              入口
│  ├─ session.h/.cpp        图片/视频双源 + 管线 + JPEG 编码 + 统计
│  ├─ http_server.h/.cpp    Beast HTTP/WS、路由、静态页、视频泵
│  ├─ system.h             系统信息 / 运行设置 / 诊断 / 性能基准
│  ├─ geometry_tools.h     相机标定 / 位姿 / 极线 / 三角化 / 矩阵分解
│  └─ engine/
│     ├─ node.h             Node 基类 / ParamDef / 注册表
│     ├─ param.h            参数构造与通道处理助手（各分类共用）
│     ├─ ops.h              通用算子 + 分类注册入口
│     ├─ ops_color.h        色彩 / 增强
│     ├─ ops_filter.h       滤波
│     ├─ ops_edge.h         边缘
│     ├─ ops_morph.h        形态学
│     ├─ ops_segment.h      阈值分割
│     ├─ ops_shape.h        形状分析
│     ├─ ops_geo.h          几何变换
│     ├─ ops_detect.h       目标检测
│     ├─ ops_video.h        视频 / 运动（帧差、背景建模、光流）
│     ├─ ops_analysis.h     分析（直方图、统计、聚类）
│     ├─ ops_draw.h         绘制标注
│     ├─ ops_photo.h        图像修复
│     ├─ ops_vision.h       VM 对齐测量/识别工具（面积、颜色、宽度、OCR、读码）
│     ├─ measure_common.h   卡尺扫描/边缘配对公共内核
│     ├─ ops_measure.h      间距/节距测量
│     ├─ ops_recognition.h  线序检测（颜色分割 + 排序 + 序列判定）
│     ├─ pipeline.h         DAG 拓扑排序、编译、逐帧执行
│     ├─ assets.h           模板资产库（PNG + index.json）
│     └─ video_source.h     视频读取线程 + 播放控制
├─ frontend/
│  ├─ package.json / vite.config.js
│  ├─ index.html / setup.html  两个入口：主应用 / 环境配置窗口
│  ├─ electron/main.cjs     Electron 主进程（拉起后端 + 加载页面 + setup 模式）
│  ├─ electron/icon.ico / icon.png  应用图标（节点图，见 tools/make_icon.py）
│  ├─ electron/preload.cjs  窗口控制 + 环境配置 IPC 桥
│  ├─ electron/setup-tools.cjs  依赖检测 / 配置读写 / 构建执行（Node 层）
│  ├─ electron/smoke*.cjs   自动化冒烟脚本
│  └─ src/
│     ├─ main.js / setup.js  两个入口的 Vue 装配
│     ├─ App.vue            顶栏 / 三栏布局 / 文件与方案
│     ├─ SetupApp.vue       环境配置窗口 UI（依赖检测 + 路径配置 + 构建）
│     ├─ store.js           共享状态（operators / templates / stats / source）
│     ├─ components/
│     │  ├─ SystemPanel.vue 系统设置抽屉（性能 / 关于 / 诊断）
│     │  ├─ GeometryPanel.vue 相机几何抽屉（标定 / 位姿 / 立体 / 矩阵）
│     │  ├─ OpPalette.vue   算子库 + 样本库（数据源/模板/掩膜）
│     │  ├─ FlowCanvas.vue  Vue Flow 画布（store API 驱动）
│     │  ├─ OpNode.vue      节点卡片（内联滑块 / 模板缩略图 / 耗时）
│     │  ├─ ParamPanel.vue  全参数表单
│     │  ├─ PreviewPanel.vue 结果预览 + 框选 + WS 收帧
│     │  └─ VideoBar.vue    视频控制条
│     └─ styles.css
├─ web/                     前端构建产物（后端托管）
├─ data/
│  ├─ templates/            样本库模板资产（tN.png + index.json）
│  ├─ uploads/              上传的图片
│  ├─ videos/               上传的视频（ASCII 文件名）
│  ├─ sequences/            图片序列（含连续运动测试帧）
│  └─ samples/test.avi      测试视频（tools/make_test_video 生成）
└─ tools/
   ├─ ws_test.js            WS 收帧测试
   ├─ make_test_video.cpp   测试视频生成器
   ├─ frames_to_video.cpp   图片序列合成视频（OpenCV VideoWriter）
   ├─ gen_contour_motion_frames.py 生成 1280×1024 / 20 目标连续运动帧
   ├─ gen_demo_samples.py   生成内置示例场景图（含宽度/节距/线序/平行线/几何）
   ├─ test_contour_match.cpp 轮廓匹配开发测试
   ├─ test_measure.cpp      测量算子开发测试（单图算子）
   └─ make_icon.py          生成应用图标（PIL，ICO + PNG）
```

## 连续运动测试序列

生成 100 帧、20 个 100px 圆角目标、1280×1024、10fps 的连续运动帧，并合成 MP4：

```bash
python tools/gen_contour_motion_frames.py
```

输出到 `data/sequences/contour_motion_100/`：

- `frame_0000.png` ~ `frame_0099.png`
- `ground_truth.json`（每帧目标 id / 中心 / 角度）
- `sequence.json`
- `contour_motion_100.mp4`

应用的数据源可直接打开该序列目录；也可以直接打开 MP4。重新编译视频工具：

```bash
cmake --build build --config Release --target frames_to_video
```

内置的「轮廓匹配（运动视频）」示例完全由后端实时生成：点击生成示例时，C++/OpenCV 会重绘
100 帧、20 个目标（1280×1024，10fps）并编码为 MP4，同时生成与视频帧同一渲染管线的
104×104 模板。不依赖预生成视频、`data/sequences` 或 Python；每次点击都会在 `data/videos/`
下生成新的带时间戳 MP4，模板覆盖为 `data/videos/contour_motion_mark.png`。

「生成示例」弹窗优先展示图片类示例，视频示例固定在最后；选中视频示例后，生成期间会弹出
实时进度条。进度由后端每帧更新，前端通过 `GET /api/examples/contour-motion/progress` 轮询。

上面的 Python 工具仅用于离线生成测试帧序列和真值，不参与内置示例的运行。

## 环境

| 项 | 版本 | 路径来源 |
|---|---|---|
| OpenCV | 5.0.0（opencv_world500） | 环境变量 `OpenCV_DIR`，默认 `D:/opencv/build` |
| Boost | 1.70（仅 header-only 的 Beast） | 环境变量 `BOOST_ROOT`，默认 `E:/libs/boost_1_70_0` |
| 编译器 | VS2019 · MSVC 14.29 | — |
| CMake | 3.20 | — |
| Node | 22 / npm 12 | — |

### 换机器 / 换系统时配置依赖路径

两个依赖都**不必改源码**，按优先级 `命令行 -D > 环境变量 > 本机默认` 解析：

**PowerShell（推荐）**
```powershell
$env:OpenCV_DIR = 'C:/opencv/build'      # 目录里要有 OpenCVConfig.cmake
$env:BOOST_ROOT = 'C:/libs/boost_1_70_0' # 目录里要有 boost/beast.hpp
cmake -S . -B build -G "Visual Studio 16 2019" -A x64
cmake --build build --config Release
```

**Git Bash**
```bash
OpenCV_DIR='C:/opencv/build' BOOST_ROOT='C:/libs/boost_1_70_0' \
  cmake -S . -B build -G "Visual Studio 16 2019" -A x64
env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy \
  cmake --build build --config Release
```

也可以完全用命令行：`cmake -S . -B build -DOpenCV_DIR=... -DBOOST_ROOT=...`。

找不到路径时 CMake 会报明确错误并告诉你该设哪个变量。构建时会自动把
`opencv_world500.dll` 从 `OpenCV_DIR` 的 bin 目录拷到 `build/bin/`，所以运行端
**无需再配系统 PATH**；Electron 还会按 `OpenCV_DIR` 注入子进程 PATH 作为双保险。

覆盖率脚本 `tools/cv_coverage.py` 同样读 `OpenCV_DIR`（也可 `--open` 显式指定），换机器直接能跑。

## 构建

**后端**

```bash
cmake -S . -B build -G "Visual Studio 16 2019" -A x64
env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy \
    cmake --build build --config Release
```

**前端**

```bash
cd frontend
npm install
npm run build          # 输出到 ../web
```

## 运行

| 方式 | 操作 |
|---|---|
| **环境配置（首次 / 换机器）** | 双击 `setup.bat` → 打开独立的配置窗口（不依赖后端） |
| **桌面应用（推荐）** | 双击 `start-app.bat` → Electron 自动拉起后端并打开窗口 |
| 浏览器 | 双击 `start.bat` → 后端 + 默认浏览器打开 `http://127.0.0.1:8848` |
| 开发模式 | 后端运行后，`cd frontend && npm run dev`（Vite 5173，代理到 8848） |

关闭 Electron 窗口时，由它拉起的后端会一并退出。

### 环境配置窗口（`setup.bat`）

第一次使用或换了电脑，先跑 `setup.bat`。它是一个**独立的 Electron 窗口**，
不需要后端 exe 就能启动，会自引导安装前端依赖并生成 `web/setup.html`。窗口里可以：

- **依赖检测**：一键检测 CMake、MSVC、OpenCV（含 DLL）、Boost.Beast、Node、npm、Electron、
  以及后端/前端产物是否已构建，每项显示路径、版本和缺失时的修复提示
- **路径配置**：可视化设置 `OpenCV_DIR` / `BOOST_ROOT`，带目录选择按钮，保存到 `data/build-env.json`
- **构建**：点按钮执行后端构建（cmake configure + build）和前端构建（npm install + build），
  日志实时显示，可随时取消
- **启动**：核心依赖齐全且产物齐备后，点「启动应用」切回正常模式

保存配置时会同时生成 `data/build-env.cmd`（纯 `set` 命令），`start.bat` 与 `start-app.bat`
启动时直接 `call` 它来设置 `OpenCV_DIR` / `BOOST_ROOT` / PATH，不再写死 `D:\opencv\build`。
若尚未运行过配置窗口，则退回读取环境变量 `OpenCV_DIR`。

`setup.bat` 只面向 Windows。路径最终仍可被环境变量或命令行 `-D` 覆盖（见「换机器配置」一节）。

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查 |
| GET | `/api/operators` | 算子清单 + 参数 Schema |
| GET / PUT | `/api/pipeline` | 读取 / 设置节点链（触发编译） |
| PATCH | `/api/pipeline/params` | `{nodeId, params}` 热更新单节点参数 |
| POST | `/api/source/upload?name=x` | 原始字节上传图片或视频 |
| POST | `/api/source/open` | `{path}` 按本机路径打开（视频中文路径自动复制规避） |
| GET | `/api/source/state` | 源类型 / 分辨率 / 播放状态 / 帧号 / fps |
| POST | `/api/source/control` | `play` `pause` `toggle` `seek` `step` `loop` `reprocess` |
| GET | `/api/sources` | 数据源库：`data/uploads` 图片 + `data/videos` 视频 |
| GET | `/api/sources/thumb?type=&name=` | 数据源缩略图（视频取首帧） |
| POST | `/api/sources/open` | `{name,type}` 重新载入数据源库文件 |
| DELETE | `/api/sources?type=&name=` | 删除数据源库文件 |
| GET | `/api/templates` | 模板列表 |
| POST | `/api/templates?name=&group=` | 上传新建模板 |
| POST | `/api/templates/crop` | `{name,x,y,w,h}` 从当前帧框选建模板 |
| GET | `/api/templates/:id/thumb` | 缩略图（PNG） |
| DELETE | `/api/templates/:id` | 删除模板 |
| GET | `/api/stats` | 最近一帧统计 |
| POST | `/api/export` | `{path}` 导出结果 |
| WS | `/ws` | 二进制帧 + JSON 统计文本 |

### 帧协议（20 字节头 + JPEG）

```
0  magic   uint32  0x444F4E56 ("VNOD" LE)
4  frameId uint32
8  width   uint16
10 height  uint16
12 format  uint8   1 = JPEG
13 pad     3 bytes
16 length  uint32
20 ...    JPEG
```

## 已验证

- [x] 1920×1200 图片：gray → gaussian → canny 热态 **7.9ms**
- [x] 640×360 / 25fps 视频：播放、暂停、单步、seek、循环、帧号推进正常
- [x] 模板匹配链路：框选建模板 → 拖入画布 → 画框 + `命中 5 · 最高 1.00`
- [x] UI 改参（`onParam` → PATCH）：后端 graph 中 `sigma` 同步为 2.5
- [x] 双击算子自动加节点并接链尾：3 节点 → 4 节点，边 2 → 3，后端同步
- [x] 点击模板卡片：新增 `template_match` 节点并绑定 `asset=t1`，自动连线
- [x] Electron 主进程自检：拉起后端 → 页面加载成功 → 退出时回收后端
- [x] 样本库持久化（重启后 index.json 恢复）

自动化冒烟：`frontend/electron/smoke.cjs`（页面结构）、`smoke2/3`（图同步）、`smoke4`（改参与模板）。
运行需去掉环境变量：`env -u ELECTRON_RUN_AS_NODE electron electron/smoke.cjs`。

## 已知限制

1. **模板匹配性能**：640×360 + 120×120 模板约 25ms/帧；1080p 需加 ROI 或降采样（未做）。
2. **中间结果预览**（点节点看该步输出）尚未实现，当前只回链尾结果。
3. **多方案**仅支持导出/导入 JSON，没有方案列表与切换 UI。
4. **未打安装包**：`npm run app` 可用；electron-builder 未配置。
5. 算子链限定**单入单出**；分叉/合流/成环在前端与后端双重拦截。
6. 算法库路径写死在 `CMakeLists.txt` 与 `start-app.bat`，换机需修改。

## Windows 踩坑记录

| 现象 | 原因 / 解法 |
|---|---|
| `MSB6001 字典中的关键字重复` | 环境同时有 `HTTPS_PROXY` 与 `https_proxy`，构建前 `env -u` 去掉 |
| `LNK1104 libboost_date_time...` | Boost 自动链接，加 `BOOST_ALL_NO_LIB` |
| `require('electron')` 为 undefined | 环境变量 `ELECTRON_RUN_AS_NODE=1`，启动前 `env -u` |
| npm 12 拦截安装脚本 | `node node_modules/esbuild/install.js`、`node node_modules/electron/install.js` |
| 中文路径 `cv::imread` 失败 | 统一 `std::filesystem::u8path` + 流式读写 |
| 中文路径 `cv::VideoCapture` 失败 | 上传/打开时复制到 `data/videos` 的 ASCII 文件名 |
| Vue Flow 边不显示 | 直接改 `edges` 数组无效，必须用 `useVueFlow()` 的 `setEdges/addEdges` store API |
