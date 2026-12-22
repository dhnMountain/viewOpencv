# 目标检测「工件定位」示例：显示角度 + 区分 X/Y 坐标方案

## 1. 问题现状（审查）

| 问题 | 现状 | 根因 |
|---|---|---|
| 工件定位示例没有角度 | `det-workpiece` 场景里的工件是旋转矩形（`drawWorkpiece` 随机角度 -18°~18°），但结果只画水平框与 `(cx,cy)`，无角度数值/方向线 | `yolo_detect` 是**水平框检测**任务：模型只回归 `cx,cy,w,h`（检出的 `boxes` 仅含 `cls/conf/x/y/w/h/cx/cy`），算子无角度估计参数，也无 `drawAngle`；角度仅分割/姿态/OBB 算子具备 |
| X/Y 坐标不直观 | 画布文字为 `(190,140) 62×44`；节点/预览命中说明为 `#1 (190,140)`；数据里同时存在 `x,y`（AABB 左上角）与 `cx,cy`（中心） | 显示层用括号元组未标 X/Y；API 字段 `x,y` 与 `cx,cy` 语义不同，UI 标签未解释，容易误读 |

**约束**：保留「目标检测 detect」任务与现有 `示例·表面缺陷 v1` 模型（不重训、不换 OBB 任务），默认参数向下兼容所有旧示例。

## 2. 方案对比

| 方案 | 做法 | 优点 | 代价 | 结论 |
|---|---|---|---|---|
| **A 检测框内轮廓角度估计（推荐）** | `yolo_detect` 增加可选后处理：对每个检测框 ROI 做 Otsu + 轮廓 + `minAreaRect`，输出 `angle/rotW/rotH` 与旋转框 | 不改模型/数据集；现有 detect 示例直接开启；通用（任何有清晰轮廓的目标） | 角度精度依赖轮廓（本场景强对比，预估 ≤1.5°；遮挡/低对比会回退） | **采用** |
| B 改用 `yolo_obb` 任务 | 换成现有「斜放工件」OBB 示例/模型 | 角度由模型训练，旋转框精度高 | 不是 detect 示例；需 OBB 数据集/模型；任务切换 | 备选参考（高精度/强遮挡场景） |
| C 加姿态关键点 | pose 预测关键点算角度 | 可同时给关键点 | 需重新标注/训练；重 | 不采用 |

## 3. 详细设计（方案 A）

### 3.1 算子参数（`backend/src/engine/ops_ai.h` → `YoloDetectOp`）

新增 2 个参数（默认关，旧行为逐位不变）：

| 参数 | 类型 | 默认 | 标签 | 说明 |
|---|---|---|---|---|
| `estimateAngle` | bool | `false` | 轮廓角度估计（旋转框） | 开启后对每个检测框 ROI 估计长边角度与旋转框 |
| `drawAngle` | bool | `false` | 绘制角度 | 绘制旋转框、长边方向线、角度弧与 `A xx.x°` |

现有 `draw / drawCenter / drawIndex` 语义保留；`drawCenter` 文字格式改为带 X/Y 标签（见 3.3）。

### 3.2 角度与旋转框估计流程（每个保留的检测框）

1. **ROI**：取检测框外扩 4px 并裁剪到图像范围；转灰度。
2. **二值化**：`cv::threshold(OTSU)`；极性自适应（取「面积最大轮廓」或包含 ROI 中心的前景，不假设亮/暗）；3×3 形态学开运算去噪。
3. **轮廓**：`findContours(EXTERNAL)`，优先取包含 ROI 中心的轮廓，否则取面积最大者；有效性门槛：
   - 面积 ≥ 检测框面积 × 20% 且 ≤ 115%（过小/覆盖整框视为失败）；
   - 轮廓外接框不超出检测框外扩 +6px（防止粘连到相邻目标）。
4. **旋转框**：`cv::minAreaRect` → 取长边方向为角度：
   - `angle ∈ (-90°, 90°]`（与 `template_match`/分割主轴约定一致）；
   - `rotW ≥ rotH`（长边/短边像素）；旋转框中心 `(rcx, rcy)`。
5. **失败回退**：不满足门槛时不给角度（`boxes[]` 不写 `angle`），仍输出原水平框，不报错、不影响计数。
6. **输出字段（`boxes[]`，逐框）**：

| 字段 | 变化 | 语义 |
|---|---|---|
| `cls, conf` | 不变 | 类别 / 置信度 |
| `x, y, w, h` | 不变 | YOLO 水平框（AABB）左上角与宽高 |
| `cx, cy` | 语义明确 | **定位中心**：角度估计有效时取旋转框中心（更精确），否则为 AABB 中心；下游 X/Y 统一取 `cx, cy` |
| `angle` | 新增（仅有效时） | 长边方向角（度，`(-90,90]`） |
| `rotW, rotH` | 新增（仅有效时） | 旋转框长边 / 短边像素（`rotW ≥ rotH`） |

- 统计新增 `angleCount`（有效角度个数，`estimateAngle=true` 时）；`count/best/classes/model` 不变。
- 精度/性能：每框 Otsu+轮廓+`minAreaRect` 约 <0.5ms，4 目标合计 <2ms；不改变 YOLO 推理耗时。

### 3.3 绘制（`YoloDetectOp::apply`）

- 保留水平框（YOLO 框）与类别/置信度标签；`estimateAngle && drawAngle && angle` 有效时：
  - 用 `obbCorners(cx,cy,rotW,rotH,angle)` 画旋转框（亮色 2px）；
  - 过中心画长轴方向线（延伸到框外少许+端点圆点）；
  - `drawAngleArc` 画角度弧 + `drawHudText` 文本 `A 12.3°`。
- `drawCenter`：中心十字 + **明确分区文字**（不再用 `(x,y)` 元组）：
  - 第一行：`X 190  Y 140`（Y 下方/右侧偏移固定，避免遮挡）；
  - 第二行：`W 62  H 44`（或按现有 `62×44`），角度开启时追加 `A 12.3°`；位置自适应不超出画布。
- `drawIndex`：`#1` 左上角，与坐标文字错开。
- 角度无效：只画水平框 + X/Y 文字，不画旋转框/角度。

### 3.4 前端与示例

| 位置 | 改动 |
|---|---|
| `frontend/src/App.vue` `YOLO_DEMOS.det-workpiece` | `params` 增加 `estimateAngle: true, drawAngle: true`（`draw/drawCenter/drawIndex` 已有）；`chips` 增加「角度」；`desc` 改「4 个工件定位：X/Y 中心 + 角度」；`hint` 说明输出编号、X/Y 中心、长边角度 (-90~90°)；判定链保持 `expectedCount 4` |
| `frontend/src/components/OpNode.vue` `yolo_detect` 分支 | 命中说明：`#1 X ${cx} Y ${cy}`（旧 `(cx,cy)` 废弃），`box.angle !== undefined` 时追加 ` · 角度 ${angle.toFixed(1)}°` |
| `frontend/src/components/PreviewPanel.vue` 命中说明 | 同上：`#1 X … Y …` + 角度 |
| `frontend/src/components/ParamPanel.vue` 标签表 | 新增/明确：`x: '左上 X'`、`y: '左上 Y'`、`cx: '中心 X'`、`cy: '中心 Y'`、`rotW: '旋转框长边'`、`rotH: '旋转框短边'`、`angleValid: '角度有效'`、`angleCount: '角度有效数'`（`angle: '角度 °'` 已有） |
| 其他 detect 示例（划痕/污渍/凹坑/裂纹） | 不改参数，默认 `estimateAngle=false`，结果/绘制不变 |

### 3.5 场景真值与测试支持（`backend/src/engine/demo_gen.h`）

- `drawWorkpiece(..., double* outAngle = nullptr)`：回传本次绘制的实际角度（默认 nullptr 不影响数据集生成）。
- `DetSample` 增加 `std::vector<double> angles`（按 `boxes` 对齐；缺陷类记 NaN）。
- `renderDetectScene(4)` 记录 4 个工件实际角度，按长边约定归一化到 `(-90,90]`（`w>=h` 取 `ang`，否则取 `norm(ang+90)`）。
- `renderScene` detect 真值 `boxes[]` 追加 `"angle"`（仅工件示例有效），保留现有 `cls/cx/cy/w/h`；供验收比对，不改变图像/数据集/模型。

## 4. 验收标准

| 编号 | 测试 | 通过标准 |
|---|---|---|
| T1 | 工件定位角度与中心 | `det-workpiece` + `示例·表面缺陷 v1`：4/4，全部 box 含 `angle/rotW/rotH`；角度误差（mod 180）≤2.5°（目标 ≤1.5°）；`cx/cy` 与真值中心差 ≤2.5px 且不长于 AABB 中心误差 |
| T2 | 角度约定/方向 | 场景整体旋转 +25° / -25° 后，估计角度随场景同向偏移（符号与约定一致），偏差 ≤2.5°；`angle ∈ (-90,90]`、`rotW ≥ rotH` |
| T3 | 字段语义 | `x,y,w,h` 仍为 AABB；`cx,cy` 为中心；`angle` 仅有效时出现；`angleCount` 与有效框数一致；`rotate` 后旋转框贴合工件 |
| T4 | 旧示例回归 | 划痕/污渍/凹坑/裂纹 4 个 detect 示例参数不变：`count/best/boxes` 逐项一致；其他 4 类任务无变化 |
| T5 | 回退鲁棒性 | 低对比/贴边/轮廓失败样本：不崩溃、不丢框、无 `angle` 字段；水平框与 X/Y 仍输出 |
| T6 | 性能 | 工件定位节点耗时相对开启前增幅 ≤5ms（4 目标角度估计 <2ms）；YOLO 推理耗时不变 |
| T7 | UI/绘制 | 工件定位命中「4 处 · 最高 … · #1 X 150 Y 140 · 角度 x.x°」；预览同步；截图目检 `#n`、`X … Y …`、`A xx.x°`、旋转框/长轴线/角度弧齐全不重叠；参数面板出现「轮廓角度估计」「绘制角度」开关；详情标签区分「左上 X/Y」与「中心 X/Y」；示例徽标含「角度」 |
| T8 | 构建发布 | 后端 Release exe / 前端 bundle 时间戳新于源码；重启正式应用在线；文档与记忆更新；提交推送 `origin/main` |

## 5. 文件改动清单

| 文件 | 改动 |
|---|---|
| `backend/src/engine/ops_ai.h` | `YoloDetectOp`：`estimateAngle/drawAngle` 参数、ROI 轮廓角度估计（Otsu/轮廓/minAreaRect、有效性门槛、回退）、`boxes` 新字段、`angleCount`、旋转框/长轴线/弧与 X/Y 文字绘制 |
| `backend/src/engine/demo_gen.h` | `drawWorkpiece` 回传角度、`DetSample.angles`、`renderDetectScene(4)` 记录、detect 真值 `boxes[].angle` |
| `frontend/src/App.vue` | `det-workpiece` 参数/徽标/说明/提示更新 |
| `frontend/src/components/OpNode.vue`、`PreviewPanel.vue` | `yolo_detect` 命中说明：`X … Y …` + 角度 |
| `frontend/src/components/ParamPanel.vue` | X/Y、旋转框长/短边、角度相关字段标签 |
| `docs/yolo-detect-workpiece-angle-plan.md` | 本方案 + 实施后状态与实测数据 |

## 6. 实施步骤

| 阶段 | 内容 | 交付 |
|---|---|---|
| M0 | 留存基线：相机/API 记录当前 `det-workpiece` 4 目标输出（count/best/boxes）与其他 4 个 detect 示例基线 | 基线 JSON（临时） |
| M1 | 后端：`YoloDetectOp` 参数/角度估计/输出/绘制 + `demo_gen` 真值回传；编译并冒烟 | det-workpiece 角度/中心正确、旧示例回归一致 |
| M2 | 前端：示例配置、命中说明、参数标签；构建 | UI 文案/标签正确 |
| M3 | 全量验收 T1~T8（含旋转场景、回退、性能、UI 截图） | 验收记录 |
| M4 | 文档追加实施状态、构建重启正式应用、清理测试资产、记忆更新、提交推送 | 提交可用版本 |

## 7. 风险与应对

| 风险 | 应对 |
|---|---|
| 低对比/反光导致 Otsu 轮廓不稳 | 极性自适应 + 有效性门槛，失败回退为无角度（验收 T5）；如后续需要可加边缘线拟合/梯度方向 |
| 矩形 90°/180° 歧义 | 统一按「长边」定义角度并归一化 `(-90,90]`；真值与验收同约定；`rotW ≥ rotH` 明确；需要严格方向时使用 OBB/Pose 示例 |
| `cx/cy` 由 AABB 中心改为旋转框中心，数值略有变化 | 开启 `estimateAngle` 才生效；文档/标签明确中心语义；验收 T1 要求中心误差不劣于原 AABB 中心 |
| 画布文字拥挤遮挡 | 坐标/角度/序号分行与自适应定位，`drawHudText` 描边；T7 截图目检 |
| 旋转框估计对重叠/粘连目标误估 | ROI 仅取检测框外扩 4px、轮廓不越界门槛；失败即回退，不影响 YOLO 数量 |

## 8. 完成定义（DoD）

- 工件定位示例显示编号、`X … Y …`、角度 `A xx.x°` 与旋转框/长轴线/弧；节点与预览命中说明带 X/Y 与角度；
- 四类 detect 旧示例零回归；1° 级精度目标实测记录（角度 ≤2.5°、中心 ≤2.5px、性能增幅 ≤5ms）；
- 后端/前端构建时间戳正确、正式应用在线、文档/记忆更新、提交并推送 `origin/main`。

---

## 9. 实施状态（2026-12-22 已完成并验证）

**后端**
- `backend/src/engine/ops_ai.h` → `YoloDetectOp`：
  - 新增参数 `estimateAngle`（轮廓角度估计（旋转框），默认 false）、`drawAngle`（绘制角度，默认 false）；
  - `estimateBoxAngle(src, box)`：ROI 外扩 4px → 灰度/高斯 → Otsu（双向极性 ± 反相二值均找轮廓，优先包含 ROI 中心的轮廓，面积门槛 20%~115% 检测框面积）→ 开运算 → `minAreaRect` → 长边方向角归一化 `(-90,90]`，`rotW≥rotH`，中心取旋转框中心并检查落在框外扩 8px 内；失败返回无效、字段省略、仍输出水平框；
  - `boxes[]`：`x/y/w/h` 保持水平框；`cx/cy` 有效时为旋转框中心（更准），否则 AABB 中心；有效框追加 `angle/rotW/rotH`；`stats.angleCount` 有效角度个数；
  - 绘制：水平框保留；`estimateAngle && drawAngle && angle` 有效时画旋转框、长轴方向线与圆点、`drawAngleArc` 角度弧；`drawCenter` 中心十字 + **检测框下方两行文字**（第一行 `X 190  Y 140`，第二行 `W 62  H 44 [ A 12.3 deg]`，不再使用 `(x,y)` 元组、不再压在中心与旋转框上）；`drawIndex` 左上角 `#n` 保留。
- `backend/src/engine/demo_gen.h`：`drawWorkpiece` 新增 `outAngle` 回传（长边约定归一化）；`DetSample.angles`；`renderDetectScene(4)` / `renderDetectDataset(4)` 记录工件角度；detect 真值 `boxes[].angle`（仅工件类）。`det-workpiece` 真值：`(150,140) 6.2° / (470,129.5) 15.8° / (190,344.5) 1.8° / (439.5,350) -7.6°`。

**前端**
- `App.vue` `det-workpiece`：`estimateAngle:true、drawAngle:true`，描述「4 个工件定位：X/Y 中心 + 长边角度」，徽标 ['位置','角度','编号','判定']，hint 更新；
- `OpNode.vue` / `PreviewPanel.vue`：`yolo_detect` 命中说明 `#1 X 470 Y 130 · 角度 15.9°`；
- `ParamPanel.vue` 标签：`cx:'中心 X'、cy:'中心 Y'、x:'左上 X'、y:'左上 Y'、rotW:'旋转框长边'、rotH:'旋转框短边'、angleCount:'角度有效数'`。

**实测结果（T1~T8）**
- **T1 工件定位**：`mdemo_det1 示例·表面缺陷 v1` × `det-workpiece`：4/4，`angleCount=4`；四目标角度估计 15.95/6.34/1.97/-8.13°（真值 15.82/6.20/1.78/-7.62°），最大角差 **0.51°**；中心最大误差 **0.50px**（原 AABB 中心最大误差 1.58px，已改善）；`rotW/rotH` 例 53.3×39.8 / 49.3×31.1 / 55.1×44.9 / 60.8×34.2。
- **T2 旋转一致性**：场景整体旋转 +25° / -25°（Pillow expand）后 4/4，角度与真值偏移最大偏差 **0.40° / 0.52°**。
- **T3 字段语义**：`x/y/w/h` 为 AABB、`cx/cy` 为中心、`angle ∈ (-90,90]`、`rotW ≥ rotH`、`angleCount` 与有效框数一致，全部通过；关闭 `estimateAngle` 时 count/best/AABB 与开启时一致且无 `angle` 字段。
- **T4 旧 detect 示例**：划痕 3 处/0.914、污渍 3 处/0.893、凹坑 3 处/0.950、裂纹 2 处/0.871；默认无 `angle` 字段、`angleCount` 不下发，均正常。
- **T5 回退**：划痕场景强制开 `estimateAngle`：轮廓门槛不满足 → `angleCount=0`、无角度但 3 框/最高分不变，无崩溃；污渍/凹坑/裂纹开启时分别得到 3/3/2 个有效角度，计数与分数不变。
- **T6 性能**：交替 8 次测量：关闭中位 **53.8ms**、开启中位 **57.0ms**，增量 **3.2ms**（最小增量 2.6ms），≤5ms 达标。
- **T7 UI**：无头 Electron「生成示例 → 目标检测 → 工件定位」生成「工件定位示例 6」：节点命中 `4 处 · 工件×4 · 最高 0.96 · 置信度 · #1 X 470 Y 130 · 角度 15.9°`、判定值 4；参数面板出现「轮廓角度估计（旋转框）」「绘制角度」，运行结果显示 `角度有效数 4`；预览截图四目标均绘制旋转框/长轴线/圆点/角度弧，框下方 `X 150 Y 140` + `W 67 H 52 A 6.3 deg` 等两行文字清晰无重叠（初版中心文字与 #序号重叠，已改为框下两行）。
- **T8 构建**：后端 Release exe 20:29:54（源码 20:28:08）；前端 bundle `main-bvJQJoTM.js` 20:25:15（源码 20:23:01）；正式应用重启后验证在线。

**提交**：见 git log（`feat(yolo_detect): 工件定位示例角度估计与 X/Y 坐标标注`）。
