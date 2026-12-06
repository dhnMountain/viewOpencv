// 算子与分类图标：统一使用 Element Plus 图标组件（@element-plus/icons-vue）
// 约定：同一分类内不复用；跨分类复用无妨，展示位置不同。
import {
  Picture, MoonNight, Brush, Operation, MagicStick, Moon, Switch,
  Sunny, Histogram, Sunrise, Aim, ScaleToOriginal, Sunset, ZoomIn,
  PartlyCloudy, BrushFilled, EditPen, Sell, Lightning, WindPower,
  Cloudy, MostlyCloudy, Filter, Magnet, Box, Grid, Umbrella, Collection,
  DataLine, TrendCharts, ArrowDownBold, Odometer, Minus,
  Compass, Share, Pouring, Rank, CopyDocument,
  SemiSelect, Select,
  Scissor, Guide,
  Flag, FullScreen, Football,
  Refresh, Crop, Coordinate, Position, Menu, RefreshRight, Connection,
  List, CircleCheck, Stamp, Star, StarFilled, DishDot, Grape, Key, Medal,
  Plus, DataBoard, PriceTag,
  Film, PictureFilled, CameraFilled, SwitchButton, VideoPlay,
  VideoCamera, VideoCameraFilled, Tickets,
  DataAnalysis, PieChart, Loading,
  Memo, Edit, FirstAidKit, Search, Trophy
} from '@element-plus/icons-vue'

export const CATEGORY_ICONS = {
  色彩: Brush,
  增强: MagicStick,
  滤波: Filter,
  边缘: DataLine,
  形态学: Grid,
  阈值: SemiSelect,
  分割: Scissor,
  形状: Trophy,
  几何: Coordinate,
  检测: Aim,
  视频: VideoCamera,
  分析: PieChart,
  绘制: Edit,
  修复: FirstAidKit,
  匹配: Search,
  定位: Aim,
  测量: ScaleToOriginal,
  识别: Tickets,
  逻辑: Select,
  通信: Share,
  序列: List,
  复合: Connection,
  双图: Share
}

export const OP_ICONS = {
  // 色彩
  gray: Picture,
  invert: MoonNight,
  cvt_color: Brush,
  channel: Operation,
  colormap: MagicStick,
  decolor: Moon,
  channel_swap: Switch,

  // 增强
  gamma: Sunny,
  equalize: Histogram,
  brightness: Sunrise,
  sharpen: Aim,
  normalize: ScaleToOriginal,
  tonemap: Sunset,
  detail_enhance: ZoomIn,
  edge_preserve: PartlyCloudy,
  stylization: BrushFilled,
  pencil_sketch: EditPen,
  color_change: Sell,
  illumination_change: Lightning,
  texture_flatten: WindPower,

  // 滤波
  gaussian: Cloudy,
  blur: MostlyCloudy,
  median: Filter,
  bilateral: Magnet,
  box: Box,
  gabor: Grid,
  nlmeans: Umbrella,
  pyrmeanshift: Collection,

  // 边缘
  canny: DataLine,
  sobel: TrendCharts,
  laplacian: ArrowDownBold,
  scharr: Odometer,
  lsd: Minus,

  // 形态学
  morph: Grid,
  distance: Compass,
  connected: Share,
  floodfill: Pouring,

  // 阈值
  threshold: SemiSelect,
  in_range: Select,

  // 分割
  grabcut: Scissor,
  watershed: Guide,

  // 形状
  convex_hull: Flag,
  min_circle: FullScreen,
  fit_ellipse: Football,

  // 几何
  resize: ScaleToOriginal,
  rotate: Refresh,
  flip: Switch,
  crop: Crop,
  pad: FullScreen,
  perspective: Coordinate,
  polar: Position,
  pyramid: Menu,
  transpose: RefreshRight,
  remap: Connection,

  // 检测
  contour: Aim,
  hough_lines: List,
  hough_circles: CircleCheck,
  qrcode: Stamp,
  harris: Star,
  shi_tomasi: StarFilled,
  fast: Lightning,
  blob: DishDot,
  mser: Grape,
  orb: Key,
  sift: Medal,
  corner_subpix: Plus,
  chessboard: DataBoard,
  aruco: PriceTag,

  // 视频
  frame_diff: Film,
  mog2: PictureFilled,
  knn_bg: CameraFilled,
  farneback: SwitchButton,
  lk_flow: VideoPlay,
  camshift: VideoCamera,
  mean_shift: VideoCameraFilled,
  accumulate: Tickets,

  // 分析
  hist: Histogram,
  stats: DataAnalysis,
  kmeans: PieChart,
  dft: Loading,

  // 绘制
  draw_text: Memo,
  draw_shape: Edit,

  // 修复
  inpaint: FirstAidKit,

  // 匹配
  template_match: Search,
  gray_match: Search,
  contour_match: Aim,
  multi_contour_match: Collection,
  fast_match: Lightning,
  high_precision_match: Aim,
  pose_align: Position,
  tile_crop: Crop,
  undistort_cam: Coordinate,
  feature_match: Search,
  sift_match: Connection,
  target_locate: Aim,
  angle_locate: Compass,
  calib_transform: Coordinate,
  backproject: Position,
  shape_match: Medal,
  ssim: Odometer,
  img_hash: Key,

  // 测量 / 识别
  gray_area: Histogram,
  color_area: Brush,
  gray_compare: DataLine,
  color_presence: Aim,
  code_read: PriceTag,
  ocr: Memo,

  // 逻辑
  condition: Select,
  result_output: Connection,
  robot_output: Share,

  // 复合
  edge_pipeline: TrendCharts,
  binarize_clean: Brush,
  blob_count: Grape,
  feature_presence: Aim,
  width_measure: ScaleToOriginal,
  spacing_measure: Rank,
  line_line_measure: Connection,
  parallel_line_measure: Minus,
  line_circle_measure: Aim,
  circle_circle_measure: Share,
  point_line_measure: Position,
  point_point_measure: Connection,
  caliper_array: Operation,
  color_sequence: List,
  enhance_auto: MagicStick,
  shape_locate: Aim,
  code_scan: Stamp,

  // 双图
  blend: Operation,
  concat: Rank,
  seamless_clone: CopyDocument,
  accumulate_product: DataLine
}

export function iconOf(op, category) {
  return OP_ICONS[op] || CATEGORY_ICONS[category] || Grid
}
