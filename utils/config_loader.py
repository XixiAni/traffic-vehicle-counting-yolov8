import sys
import os
from utils.yaml_reader import YamlReader


class ConfigLoader:
    """
    统一配置加载与校验器。

    集中管理所有框架配置的读取、默认值填充与基础合法性校验，  
    遵循fail-fast原则，配置错误、核心依赖缺失直接终止程序，避免运行时报错。  
    """

    def __init__(self, config_file: str = "config.yaml"):
        """
        初始化并加载全量配置，执行参数校验 + 核心依赖就绪性检查。

        Args:
            config_file: 配置文件名称，默认 config.yaml
        """
        self._config_file = config_file
        self._load_all_config()
        self._validate_config()
        self._check_model_weight()  # 新增：权重就绪性检查

    def _load_all_config(self) -> None:
        """一次性读取所有配置分组，填充到实例属性。"""
        cfg = YamlReader.read_file(self._config_file)

        # 检测模块配置
        detect_cfg = cfg.get("detect", {})
        self.detect_model_path = detect_cfg.get("model_path", "yolov8n.pt")
        self.detect_conf_thresh = detect_cfg.get("conf_thresh", 0.25)
        self.detect_conf_low_thresh = detect_cfg.get("conf_low_thresh", 0.15)
        self.detect_iou_thresh = detect_cfg.get("iou_thresh", 0.45)
        self.detect_vehicle_classes = detect_cfg.get("vehicle_classes", [2, 5, 7])
        self.detect_class_names = detect_cfg.get("class_names", {2: "轿车", 5: "公交车", 7: "货车"})

        # 跟踪模块配置
        track_cfg = cfg.get("track", {})
        self.track_max_age = track_cfg.get("max_age", 30)
        self.track_n_init = track_cfg.get("n_init", 3)
        self.track_max_iou_distance = track_cfg.get("max_iou_distance", 0.7)
        self.track_max_cosine_distance = track_cfg.get("max_cosine_distance", 0.3)
        self.track_nn_budget = track_cfg.get("nn_budget", 100)
        self.track_embedder = track_cfg.get("embedder", "mobilenet")

        # 计数模块配置
        counter_cfg = cfg.get("counter", {})
        self.counter_line_pos_ratio = counter_cfg.get("line_pos_ratio", 0.6)
        self.counter_confirm_frames = counter_cfg.get("confirm_frames", 3)

        # GUI配置
        gui_cfg = cfg.get("gui", {})
        self.gui_window_width = gui_cfg.get("window_width", 1080)
        self.gui_window_height = gui_cfg.get("window_height", 720)
        self.gui_display_width = gui_cfg.get("display_width", 800)
        self.gui_display_height = gui_cfg.get("display_height", 500)

    def _validate_config(self) -> None:
        """集中校验核心配置合法性，聚合错误后统一输出。"""
        errors = []

        # 检测参数校验
        if not isinstance(self.detect_conf_thresh, (int, float)) or not 0 < self.detect_conf_thresh < 1:
            errors.append(f"detect.conf_thresh 非法，期望0~1之间的数字，实际：{self.detect_conf_thresh}")
        if not isinstance(self.detect_conf_low_thresh, (int, float)) or not 0 < self.detect_conf_low_thresh < 1:
            errors.append(f"detect.conf_low_thresh 非法，期望0~1之间的数字，实际：{self.detect_conf_low_thresh}")
        if self.detect_conf_low_thresh >= self.detect_conf_thresh:
            errors.append("detect.conf_low_thresh 必须小于 conf_thresh，否则双阈值遮挡召回机制失效")
        if not isinstance(self.detect_vehicle_classes, list) or len(self.detect_vehicle_classes) == 0:
            errors.append("detect.vehicle_classes 非法，期望非空列表")


        # 跟踪参数校验
        if not isinstance(self.track_max_age, int) or self.track_max_age <= 0:
            errors.append(f"track.max_age 非法，期望正整数，实际：{self.track_max_age}")
        if not isinstance(self.track_n_init, int) or self.track_n_init <= 0:
            errors.append(f"track.n_init 非法，期望正整数，实际：{self.track_n_init}")
        if not isinstance(self.track_max_cosine_distance, (int, float)) or not 0 < self.track_max_cosine_distance < 1:
             errors.append(f"track.max_cosine_distance 非法，期望0~1之间的数字，实际：{self.track_max_cosine_distance}")
        if not isinstance(self.track_nn_budget, int) or self.track_nn_budget <= 0:
             errors.append(f"track.nn_budget 非法，期望正整数，实际：{self.track_nn_budget}")

        # 计数参数校验
        if not isinstance(self.counter_line_pos_ratio, (int, float)) or not 0 < self.counter_line_pos_ratio < 1:
            errors.append(f"counter.line_pos_ratio 非法，期望0~1之间的数字，实际：{self.counter_line_pos_ratio}")

        if errors:
            print("\n❌ 配置校验失败，共发现 {} 处问题：".format(len(errors)))
            for idx, err in enumerate(errors, 1):
                print("  {}. {}".format(idx, err))
            print("\n请修正 config/config.yaml 后重新运行")
            sys.exit(1)

    def _check_model_weight(self) -> None:
        """
        fail-fast核心依赖检查

        检查YOLO模型权重文件是否就绪，不存在则触发官方自动下载，下载失败直接终止程序。  
        适配PyTorch 2.6+ weights_only默认开启的安全策略。
        """
        import torch
        from ultralytics import YOLO
        import functools
        # 全局适配：关闭weights_only默认校验，官方预训练权重来源可信，无安全风险
        _original_torch_load = torch.load
        torch.load = functools.partial(_original_torch_load, weights_only=False)

        model_path = self.detect_model_path
        if os.path.exists(model_path):
            print(f"✅ 模型权重已就绪：{model_path}")
            return
        print(f"⚠️  未检测到模型权重文件 {model_path}，正在自动下载预训练权重...")
        try:
            YOLO(model_path)
            if os.path.exists(model_path):
                print(f"✅ 模型权重下载完成：{model_path}")
            else:
                raise RuntimeError("下载完成但文件未找到")
        except Exception as e:
            print(f"\n❌ 模型权重下载失败：{str(e)}")
            print("请检查网络连接，或手动将权重文件放置到config.yaml中detect.model_path配置项指定的路径；推荐：项目根目录")
            sys.exit(1)

# 全局单例，业务模块直接导入使用
app_config = ConfigLoader()
