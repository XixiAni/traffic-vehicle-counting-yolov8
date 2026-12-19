import numpy as np
from ultralytics import YOLO
from utils.config_loader import app_config


class VehicleDetector:
    """
    车辆检测模块，基于YOLOv8实现单帧车辆目标检测。
    
    采用双置信度阈值设计，主阈值用于有效目标判定，低阈值用于遮挡场景跟踪召回，
    输出标准化检测框、置信度与类别结果，作为下游跟踪模块的输入源。
    """
    def __init__(self, model_path=None, conf_thresh=None, conf_low_thresh=None, iou_thresh=None):
        """
        初始化车辆检测器。  

        未传入的参数默认从全局配置中读取，支持外部传参覆盖。  

        Args:
            model_path: YOLO模型权重文件路径
            conf_thresh: 置信度阈值，低于该值的检测框被过滤
            conf_low_thresh: 跟踪匹配低阈值，遮挡召回用
            iou_thresh: 非极大抑制IoU阈值，用于去除重叠冗余框
        """
        self.model = YOLO(model_path or app_config.detect_model_path)
        self.conf_thresh = conf_thresh if conf_thresh is not None else app_config.detect_conf_thresh
        self.conf_low_thresh = conf_low_thresh if conf_low_thresh is not None else app_config.detect_conf_low_thresh
        self.iou_thresh = iou_thresh if iou_thresh is not None else app_config.detect_iou_thresh

    def update_params(self, conf_thresh=None, conf_low_thresh=None, iou_thresh=None):
        """
        动态更新检测参数，支持GUI运行时调节。  

        Args:
            conf_thresh: 新的置信度阈值，为None则不修改
            conf_low_thresh: 新的跟踪低阈值，为None则不修改
            iou_thresh: 新的IoU阈值，为None则不修改
        """
        if conf_thresh is not None:
            self.conf_thresh = conf_thresh
        if conf_low_thresh is not None:
            self.conf_low_thresh = conf_low_thresh
        if iou_thresh is not None:
            self.iou_thresh = iou_thresh

    def detect(self, frame):
        """
        执行单帧车辆检测，使用低阈值输出全量候选框，支撑遮挡召回。  

        Args:
            frame: OpenCV BGR格式的单帧图像

        Returns:
            tuple: 包含三个元素的元组
                - xyxy: np.ndarray，形状为(N, 4)，检测框左上角与右下角坐标
                - confs: np.ndarray，形状为(N,)，每个检测框的置信度
                - clss: np.ndarray，形状为(N,)，每个检测框的类别ID
        """
        results = self.model(
            frame,
            conf=self.conf_low_thresh,  # 推理用低阈值，输出更多候选框供跟踪匹配
            iou=self.iou_thresh,
            classes=app_config.detect_vehicle_classes,
            verbose=False
        )
        boxes = results[0].boxes
        if len(boxes) == 0:
            return np.empty((0, 4)), np.empty(0), np.empty(0)

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        return xyxy, confs, clss
