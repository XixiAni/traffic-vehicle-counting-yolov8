import numpy as np
from utils.config_loader import app_config


class VehicleTracker:
    """
    多目标车辆跟踪模块。  
    
    当前为基础占位实现，为每个检测框分配临时ID；  
    后续将替换为DeepSORT正式算法，实现跨帧目标匹配与轨迹持续跟踪。  
    """
    def __init__(self, max_age=None, n_init=None, max_iou_distance=None):
        """
        初始化跟踪器。  

        未传入的参数默认从全局配置中读取，支持外部传参覆盖。

        Args:
            max_age: 轨迹最大丢失帧数
            n_init: 轨迹确认所需连续帧数
            max_iou_distance: 轨迹与检测框匹配的最大IoU距离
        """
        self.max_age = max_age if max_age is not None else app_config.track_max_age
        self.n_init = n_init if n_init is not None else app_config.track_n_init
        self.max_iou_distance = max_iou_distance if max_iou_distance is not None else app_config.track_max_iou_distance
        self.tracks = []
        self.next_id = 1

    def update_params(self, max_age=None, n_init=None, max_iou_distance=None):
        """
        动态更新跟踪参数。

        Args:
            max_age: 新的最大丢失帧数，为None则不修改
            n_init: 新的轨迹确认帧数，为None则不修改
            max_iou_distance: 新的匹配IoU阈值，为None则不修改
        """
        if max_age is not None:
            self.max_age = max_age
        if n_init is not None:
            self.n_init = n_init
        if max_iou_distance is not None:
            self.max_iou_distance = max_iou_distance

    def update(self, dets_xyxy, confs, frame):
        """
        执行单帧跟踪更新。

        Args:
            dets_xyxy: np.ndarray，形状为(N, 4)，当前帧检测框坐标
            confs: np.ndarray，形状为(N,)，当前帧检测框置信度
            frame: 当前帧原始图像，用于后续外观特征提取

        Returns:
            list: 跟踪结果列表，每个元素格式为 [track_id, x1, y1, x2, y2, state]
                state取值为 confirmed / unconfirmed / lost
        """
        # 基础占位逻辑：为每个检测框分配临时ID，后续替换为DeepSORT正式实现
        tracks = []
        for i, (box, conf) in enumerate(zip(dets_xyxy, confs)):
            tracks.append([i + 1, *box, "confirmed"])
        return tracks
