import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort
from utils.config_loader import app_config


class VehicleTracker:
    """
    多目标车辆跟踪模块，基于DeepSORT算法实现。  
    
    结合卡尔曼运动预测与匈牙利数据关联，实现跨帧目标的连续跟踪，  
    支持遮挡场景下的轨迹维持，为车流计数提供稳定的目标ID。  
    """
    def __init__(self, max_age=None, n_init=None, max_iou_distance=None, max_cosine_distance=None, nn_budget=None, embedder=None):
        """
        初始化DeepSORT跟踪器。

        未传入的参数默认从全局配置中读取，支持外部传参覆盖。

        Args:
            max_age: 轨迹最大丢失帧数
            n_init: 轨迹确认所需连续帧数
            max_iou_distance: 轨迹与检测框匹配的最大IoU距离
            max_cosine_distance: 外观特征余弦距离阈值
            nn_budget: 特征库样本容量上限
            embedder: 外观特征提取器选型
        """
        self.max_age = max_age if max_age is not None else app_config.track_max_age
        self.n_init = n_init if n_init is not None else app_config.track_n_init
        self.max_iou_distance = max_iou_distance if max_iou_distance is not None else app_config.track_max_iou_distance
        self.max_cosine_distance = max_cosine_distance if max_cosine_distance is not None else app_config.track_max_cosine_distance
        self.nn_budget = nn_budget if nn_budget is not None else app_config.track_nn_budget
        self.embedder = embedder if embedder is not None else app_config.track_embedder

        # 初始化DeepSORT核心实例，关闭自带的检测器，仅用跟踪能力
        self.tracker = DeepSort(
            max_age=self.max_age,
            n_init=self.n_init,
            max_iou_distance=self.max_iou_distance,
            max_cosine_distance=self.max_cosine_distance,
            nn_budget=self.nn_budget,
            embedder=self.embedder
        )

    def update_params(self, max_age=None, n_init=None, max_iou_distance=None, max_cosine_distance=None, nn_budget=None):
        """
        动态更新跟踪参数。

        注意：DeepSORT实例初始化后参数不可动态修改，需重建实例，  
        此处保留接口兼容，用于运行时修改后重启检测时生效。  

        Args:
            max_age: 新的最大丢失帧数，为None则不修改
            n_init: 新的轨迹确认帧数，为None则不修改
            max_iou_distance: 新的匹配IoU阈值，为None则不修改
            max_cosine_distance: 新的外观特征阈值，为None则不修改
            nn_budget: 新的特征库容量，为None则不修改
        """
        if max_age is not None:
            self.max_age = max_age
        if n_init is not None:
            self.n_init = n_init
        if max_iou_distance is not None:
            self.max_iou_distance = max_iou_distance
        if max_cosine_distance is not None:
            self.max_cosine_distance = max_cosine_distance
        if nn_budget is not None:
            self.nn_budget = nn_budget

    def update(self, dets_xyxy, confs, frame):
        """
        执行单帧跟踪更新。

        Args:
            dets_xyxy: np.ndarray，形状为(N, 4)，当前帧检测框坐标（xyxy格式）
            confs: np.ndarray，形状为(N,)，当前帧检测框置信度
            frame: 当前帧原始图像，用于提取外观特征

        Returns:
            list: 跟踪结果列表，每个元素格式为 [track_id, x1, y1, x2, y2, state]
                state取值为 confirmed / unconfirmed / lost
        """
        # 无检测目标时，直接更新跟踪器并返回空列表
        if len(dets_xyxy) == 0:
            self.tracker.update_tracks([], frame=frame)
            return []

        # 格式转换：将检测输出适配为DeepSORT要求的输入格式；numpy数组→[框坐标， 置信度]列表
        # DeepSORT要求输入：[[x1, y1, x2, y2, confidence], ...]
        detections = []
        for box, conf in zip(dets_xyxy, confs):
            detections.append([box.tolist(), conf])

        # 执行跟踪更新
        tracks = self.tracker.update_tracks(detections, frame=frame)

        # 格式转换：将DeepSORT输出转为定义的标准格式；返回对象→[track_id, x1, y1, x2, y2, state]
        result = []
        for track in tracks:
            # 跳过未确认且不可见的轨迹，避免噪声
            if not track.is_confirmed() and track.time_since_update > 1:
                continue

            # 获取轨迹框坐标（tlbr = top left bottom right，即xyxy）
            x1, y1, x2, y2 = track.to_tlbr()

            # 映射状态
            if track.is_confirmed():
                state = "confirmed"
            elif track.time_since_update > 0:
                state = "lost"
            else:
                state = "unconfirmed"

            result.append([
                int(track.track_id),
                float(x1), float(y1), float(x2), float(y2),
                state
            ])

        return result
