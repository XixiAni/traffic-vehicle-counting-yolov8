from collections import defaultdict
from utils.config_loader import app_config


class TrafficCounter:
    """
    虚拟线车流计数模块。

    基于轨迹中心点的跨线行为完成计数，采用连续帧确认机制防抖，  
    支持按车辆类别分维度统计，避免重复计数与漏计数。
    """
    def __init__(self, line_pos_ratio=None):
        """
        初始化车流计数器。

        未传入的参数默认从全局配置中读取，支持外部传参覆盖。

        Args:
            line_pos_ratio: 虚拟检测线占画面高度的比例，取值范围0~1
        """
        self.line_pos_ratio = line_pos_ratio if line_pos_ratio is not None else app_config.counter_line_pos_ratio
        self.line_y = 0  # 虚拟线的实际像素纵坐标
        self.track_state = {}  # 存储每条轨迹的跨线状态
        self.counted_ids = set()  # 已完成计数的轨迹ID，用于去重
        self.count_result = defaultdict(int)  # 分类别计数结果

    def update_line_pos(self, frame_height):
        """
        根据视频帧高度计算虚拟线的实际像素位置。

        Args:
            frame_height: 视频帧的像素高度
        """
        self.line_y = int(frame_height * self.line_pos_ratio)

    def update(self, tracks, class_map):
        """
        执行单帧计数更新。

        Args:
            tracks: 跟踪结果列表，格式同VehicleTracker.update返回值
            class_map: dict，轨迹ID到类别ID的映射关系 {track_id: class_id}
        """
        for track in tracks:
            track_id, x1, y1, x2, y2, state = track
            if state != "confirmed":
                continue
            center_y = (y1 + y2) / 2
            # 初始化轨迹状态
            if track_id not in self.track_state:
                self.track_state[track_id] = {
                    "last_side": 1 if center_y > self.line_y else 0,
                    "cross_frames": 0
                }
                continue
            state_info = self.track_state[track_id]
            current_side = 1 if center_y > self.line_y else 0
            # 状态机：连续帧确认跨线，避免单帧抖动导致误判
            if current_side != state_info["last_side"]:
                state_info["cross_frames"] += 1
            else:
                state_info["cross_frames"] = max(0, state_info["cross_frames"] - 1)
            # 达到确认帧数且未计数过，触发计数
            if state_info["cross_frames"] >= app_config.counter_confirm_frames and track_id not in self.counted_ids:
                cls = class_map.get(track_id, 2)
                self.count_result[cls] += 1
                self.counted_ids.add(track_id)
            state_info["last_side"] = current_side

    def get_count_result(self):
        """
        获取当前分类别计数结果。
        
        Returns:
            dict: 类别ID到计数数量的映射
        """
        return dict(self.count_result)

    def reset(self):
        """重置所有计数状态与轨迹记录。"""
        self.track_state.clear()
        self.counted_ids.clear()
        self.count_result.clear()
