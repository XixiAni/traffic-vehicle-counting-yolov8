import csv
import os
from datetime import datetime
from collections import defaultdict
from utils.config_loader import app_config


class TrafficCounter:
    """
    虚拟线车流计数模块。

    基于轨迹中心点的跨线行为完成计数，采用连续帧确认机制防抖，  
    支持按车辆类别分维度统计，避免重复计数与漏计数，支持CSV结果导出。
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

        # 计数核心状态
        self.track_state = {}  # 存储每条轨迹的跨线状态
        self.counted_ids = set()  # 已完成计数的轨迹ID，用于去重
        self.count_result = defaultdict(int)  # 分类别计数结果
        self.video_name = ""  # 关联的视频文件名，用于导出记录

        # 性能统计状态
        self.total_frames = 0  # 总处理帧数
        self.total_time = 0.0  # 总处理时长（秒）
        self.detect_time_sum = 0.0  # 检测模块累计耗时
        self.track_time_sum = 0.0  # 跟踪模块累计耗时
        self.counter_time_sum = 0.0  # 计数模块累计耗时

    def update_line_pos(self, frame_height):
        """
        根据视频帧高度计算虚拟线的实际像素位置。

        Args:
            frame_height: 视频帧的像素高度
        """
        self.line_y = int(frame_height * self.line_pos_ratio)

    def set_video_name(self, video_path):
        """
        设置当前统计的视频文件名，用于导出CSV时记录。

        Args:
            video_path: 视频文件的完整路径
        """
        self.video_name = os.path.basename(video_path)

    def record_performance(self, detect_time, track_time, counter_time):
        """
        记录单帧各模块耗时，累加性能统计数据。

        Args:
            detect_time: 单帧检测耗时（秒）
            track_time: 单帧跟踪耗时（秒）
            counter_time: 单帧计数耗时（秒）
        """
        self.total_frames += 1
        self.detect_time_sum += detect_time
        self.track_time_sum += track_time
        self.counter_time_sum += counter_time

    def set_total_time(self, total_time):
        """
        设置总处理时长，用于计算平均FPS。

        Args:
            total_time: 总处理时长（秒）
        """
        self.total_time = total_time

    def update(self, tracks, class_map):
        """
        执行单帧计数更新。

        采用连续帧稳定确认机制：车辆持续稳定在新侧N帧才判定为有效跨线，避免单帧抖动误判。
        所有轨迹全程维护跨线状态，仅已确认轨迹触发计数，避免跨线过程中转正的车辆漏计。

        Args:
            tracks: 跟踪结果列表，格式同VehicleTracker.update返回值
            class_map: dict，轨迹ID到类别ID的映射关系 {track_id: class_id}
        """
        for track in tracks:
            track_id, x1, y1, x2, y2, state = track
            center_y = (y1 + y2) / 2

            # 首帧仅初始化轨迹状态，记录初始所在侧，不参与跨线判断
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
                # 侧边发生变化：更新基准侧，重置连续计数为1（当前帧为新侧第1帧）
                state_info["last_side"] = current_side
                state_info["cross_frames"] = 1
            else:
                # 侧边一致：已发生跨线则累计确认帧数，未跨线则保持0
                if state_info["cross_frames"] > 0:
                    state_info["cross_frames"] += 1

            # 满足三个条件触发计数：达到确认帧数 + 未重复计数 + 轨迹已确认
            if (state_info["cross_frames"] >= app_config.counter_confirm_frames
                    and track_id not in self.counted_ids
                    and state == "confirmed"):
                cls = class_map.get(track_id, 2)
                self.count_result[cls] += 1
                self.counted_ids.add(track_id)

    def get_count_result(self):
        """
        获取当前分类别计数结果。
        
        Returns:
            dict: 类别ID到计数数量的映射
        """
        return dict(self.count_result)

    def get_performance_info(self):
        """
        获取性能统计结果。

        Returns:
            dict: 包含FPS、各模块平均耗时的性能数据
        """
        if self.total_frames == 0:
            return {
                "avg_fps": 0,
                "total_frames": 0,
                "total_time": 0,
                "avg_detect": 0,
                "avg_track": 0,
                "avg_counter": 0
            }

        avg_fps = self.total_frames / self.total_time if self.total_time > 0 else 0
        return {
            "avg_fps": round(avg_fps, 2),
            "total_frames": self.total_frames,
            "total_time": round(self.total_time, 2),
            "avg_detect": round(self.detect_time_sum / self.total_frames * 1000, 2),  # 转毫秒
            "avg_track": round(self.track_time_sum / self.total_frames * 1000, 2),
            "avg_counter": round(self.counter_time_sum / self.total_frames * 1000, 2)
        }

    def export_to_csv(self, save_path):
        """
        将计数结果、性能指标与实验参数快照导出为CSV文件。

        Args:
            save_path: 导出文件的保存路径
        """
        total = sum(self.count_result.values())
        export_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        perf = self.get_performance_info()

        # 按类别ID顺序整理行数据
        rows = []
        for cls_id in sorted(app_config.detect_vehicle_classes):
            cls_name = app_config.detect_class_names.get(cls_id, f"类别{cls_id}")
            count = self.count_result.get(cls_id, 0)
            rows.append([cls_name, count])

        # 写入CSV
        with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            # 表头信息
            writer.writerow(["统计项", "内容"])
            writer.writerow(["视频文件", self.video_name])
            writer.writerow(["统计时间", export_time])
            writer.writerow(["虚拟线位置比例", self.line_pos_ratio])
            writer.writerow([])

            # 性能指标
            writer.writerow(["性能指标", "数值"])
            writer.writerow(["平均FPS", perf["avg_fps"]])
            writer.writerow(["总处理帧数", perf["total_frames"]])
            writer.writerow(["总处理时长(秒)", perf["total_time"]])
            writer.writerow(["平均检测耗时(毫秒/帧)", perf["avg_detect"]])
            writer.writerow(["平均跟踪耗时(毫秒/帧)", perf["avg_track"]])
            writer.writerow(["平均计数耗时(毫秒/帧)", perf["avg_counter"]])
            writer.writerow([])

            # 实验参数快照
            writer.writerow(["核心参数", "数值"])
            writer.writerow(["主置信度阈值", app_config.detect_conf_thresh])
            writer.writerow(["跟踪低阈值", app_config.detect_conf_low_thresh])
            writer.writerow(["轨迹最大丢失帧数", app_config.track_max_age])
            writer.writerow(["轨迹确认帧数", app_config.track_n_init])
            writer.writerow([])

            writer.writerow(["车辆类别", "计数数量"])
            # 分类别数据
            for row in rows:
                writer.writerow(row)
            writer.writerow([])
            writer.writerow(["总计", total])

    def reset(self):
        """重置所有计数状态、轨迹记录与性能统计。"""
        self.track_state.clear()
        self.counted_ids.clear()
        self.count_result.clear()
        self.video_name = ""

        self.total_frames = 0
        self.total_time = 0.0
        self.detect_time_sum = 0.0
        self.track_time_sum = 0.0
        self.counter_time_sum = 0.0
