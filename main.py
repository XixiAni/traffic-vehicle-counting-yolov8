import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import threading
import time
import os
from datetime import datetime
import numpy as np
from utils.config_loader import app_config
from core.detector import VehicleDetector
from core.tracker import VehicleTracker
from core.counter import TrafficCounter
from utils.gui_utils import update_canvas


class TrafficSystemApp(tk.Tk):
    """
    交通车辆检测、跟踪与计数系统主界面。

    采用标签页式布局，集成视频检测、参数配置、数据导出三大功能模块，  
    通过子线程处理视频帧循环，避免界面阻塞，实现检测-跟踪-计数全链路可视化。
    """
    def __init__(self):
        """初始化主窗口与全局状态。"""
        super().__init__()
        self.title("基于YOLOv8的交通车辆检测、跟踪与计数系统")
        self.geometry(f"{app_config.gui_window_width}x{app_config.gui_window_height}")
        self.resizable(False, False)

        # 全局运行状态
        self.video_running = False
        self.cap = None
        self.detector = None
        self.tracker = None
        self.counter = None

        # 界面绑定的配置变量
        self.model_path = tk.StringVar(value=app_config.detect_model_path)
        self.conf_thresh = tk.DoubleVar(value=app_config.detect_conf_thresh)
        self.line_pos_ratio = tk.DoubleVar(value=app_config.counter_line_pos_ratio)

        # 标签页容器
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self._build_detect_tab()
        self._build_config_tab()
        self._build_result_tab()

    def _build_detect_tab(self):
        """构建视频检测主页面。"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="  视频检测  ")

        # 控制栏
        ctrl_frame = ttk.Frame(tab)
        ctrl_frame.pack(fill=tk.X, padx=15, pady=10)
        ttk.Button(ctrl_frame, text="选择视频", command=self.choose_video).pack(side=tk.LEFT, padx=5)
        self.btn_start = ttk.Button(ctrl_frame, text="开始检测", command=self.start_detect)
        self.btn_start.pack(side=tk.LEFT, padx=5)
        self.btn_stop = ttk.Button(ctrl_frame, text="停止检测", command=self.stop_video, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=5)

        self.status_label = ttk.Label(ctrl_frame, text="状态：未启动", foreground="blue")
        self.status_label.pack(side=tk.LEFT, padx=20)

        # 画面显示区
        self.frame_label = tk.Label(tab, text="请选择视频并启动检测", relief=tk.SUNKEN)
        self.frame_label.pack(pady=10)

        # 计数显示区
        count_frame = ttk.LabelFrame(tab, text="实时车流统计")
        count_frame.pack(fill=tk.X, padx=15, pady=10)
        self.count_label = ttk.Label(count_frame, text="轿车：0 | 公交车：0 | 货车：0 | 总计：0")
        self.count_label.pack(padx=10, pady=5)

    def _build_config_tab(self):
        """构建参数配置页面。"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="  参数配置  ")
        set_frame = ttk.LabelFrame(tab, text="检测与跟踪参数")
        set_frame.pack(fill=tk.X, padx=15, pady=10)

        ttk.Label(set_frame, text="模型文件：").grid(row=0, column=0, padx=8, pady=8, sticky=tk.W)
        ttk.Entry(set_frame, textvariable=self.model_path, width=40).grid(row=0, column=1, padx=8, pady=8)
        ttk.Button(set_frame, text="浏览", command=self.choose_model).grid(row=0, column=2, padx=5)

        ttk.Label(set_frame, text="置信度阈值：").grid(row=1, column=0, padx=8, pady=8, sticky=tk.W)
        ttk.Scale(set_frame, from_=0.1, to=0.8, variable=self.conf_thresh,
                  orient=tk.HORIZONTAL, length=200).grid(row=1, column=1, padx=8, pady=8)
        ttk.Label(set_frame, textvariable=self.conf_thresh).grid(row=1, column=2, padx=5)

    def _build_result_tab(self):
        """构建数据导出页面。"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="  数据导出  ")

        info_frame = ttk.LabelFrame(tab, text="本次统计结果")
        info_frame.pack(fill=tk.X, padx=15, pady=10)
        self.export_result_label = ttk.Label(info_frame, text="请先完成视频检测，再导出结果")
        self.export_result_label.pack(padx=10, pady=10)

        btn_frame = ttk.Frame(tab)
        btn_frame.pack(fill=tk.X, padx=15, pady=10)
        ttk.Button(btn_frame, text="手动导出计数结果为CSV", command=self.export_csv).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="自动保存到report", command=self.auto_export_csv).pack(side=tk.LEFT, padx=5)

    def choose_video(self):
        """打开文件选择对话框，选取待检测的视频文件。"""
        path = filedialog.askopenfilename(filetypes=[("视频文件", "*.mp4 *.avi *.mov"), ("所有文件", "*.*")])
        if path:
            self.video_path = path
            self.status_label.config(text=f"已选择视频：{path.split('/')[-1]}", foreground="black")

    def choose_model(self):
        """打开文件选择对话框，选取YOLO模型权重文件。"""
        path = filedialog.askopenfilename(filetypes=[("YOLO模型", "*.pt"), ("所有文件", "*.*")])
        if path:
            self.model_path.set(path)

    def start_detect(self):
        """初始化核心模块并启动检测线程。"""
        if not hasattr(self, 'video_path') or not self.video_path:
            messagebox.showwarning("提示", "请先选择视频文件")
            return

        try:
            self.detector = VehicleDetector(self.model_path.get(), self.conf_thresh.get())
            self.tracker = VehicleTracker()
            self.counter = TrafficCounter(self.line_pos_ratio.get())
            self.counter.set_video_name(self.video_path)  # 记录视频名称
        except Exception as e:
            messagebox.showerror("初始化失败", str(e))
            return

        self.video_running = True
        # UI状态联动：运行中禁用开始，启用停止
        self.btn_start.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.status_label.config(text="状态：检测中", foreground="green")
        threading.Thread(target=self._detect_loop, daemon=True).start()

    def _detect_loop(self):
        """
        视频帧处理主循环，子线程运行。

        按顺序执行检测、跟踪、计数、可视化绘制，渲染到主界面，同步统计各环节耗时。
        """
        def _iou(box_a, box_b):
            """
            计算两个矩形框的交并比（IOU），用于轨迹与检测框的类别匹配。

            Args:
                box_a: 框A坐标 [x1, y1, x2, y2]
                box_b: 框B坐标 [x1, y1, x2, y2]

            Returns:
                float: 交并比值，取值范围0~1
            """
            x1 = max(box_a[0], box_b[0])
            y1 = max(box_a[1], box_b[1])
            x2 = min(box_a[2], box_b[2])
            y2 = min(box_a[3], box_b[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
            area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
            return inter / (area_a + area_b - inter + 1e-6)

        start_time = time.time()
        try:
            self.cap = cv2.VideoCapture(self.video_path)
            frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.counter.update_line_pos(frame_h)

            while self.video_running:
                ok, frame = self.cap.read()
                if not ok:
                    break

                # 1. 车辆检测 + 耗时统计
                t0 = time.time()
                xyxy, confs, clss = self.detector.detect(frame)
                t1 = time.time()
                detect_time = t1 - t0

                # 2. 目标跟踪 + 耗时统计
                tracks = self.tracker.update(xyxy, confs, frame)
                t2 = time.time()
                track_time = t2 - t1

                # 3. 构建轨迹-类别映射：IOU匹配替代索引对应
                id_cls_map = {}
                det_boxes = xyxy.tolist()
                for track in tracks:
                    tid, x1, y1, x2, y2, state = track
                    if state != "confirmed":
                        continue

                    # 遍历所有检测框，找IOU最大的对应项
                    max_iou_val = 0
                    best_cls = 2
                    for i, det_box in enumerate(det_boxes):
                        iou_val = _iou([x1, y1, x2, y2], det_box)
                        if iou_val > max_iou_val:
                            max_iou_val = iou_val
                            best_cls = clss[i]

                    # 最低IOU阈值兜底，避免误匹配
                    if max_iou_val > 0.3:
                        id_cls_map[tid] = best_cls

                # 4. 车流计数 + 耗时统计
                self.counter.update(tracks, id_cls_map)
                t3 = time.time()
                counter_time = t3 - t2

                # 记录单帧性能
                self.counter.record_performance(detect_time, track_time, counter_time)

                # 5. 可视化绘制
                cv2.line(frame, (0, self.counter.line_y), (frame.shape[1], self.counter.line_y), (0, 0, 255), 2)
                for track in tracks:
                    tid, x1, y1, x2, y2, _ = track
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(frame, f"ID:{tid}", (int(x1), int(y1) - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # 6. 渲染到GUI
                self.after(0, lambda: update_canvas(self.frame_label, frame,
                                                    app_config.gui_display_width,
                                                    app_config.gui_display_height))

                # 更新计数显示
                count_res = self.counter.get_count_result()
                total = sum(count_res.values())
                count_parts = [f"{app_config.detect_class_names[cls]}：{count_res.get(cls, 0)}"
                               for cls in app_config.detect_vehicle_classes]
                count_text = " | ".join(count_parts) + f" | 总计：{total}"
                self.after(0, lambda: self.count_label.config(text=count_text))

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("检测出错", str(e)))
        finally:
            total_time = time.time() - start_time
            if self.cap:
                self.cap.release()

            self.video_running = False
            self.counter.set_total_time(total_time)

            # 更新导出页性能结果
            perf = self.counter.get_performance_info()
            result_text = f"平均FPS：{perf['avg_fps']} | 总帧数：{perf['total_frames']} | 处理时长：{perf['total_time']}s"
            self.after(0, lambda: self.export_result_label.config(text=result_text))

            # 恢复UI按钮状态
            self.after(0, lambda: self.btn_start.config(state=tk.NORMAL))
            self.after(0, lambda: self.btn_stop.config(state=tk.DISABLED))
            self.after(0, lambda: self.status_label.config(text="状态：已停止", foreground="gray"))

    def stop_video(self):
        """停止视频检测，终止帧循环。"""
        self.video_running = False

    def destroy(self):
        """窗口销毁时释放所有资源。"""
        self.video_running = False
        if self.cap:
            self.cap.release()
        super().destroy()

    def export_csv(self):
        """导出计数结果到CSV文件。"""
        if self.counter is None:
            messagebox.showwarning("提示", "请先运行检测后再导出结果")
            return

        save_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV文件", "*.csv"), ("所有文件", "*.*")],
            initialfile="车流统计结果.csv"
        )
        if not save_path:
            return

        try:
            self.counter.export_to_csv(save_path)
            messagebox.showinfo("成功", f"结果已导出到：\n{save_path}")
        except Exception as e:
            messagebox.showerror("导出失败", str(e))

    def auto_export_csv(self):
        """自动导出CSV到report目录，文件名自动追加时间戳与视频名，无需手动选择路径。"""
        if self.counter is None:
            messagebox.showwarning("提示", "请先运行检测后再导出结果")
            return

        # 1. 拼接report目录绝对路径，自动创建目录
        base_dir = os.path.dirname(os.path.abspath(__file__))
        report_dir = os.path.join(base_dir, "report")
        os.makedirs(report_dir, exist_ok=True)

        # 2. 生成自动文件名：时间戳_视频名_车流统计结果.csv
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_name = os.path.splitext(os.path.basename(self.video_path))[0]  # 去掉原视频后缀
        filename = f"{timestamp}_{video_name}_车流统计结果.csv"
        save_path = os.path.join(report_dir, filename)

        # 3. 调用计数器执行导出
        try:
            self.counter.export_to_csv(save_path)
            messagebox.showinfo("成功", f"结果已自动保存到：\n{save_path}")
        except Exception as e:
            messagebox.showerror("导出失败", str(e))

if __name__ == "__main__":
    app = TrafficSystemApp()
    app.mainloop()
