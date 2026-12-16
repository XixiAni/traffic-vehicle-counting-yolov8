import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import threading
import numpy as np

from utils.config_loader import app_config
from core.detector import VehicleDetector
from core.tracker import VehicleTracker
from core.counter import TrafficCounter
from utils.gui_utils import update_canvas


class TrafficSystemApp(tk.Tk):
    """
    交通车辆检测与计数系统主界面。

    采用标签页式布局，集成视频检测、参数配置、数据导出三大功能模块，  
    通过子线程处理视频帧循环，避免界面阻塞，实现检测-跟踪-计数全链路可视化。
    """
    def __init__(self):
        """初始化主窗口与全局状态。"""
        super().__init__()
        self.title("基于YOLOv8的交通车辆检测与计数系统")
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
        ttk.Button(ctrl_frame, text="开始检测", command=self.start_detect).pack(side=tk.LEFT, padx=5)
        ttk.Button(ctrl_frame, text="停止检测", command=self.stop_video, state=tk.DISABLED).pack(side=tk.LEFT, padx=5)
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
        ttk.Label(tab, text="后续实现CSV计数数据导出功能", foreground="gray").pack(pady=50)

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
        except Exception as e:
            messagebox.showerror("初始化失败", str(e))
            return

        self.video_running = True
        self.status_label.config(text="状态：检测中", foreground="green")
        threading.Thread(target=self._detect_loop, daemon=True).start()

    def _detect_loop(self):
        """
        视频帧处理主循环，子线程运行。

        按顺序执行检测、跟踪、计数、可视化绘制，最终渲染到主界面。
        """
        try:
            self.cap = cv2.VideoCapture(self.video_path)
            frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.counter.update_line_pos(frame_h)

            while self.video_running:
                ok, frame = self.cap.read()
                if not ok:
                    break
                # 1. 车辆检测
                xyxy, confs, clss = self.detector.detect(frame)
                # 2. 目标跟踪
                tracks = self.tracker.update(xyxy, confs, frame)
                # 3. 车流计数
                id_cls_map = {track[0]: clss[i] for i, track in enumerate(tracks) if i < len(clss)}
                self.counter.update(tracks, id_cls_map)

                # 4. 可视化绘制
                cv2.line(frame, (0, self.counter.line_y), (frame.shape[1], self.counter.line_y), (0, 0, 255), 2)
                for track in tracks:
                    tid, x1, y1, x2, y2, _ = track
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(frame, f"ID:{tid}", (int(x1), int(y1) - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # 5. 渲染到GUI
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
            if self.cap:
                self.cap.release()
            self.video_running = False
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


if __name__ == "__main__":
    app = TrafficSystemApp()
    app.mainloop()
