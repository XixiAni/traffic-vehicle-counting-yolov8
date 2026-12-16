import cv2
from PIL import Image, ImageTk


def update_canvas(label_widget, frame, display_width, display_height):
    """
    将OpenCV格式的帧渲染到Tkinter Label控件上。

    Args:
        label_widget: Tkinter Label控件，用于承载显示画面
        frame: OpenCV BGR格式的单帧图像
        display_width: 显示区域的宽度（像素）
        display_height: 显示区域的高度（像素）
    """
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb)
    img = img.resize((display_width, display_height), Image.Resampling.LANCZOS)
    imgtk = ImageTk.PhotoImage(image=img)
    label_widget.imgtk = imgtk
    label_widget.config(image=imgtk)


def safe_crop(frame, x1, y1, x2, y2):
    """
    带边界保护的图像裁剪，避免坐标越界导致报错。

    Args:
        frame: 原始图像
        x1: 裁剪区域左上角x坐标
        y1: 裁剪区域左上角y坐标
        x2: 裁剪区域右下角x坐标
        y2: 裁剪区域右下角y坐标

    Returns:
        np.ndarray: 裁剪后的图像区域
    """
    h, w = frame.shape[:2]
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(w, int(x2))
    y2 = min(h, int(y2))
    return frame[y1:y2, x1:x2]
