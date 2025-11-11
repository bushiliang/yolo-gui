import sys
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QComboBox, QSlider, QFileDialog,
                             QWidget, QSpinBox, QDoubleSpinBox, QProgressBar,
                             QListWidget, QTabWidget, QGroupBox, QTextEdit)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage
from ultralytics import YOLO
import threading
import time


class DetectionThread(QThread):
    """检测线程，避免界面卡顿"""
    finished = pyqtSignal(object)
    progress = pyqtSignal(int)

    def __init__(self, model, source, imgsz, conf):
        super().__init__()
        self.model = None
        self.current_image = None
        self.video_capture = None
        self.camera_active = False
        self.detection_thread = None
        self.batch_files = []
        self.current_batch_index = 0
        self.save_path = "./results"  # 默认保存路径
        self.init_ui()

    def run(self):
        try:
            results = self.model.predict(
                source=self.source,
                imgsz=self.imgsz,
                conf=self.conf,
                stream=True  # 用于视频流处理
            )
            self.finished.emit(results)
        except Exception as e:
            self.finished.emit(e)


class YOLOv12GUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = None
        self.current_image = None
        self.video_capture = None
        self.camera_active = False
        self.detection_thread = None
        self.batch_files = []
        self.current_batch_index = 0
        self.save_path = os.path.abspath("./results")  # 确保使用绝对路径
        os.makedirs(self.save_path, exist_ok=True)  # 确保文件夹存在
        self.init_ui()  # 这行保持在最后

    def init_ui(self):
        self.setWindowTitle("YOLOv12 目标检测系统 - 批量/视频/实时检测")
        self.setGeometry(100, 100, 1400, 900)

        # 中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)

        # 左侧控制面板
        control_panel = self.create_control_panel()
        main_layout.addWidget(control_panel, 1)

        # 右侧显示区域（标签页）
        display_tabs = self.create_display_tabs()
        main_layout.addWidget(display_tabs, 3)

    def create_control_panel(self):
        panel = QWidget()
        layout = QVBoxLayout()

        # 模型选择区域
        model_group = QGroupBox("模型设置")
        model_layout = QVBoxLayout()

        model_layout.addWidget(QLabel("选择模型:"))
        self.model_combo = QComboBox()
        model_files = [f for f in os.listdir('.') if f.endswith('.pt') and 'yolo' in f.lower()]
        self.model_combo.addItems(model_files if model_files else ["yolov12n.pt", "yolov12s.pt"])
        model_layout.addWidget(self.model_combo)

        self.load_btn = QPushButton("加载模型")
        self.load_btn.clicked.connect(self.load_model)
        model_layout.addWidget(self.load_btn)

        model_group.setLayout(model_layout)
        layout.addWidget(model_group)

        # 检测参数区域
        param_group = QGroupBox("检测参数")
        param_layout = QVBoxLayout()

        param_layout.addWidget(QLabel("图像尺寸:"))
        self.size_spin = QSpinBox()
        self.size_spin.setRange(320, 1280)
        self.size_spin.setValue(640)
        param_layout.addWidget(self.size_spin)

        param_layout.addWidget(QLabel("置信度阈值:"))
        self.conf_slider = QDoubleSpinBox()
        self.conf_slider.setRange(0.01, 1.0)
        self.conf_slider.setValue(0.25)
        self.conf_slider.setSingleStep(0.01)
        param_layout.addWidget(self.conf_slider)

        param_group.setLayout(param_layout)
        layout.addWidget(param_group)

        # 检测模式选择
        mode_group = QGroupBox("检测模式")
        mode_layout = QVBoxLayout()

        self.single_image_btn = QPushButton("单张图像检测")
        self.single_image_btn.clicked.connect(self.upload_single_image)
        mode_layout.addWidget(self.single_image_btn)

        self.batch_images_btn = QPushButton("批量图像检测")
        self.batch_images_btn.clicked.connect(self.upload_batch_images)
        mode_layout.addWidget(self.batch_images_btn)

        self.video_btn = QPushButton("视频文件检测")
        self.video_btn.clicked.connect(self.upload_video)
        mode_layout.addWidget(self.video_btn)

        self.camera_btn = QPushButton("开启摄像头检测")
        self.camera_btn.clicked.connect(self.toggle_camera)
        mode_layout.addWidget(self.camera_btn)

        self.stop_btn = QPushButton("停止检测")
        self.stop_btn.clicked.connect(self.stop_detection)
        self.stop_btn.setEnabled(False)
        mode_layout.addWidget(self.stop_btn)

        mode_group.setLayout(mode_layout)
        layout.addWidget(mode_group)

        # 批量检测控制
        batch_group = QGroupBox("批量检测控制")
        batch_layout = QVBoxLayout()

        self.batch_progress = QProgressBar()
        batch_layout.addWidget(self.batch_progress)

        self.prev_btn = QPushButton("上一张")
        self.prev_btn.clicked.connect(self.previous_image)
        self.prev_btn.setEnabled(False)
        batch_layout.addWidget(self.prev_btn)

        self.next_btn = QPushButton("下一张")
        self.next_btn.clicked.connect(self.next_image)
        self.next_btn.setEnabled(False)
        batch_layout.addWidget(self.next_btn)

        batch_group.setLayout(batch_layout)
        layout.addWidget(batch_group)
        # 添加保存设置区域
        save_group = QGroupBox("结果保存设置")
        save_layout = QVBoxLayout()

        self.save_checkbox = QPushButton("设置保存路径")
        self.save_checkbox.clicked.connect(self.set_save_path)
        save_layout.addWidget(self.save_checkbox)

        self.save_label = QLabel(f"当前保存路径: {self.save_path}")
        save_layout.addWidget(self.save_label)

        save_group.setLayout(save_layout)
        layout.addWidget(save_group)
        # 状态信息
        status_group = QGroupBox("状态信息")
        status_layout = QVBoxLayout()

        self.status_text = QTextEdit()
        self.status_text.setMaximumHeight(150)
        self.status_text.setReadOnly(True)
        status_layout.addWidget(self.status_text)

        status_group.setLayout(status_layout)
        layout.addWidget(status_group)

        layout.addStretch()
        panel.setLayout(layout)
        return panel

    def set_save_path(self):
        """设置结果保存路径"""
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "选择保存文件夹",
            self.save_path  # 使用当前路径作为默认选项
        )
        if folder_path:
            self.save_path = os.path.abspath(folder_path)  # 转换为绝对路径
            os.makedirs(self.save_path, exist_ok=True)
            self.save_label.setText(f"当前保存路径: {self.save_path}")
            self.update_status(f"结果将保存至: {self.save_path}")

    def create_display_tabs(self):
        """创建标签页显示区域"""
        tabs = QTabWidget()

        # 单张图像标签页
        single_tab = QWidget()
        single_layout = QVBoxLayout()
        self.single_image_label = QLabel()
        self.single_image_label.setAlignment(Qt.AlignCenter)
        self.single_image_label.setMinimumSize(800, 600)
        self.single_image_label.setStyleSheet("border: 1px solid black;")
        single_layout.addWidget(self.single_image_label)
        single_tab.setLayout(single_layout)
        tabs.addTab(single_tab, "单张图像")

        # 批量图像标签页
        batch_tab = QWidget()
        batch_layout = QVBoxLayout()
        self.batch_list = QListWidget()
        self.batch_list.itemClicked.connect(self.on_batch_item_clicked)
        batch_layout.addWidget(self.batch_list)

        self.batch_image_label = QLabel()
        self.batch_image_label.setAlignment(Qt.AlignCenter)
        self.batch_image_label.setMinimumSize(800, 600)
        self.batch_image_label.setStyleSheet("border: 1px solid black;")
        batch_layout.addWidget(self.batch_image_label)
        batch_tab.setLayout(batch_layout)
        tabs.addTab(batch_tab, "批量图像")

        # 视频检测标签页
        video_tab = QWidget()
        video_layout = QVBoxLayout()
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(800, 600)
        self.video_label.setStyleSheet("border: 1px solid black;")
        video_layout.addWidget(self.video_label)
        video_tab.setLayout(video_layout)
        tabs.addTab(video_tab, "视频检测")

        return tabs

    def load_model(self):
        try:
            model_name = self.model_combo.currentText()
            self.model = YOLO(model_name)
            self.update_status(f"模型 {model_name} 加载成功")
            self.enable_detection_buttons(True)
        except Exception as e:
            self.update_status(f"模型加载失败: {str(e)}")

    def upload_single_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图像", "", "图像文件 (*.jpg *.jpeg *.png *.bmp)")
        if file_path:
            self.current_image = cv2.imread(file_path)
            self.display_single_image(self.current_image)
            self.detect_single_image()

    def upload_batch_images(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择批量图像", "", "图像文件 (*.jpg *.jpeg *.png *.bmp)")
        if files:
            self.batch_files = files
            self.current_batch_index = 0
            self.batch_list.clear()
            self.batch_list.addItems([os.path.basename(f) for f in files])
            self.batch_progress.setMaximum(len(files))
            self.batch_progress.setValue(0)
            self.prev_btn.setEnabled(True)
            self.next_btn.setEnabled(True)
            self.process_batch_images()

    def upload_video(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "", "视频文件 (*.mp4 *.avi *.mov *.mkv)")
        if file_path:
            self.start_video_detection(file_path)

    def toggle_camera(self):
        if not self.camera_active:
            self.start_camera_detection()
        else:
            self.stop_camera_detection()

    def start_camera_detection(self):
        self.camera_active = True
        self.camera_btn.setText("关闭摄像头")
        self.enable_detection_buttons(False)
        self.stop_btn.setEnabled(True)

        # 开启摄像头
        self.video_capture = cv2.VideoCapture(0)
        if not self.video_capture.isOpened():
            self.update_status("无法打开摄像头")
            return

        self.camera_timer = QTimer()
        self.camera_timer.timeout.connect(self.process_camera_frame)
        self.camera_timer.start(30)  # 约30fps
        self.update_status("摄像头检测已启动")

    def stop_camera_detection(self):
        self.camera_active = False
        self.camera_btn.setText("开启摄像头检测")
        self.enable_detection_buttons(True)
        self.stop_btn.setEnabled(False)

        if hasattr(self, 'camera_timer'):
            self.camera_timer.stop()
        if self.video_capture:
            self.video_capture.release()
        self.update_status("摄像头检测已停止")

    def start_video_detection(self, video_path):
        self.video_capture = cv2.VideoCapture(video_path)
        if not self.video_capture.isOpened():
            self.update_status("无法打开视频文件")
            return

        self.video_timer = QTimer()
        self.video_timer.timeout.connect(self.process_video_frame)
        self.video_timer.start(33)  # 约30fps
        self.update_status(f"视频检测已启动: {os.path.basename(video_path)}")
        self.enable_detection_buttons(False)
        self.stop_btn.setEnabled(True)

    def process_camera_frame(self):
        if self.video_capture and self.video_capture.isOpened():
            ret, frame = self.video_capture.read()
            if ret and self.model:
                results = self.model.predict(
                    source=frame,
                    imgsz=self.size_spin.value(),
                    conf=self.conf_slider.value()
                )
                annotated_frame = results[0].plot()
                self.display_video_frame(annotated_frame)

                # 如果是第一次处理摄像头帧，创建视频写入器
                if not hasattr(self, 'camera_writer'):
                    height, width, _ = annotated_frame.shape
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    output_path = os.path.join(self.save_path, f"result_camera_{int(time.time())}.mp4")
                    self.camera_writer = cv2.VideoWriter(output_path, fourcc, 30, (width, height))
                    self.update_status(f"摄像头结果将保存至 {output_path}")

                self.camera_writer.write(annotated_frame)

    def process_video_frame(self):
        if self.video_capture and self.video_capture.isOpened():
            ret, frame = self.video_capture.read()
            if ret and self.model:
                results = self.model.predict(
                    source=frame,
                    imgsz=self.size_spin.value(),
                    conf=self.conf_slider.value()
                )
                annotated_frame = results[0].plot()
                self.display_video_frame(annotated_frame)

                # 如果是第一次处理视频帧，创建视频写入器
                if not hasattr(self, 'video_writer'):
                    height, width, _ = annotated_frame.shape
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    output_path = os.path.join(self.save_path, f"result_video_{int(time.time())}.mp4")
                    self.video_writer = cv2.VideoWriter(output_path, fourcc, 30, (width, height))
                    self.update_status(f"视频结果将保存至 {output_path}")

                self.video_writer.write(annotated_frame)
            else:
                # 视频结束
                self.video_timer.stop()
                self.video_capture.release()
                if hasattr(self, 'video_writer'):
                    self.video_writer.release()
                    delattr(self, 'video_writer')
                self.enable_detection_buttons(True)
                self.stop_btn.setEnabled(False)
                self.update_status("视频检测完成并已保存")

    def detect_single_image(self):
        if self.model and self.current_image is not None:
            try:
                results = self.model.predict(
                    source=self.current_image,
                    imgsz=self.size_spin.value(),
                    conf=self.conf_slider.value()
                )
                annotated_image = results[0].plot()
                self.display_single_image(annotated_image)

                # 添加保存功能
                save_path = os.path.join(self.save_path, f"result_{int(time.time())}.jpg")
                cv2.imwrite(save_path, annotated_image)
                self.update_status(f"单张图像检测完成, 结果已保存至 {save_path}")

            except Exception as e:
                self.update_status(f"检测失败: {str(e)}")

    def process_batch_images(self):
        if self.batch_files and self.model:
            if self.current_batch_index < len(self.batch_files):
                file_path = self.batch_files[self.current_batch_index]
                try:
                    image = cv2.imread(file_path)
                    results = self.model.predict(
                        source=image,
                        imgsz=self.size_spin.value(),
                        conf=self.conf_slider.value()
                    )
                    annotated_image = results[0].plot()

                    # 修改保存方式，使用原文件名前缀+时间戳
                    filename = os.path.basename(file_path)
                    name, ext = os.path.splitext(filename)
                    output_path = os.path.join(self.save_path, f"result_{name}_{int(time.time())}{ext}")
                    cv2.imwrite(output_path, annotated_image)

                    self.display_batch_image(annotated_image, filename)
                    self.batch_progress.setValue(self.current_batch_index + 1)
                    self.update_status(f"已完成: {filename}, 结果已保存至 {output_path}")

                except Exception as e:
                    self.update_status(f"处理失败 {file_path}: {str(e)}")

    def previous_image(self):
        if self.current_batch_index > 0:
            self.current_batch_index -= 1
            self.process_batch_images()

    def next_image(self):
        if self.current_batch_index < len(self.batch_files) - 1:
            self.current_batch_index += 1
            self.process_batch_images()

    def on_batch_item_clicked(self, item):
        index = self.batch_list.row(item)
        self.current_batch_index = index
        self.process_batch_images()

    def stop_detection(self):
        """停止所有检测任务"""
        if self.camera_active:
            if hasattr(self, 'camera_writer'):
                self.camera_writer.release()
                delattr(self, 'camera_writer')
            self.stop_camera_detection()

        if hasattr(self, 'video_timer') and self.video_timer.isActive():
            if hasattr(self, 'video_writer'):
                self.video_writer.release()
                delattr(self, 'video_writer')
            self.video_timer.stop()
            if self.video_capture:
                self.video_capture.release()
            self.enable_detection_buttons(True)
            self.stop_btn.setEnabled(False)
            self.update_status("检测已停止")

    def enable_detection_buttons(self, enabled):
        """启用/禁用检测按钮"""
        self.single_image_btn.setEnabled(enabled)
        self.batch_images_btn.setEnabled(enabled)
        self.video_btn.setEnabled(enabled)
        self.camera_btn.setEnabled(enabled)

    def update_status(self, message):
        """更新状态信息"""
        timestamp = time.strftime("%H:%M:%S")
        self.status_text.append(f"[{timestamp}] {message}")

    def display_single_image(self, image):
        self.display_image(self.single_image_label, image)

    def display_batch_image(self, image, filename):
        self.display_image(self.batch_image_label, image)
        self.batch_list.setCurrentRow(self.current_batch_index)

    def display_video_frame(self, image):
        self.display_image(self.video_label, image)

    def display_image(self, label, image):
        """通用图像显示方法"""
        if image is not None:
            # BGR转RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w, ch = image_rgb.shape
            bytes_per_line = ch * w

            # 创建QImage并显示
            q_image = QImage(image_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_image)

            # 缩放保持比例
            pixmap = pixmap.scaled(label.width(), label.height(),
                                   Qt.KeepAspectRatio, Qt.SmoothTransformation)
            label.setPixmap(pixmap)


def main():
    app = QApplication(sys.argv)
    window = YOLOv12GUI()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
