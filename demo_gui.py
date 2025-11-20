# -*- coding: utf-8 -*-
"""
Demo GUI cho nhận diện cảm xúc thời gian thực.

Giao diện đồ họa với 2 chức năng:
- Quét từ camera trực tiếp
- Quét từ video file

Sử dụng:
    python demo_gui.py
"""

import cv2
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
import threading
import sys
from pathlib import Path
import time
import numpy as np

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        import codecs
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
        sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.inference.face_detector import FaceDetector
from src.inference.preprocessor import FacePreprocessor
from src.inference.emotion_classifier import EmotionClassifier
from src.inference.visualizer import VisualizationEngine, VisualizationConfig
from src.inference.video_processor import CameraProcessor, VideoFileProcessor


class EmotionRecognitionGUI:
    """Giao diện GUI cho nhận diện cảm xúc."""
    
    def __init__(self, root):
        """Khởi tạo giao diện."""
        self.root = root
        self.root.title("Nhận Diện Cảm Xúc - Emotion Recognition")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2b2b2b')
        
        # Biến trạng thái
        self.is_running = False
        self.cap = None
        self.thread = None
        self.video_source = "camera"  # "camera" or "file"
        self.video_file_path = None
        
        # Components
        self.detector = None
        self.preprocessor = None
        self.classifier = None
        self.visualizer = None
        
        # Processors
        self.camera_processor = None
        self.video_processor = None
        self.current_processor = None
        
        # Statistics
        self.emotion_counts = {}
        self.total_faces = 0
        self.frame_count = 0
        self.start_time = None
        
        # Tạo giao diện
        self.create_widgets()
        
        # Khởi tạo components
        self.initialize_components()
    
    def create_widgets(self):
        """Tạo các widget cho giao diện."""
        # Header
        header_frame = tk.Frame(self.root, bg='#1e1e1e', height=80)
        header_frame.pack(fill=tk.X, padx=10, pady=10)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(
            header_frame,
            text="NHẬN DIỆN CẢM XÚC THỜI GIAN THỰC",
            font=("Arial", 20, "bold"),
            bg='#1e1e1e',
            fg='#ffffff'
        )
        title_label.pack(pady=20)
        
        # Main content frame
        content_frame = tk.Frame(self.root, bg='#2b2b2b')
        content_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Left panel - Video display
        left_frame = tk.Frame(content_frame, bg='#1e1e1e', width=800)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 5))
        left_frame.pack_propagate(False)
        
        video_label = tk.Label(
            left_frame,
            text="Video Camera",
            font=("Arial", 12, "bold"),
            bg='#1e1e1e',
            fg='#ffffff'
        )
        video_label.pack(pady=10)
        
        # Fixed size video canvas
        self.video_canvas = tk.Label(
            left_frame,
            bg='#000000',
            width=800,
            height=600
        )
        self.video_canvas.pack(padx=10, pady=10)
        self.video_canvas.pack_propagate(False)
        
        # Right panel - Statistics
        right_frame = tk.Frame(content_frame, bg='#1e1e1e', width=350)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(5, 0))
        right_frame.pack_propagate(False)
        
        stats_label = tk.Label(
            right_frame,
            text="Thống Kê",
            font=("Arial", 12, "bold"),
            bg='#1e1e1e',
            fg='#ffffff'
        )
        stats_label.pack(pady=10)
        
        # Statistics display
        self.stats_text = tk.Text(
            right_frame,
            font=("Courier", 10),
            bg='#2b2b2b',
            fg='#ffffff',
            wrap=tk.WORD,
            state=tk.DISABLED
        )
        self.stats_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Control panel
        control_frame = tk.Frame(self.root, bg='#1e1e1e', height=120)
        control_frame.pack(fill=tk.X, padx=10, pady=10)
        control_frame.pack_propagate(False)
        
        # Top row - Source selection
        source_frame = tk.Frame(control_frame, bg='#1e1e1e')
        source_frame.pack(fill=tk.X, pady=(10, 5))
        
        source_label = tk.Label(
            source_frame,
            text="Nguon video:",
            font=("Arial", 11, "bold"),
            bg='#1e1e1e',
            fg='#ffffff'
        )
        source_label.pack(side=tk.LEFT, padx=20)
        
        # Radio buttons for source selection
        self.source_var = tk.StringVar(value="camera")
        
        camera_radio = tk.Radiobutton(
            source_frame,
            text="Camera",
            variable=self.source_var,
            value="camera",
            font=("Arial", 10),
            bg='#1e1e1e',
            fg='#ffffff',
            selectcolor='#2b2b2b',
            activebackground='#1e1e1e',
            activeforeground='#ffffff',
            command=self.on_source_change
        )
        camera_radio.pack(side=tk.LEFT, padx=10)
        
        file_radio = tk.Radiobutton(
            source_frame,
            text="Video File",
            variable=self.source_var,
            value="file",
            font=("Arial", 10),
            bg='#1e1e1e',
            fg='#ffffff',
            selectcolor='#2b2b2b',
            activebackground='#1e1e1e',
            activeforeground='#ffffff',
            command=self.on_source_change
        )
        file_radio.pack(side=tk.LEFT, padx=10)
        
        # Browse button for video file
        self.browse_button = tk.Button(
            source_frame,
            text="Chon File...",
            font=("Arial", 10),
            bg='#607D8B',
            fg='#ffffff',
            activebackground='#546E7A',
            command=self.browse_video_file,
            cursor='hand2',
            state=tk.DISABLED
        )
        self.browse_button.pack(side=tk.LEFT, padx=10)
        
        # File path label
        self.file_label = tk.Label(
            source_frame,
            text="",
            font=("Arial", 9),
            bg='#1e1e1e',
            fg='#9E9E9E'
        )
        self.file_label.pack(side=tk.LEFT, padx=10)
        
        # Bottom row - Control buttons
        button_frame = tk.Frame(control_frame, bg='#1e1e1e')
        button_frame.pack(fill=tk.X, pady=(5, 10))
        
        # Start/Stop button
        self.start_button = tk.Button(
            button_frame,
            text="BAT DAU QUET",
            font=("Arial", 14, "bold"),
            bg='#4CAF50',
            fg='#ffffff',
            activebackground='#45a049',
            command=self.toggle_processing,
            width=18,
            height=2,
            cursor='hand2'
        )
        self.start_button.pack(side=tk.LEFT, padx=20)
        
        # Reset button
        self.reset_button = tk.Button(
            button_frame,
            text="DAT LAI",
            font=("Arial", 12),
            bg='#2196F3',
            fg='#ffffff',
            activebackground='#0b7dda',
            command=self.reset_statistics,
            width=12,
            height=2,
            cursor='hand2'
        )
        self.reset_button.pack(side=tk.LEFT, padx=10)
        
        # Status label
        self.status_label = tk.Label(
            button_frame,
            text="Da dung",
            font=("Arial", 12),
            bg='#1e1e1e',
            fg='#ff9800'
        )
        self.status_label.pack(side=tk.LEFT, padx=20)
        
        # FPS label
        self.fps_label = tk.Label(
            button_frame,
            text="FPS: 0.0",
            font=("Arial", 12),
            bg='#1e1e1e',
            fg='#4CAF50'
        )
        self.fps_label.pack(side=tk.RIGHT, padx=20)
    
    def initialize_components(self):
        """Khởi tạo các components nhận diện cảm xúc."""
        try:
            self.update_status("Dang khoi tao...", "#ff9800")
            
            # Model path
            model_path = Path("models/efficientnet_b2_best.pth")
            if not model_path.exists():
                messagebox.showerror(
                    "Loi",
                    f"Khong tim thay model: {model_path}\n\n"
                    "Vui long huan luyen model truoc hoac tai model da huan luyen."
                )
                self.update_status("Loi: Khong tim thay model", "#f44336")
                return
            
            # Initialize components
            self.detector = FaceDetector(
                device='auto',
                confidence_threshold=0.9,
                max_faces=10
            )
            
            self.preprocessor = FacePreprocessor(
                target_size=(224, 224),
                margin=0.2
            )
            
            self.classifier = EmotionClassifier(
                model_path=str(model_path),
                device='auto',
                confidence_threshold=0.6
            )
            
            vis_config = VisualizationConfig()
            self.visualizer = VisualizationEngine(config=vis_config)
            
            # Initialize processors
            self.camera_processor = CameraProcessor(
                self.detector,
                self.preprocessor,
                self.classifier
            )
            
            self.video_processor = VideoFileProcessor(
                self.detector,
                self.preprocessor,
                self.classifier,
                frame_skip=0,  # Process all frames (0 = no skip)
                temporal_window=1  # No temporal smoothing (1 = current frame only)
            )
            
            # Initialize emotion counts
            self.emotion_counts = {emotion: 0 for emotion in self.classifier.emotions}
            
            self.update_status("San sang", "#4CAF50")
            self.update_statistics()
            
        except Exception as e:
            messagebox.showerror("Loi", f"Khong the khoi tao: {str(e)}")
            self.update_status(f"Loi: {str(e)}", "#f44336")
    
    def on_source_change(self):
        """Xử lý khi thay đổi nguồn video."""
        source = self.source_var.get()
        if source == "file":
            self.browse_button.config(state=tk.NORMAL)
        else:
            self.browse_button.config(state=tk.DISABLED)
            self.file_label.config(text="")
            self.video_file_path = None
    
    def browse_video_file(self):
        """Chọn file video."""
        file_path = filedialog.askopenfilename(
            title="Chon video file",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.flv *.wmv"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.video_file_path = file_path
            # Display shortened path
            path_obj = Path(file_path)
            display_name = path_obj.name
            if len(display_name) > 40:
                display_name = display_name[:37] + "..."
            self.file_label.config(text=display_name)
    
    def toggle_processing(self):
        """Bật/tắt xử lý video."""
        if not self.is_running:
            self.start_processing()
        else:
            self.stop_processing()
    
    def start_processing(self):
        """Bắt đầu xử lý video."""
        if self.classifier is None:
            messagebox.showerror("Loi", "Components chua duoc khoi tao!")
            return
        
        source = self.source_var.get()
        
        # Open video source
        if source == "camera":
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror(
                    "Loi",
                    "Khong the mo camera!\n\n"
                    "Kiem tra:\n"
                    "- Camera da ket noi\n"
                    "- Quyen truy cap camera\n"
                    "- Khong co ung dung nao khac dang dung camera"
                )
                return
        else:  # file
            if not self.video_file_path:
                messagebox.showerror("Loi", "Vui long chon file video truoc!")
                return
            
            self.cap = cv2.VideoCapture(self.video_file_path)
            if not self.cap.isOpened():
                messagebox.showerror(
                    "Loi",
                    f"Khong the mo file video!\n\n"
                    f"File: {self.video_file_path}\n\n"
                    "Kiem tra:\n"
                    "- File ton tai\n"
                    "- Dinh dang video hop le\n"
                    "- Codec duoc ho tro"
                )
                return
        
        # Select appropriate processor
        if source == "camera":
            self.current_processor = self.camera_processor
        else:
            self.current_processor = self.video_processor
        
        # Reset processor statistics
        self.current_processor.reset_statistics()
        
        self.is_running = True
        self.video_source = source
        self.start_time = time.time()
        self.frame_count = 0
        
        # Update UI
        self.start_button.config(
            text="DUNG QUET",
            bg='#f44336',
            activebackground='#da190b'
        )
        
        # Disable source selection while processing
        self.browse_button.config(state=tk.DISABLED)
        
        status_text = "Dang quet camera..." if source == "camera" else "Dang xu ly video..."
        self.update_status(status_text, "#4CAF50")
        
        # Start processing thread
        self.thread = threading.Thread(target=self.process_video, daemon=True)
        self.thread.start()
    
    def stop_processing(self):
        """Dừng xử lý video."""
        self.is_running = False
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        # Update UI
        self.start_button.config(
            text="BAT DAU QUET",
            bg='#4CAF50',
            activebackground='#45a049'
        )
        
        # Re-enable source selection
        if self.source_var.get() == "file":
            self.browse_button.config(state=tk.NORMAL)
        
        self.update_status("Da dung", "#ff9800")
    
    def process_video(self):
        """Xử lý video từ camera hoặc file."""
        while self.is_running and self.cap is not None:
            ret, frame = self.cap.read()
            if not ret:
                # End of video file
                if self.video_source == "file":
                    self.root.after(0, self.on_video_end)
                break
            
            self.frame_count += 1
            
            try:
                # Process frame using appropriate processor
                results, fps = self.current_processor.process_frame(frame)
                
                # Update local statistics from processor
                stats = self.current_processor.get_statistics()
                self.emotion_counts = stats['emotion_counts']
                self.total_faces = stats['total_faces']
                
                # Visualize
                output_frame = self.visualizer.draw_results(frame, results, fps=fps)
                
                # Update display
                self.update_video_display(output_frame)
                self.update_fps(fps)
                
                # Update statistics every 30 frames
                if self.frame_count % 30 == 0:
                    self.update_statistics()
                
            except Exception as e:
                print(f"Error processing frame: {e}")
                continue
        
        # Final update
        self.update_statistics()
    
    def update_video_display(self, frame):
        """Cập nhật hiển thị video."""
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize to fit canvas
        canvas_width = self.video_canvas.winfo_width()
        canvas_height = self.video_canvas.winfo_height()
        
        if canvas_width > 1 and canvas_height > 1:
            # Calculate aspect ratio
            frame_height, frame_width = frame_rgb.shape[:2]
            aspect = frame_width / frame_height
            
            if canvas_width / canvas_height > aspect:
                new_height = canvas_height
                new_width = int(canvas_height * aspect)
            else:
                new_width = canvas_width
                new_height = int(canvas_width / aspect)
            
            frame_rgb = cv2.resize(frame_rgb, (new_width, new_height))
        
        # Convert to PhotoImage
        image = Image.fromarray(frame_rgb)
        photo = ImageTk.PhotoImage(image=image)
        
        # Update canvas
        self.video_canvas.config(image=photo)
        self.video_canvas.image = photo
    
    def update_fps(self, fps):
        """Cập nhật FPS."""
        self.fps_label.config(text=f"FPS: {fps:.1f}")
    
    def update_status(self, text, color):
        """Cập nhật trạng thái."""
        self.status_label.config(text=text, fg=color)
    
    def update_statistics(self):
        """Cập nhật thống kê."""
        self.stats_text.config(state=tk.NORMAL)
        self.stats_text.delete(1.0, tk.END)
        
        # Session info
        elapsed = time.time() - self.start_time if self.start_time else 0
        
        stats = f"""
================================
    THONG KE PHIEN LAM VIEC
================================

Thoi gian: {elapsed:.1f}s
So khung hinh: {self.frame_count}
Tong so khuon mat: {self.total_faces}

================================
      PHAN BO CAM XUC
================================

"""
        
        # Emotion distribution
        total_emotions = sum(self.emotion_counts.values())
        if total_emotions > 0:
            for emotion in sorted(self.emotion_counts.keys()):
                count = self.emotion_counts[emotion]
                percentage = (count / total_emotions) * 100
                bar_length = int(percentage / 5)
                bar = "#" * bar_length
                stats += f"{emotion:10s}: {count:4d} ({percentage:5.1f}%)\n{bar}\n\n"
        else:
            stats += "Chua co du lieu\n"
        
        # Performance
        if self.classifier:
            perf = self.classifier.get_performance_stats()
            stats += f"""
================================
         HIEU SUAT
================================

Trung binh: {perf['average_time_ms']:.2f}ms
Toi thieu: {perf['min_time_ms']:.2f}ms
Toi da: {perf['max_time_ms']:.2f}ms
Dat yeu cau <30ms: {'YES' if perf['meets_requirement'] else 'NO'}
"""
        
        self.stats_text.insert(1.0, stats)
        self.stats_text.config(state=tk.DISABLED)
    
    def reset_statistics(self):
        """Đặt lại thống kê."""
        if messagebox.askyesno("Xac nhan", "Ban co chac muon dat lai thong ke?"):
            self.emotion_counts = {emotion: 0 for emotion in self.classifier.emotions}
            self.total_faces = 0
            self.frame_count = 0
            self.start_time = time.time() if self.is_running else None
            self.update_statistics()
    
    def show_emotion_summary(self):
        """Hiển thị cửa sổ tóm tắt cảm xúc."""
        # Create new window
        summary_window = tk.Toplevel(self.root)
        summary_window.title("Ket Qua Phan Tich Cam Xuc")
        summary_window.geometry("600x700")
        summary_window.configure(bg='#2b2b2b')
        
        # Make window modal
        summary_window.transient(self.root)
        summary_window.grab_set()
        
        # Header
        header_frame = tk.Frame(summary_window, bg='#1e1e1e', height=80)
        header_frame.pack(fill=tk.X, padx=10, pady=10)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(
            header_frame,
            text="KET QUA PHAN TICH CAM XUC",
            font=("Arial", 18, "bold"),
            bg='#1e1e1e',
            fg='#ffffff'
        )
        title_label.pack(pady=25)
        
        # Content frame
        content_frame = tk.Frame(summary_window, bg='#2b2b2b')
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Calculate statistics
        total_emotions = sum(self.emotion_counts.values())
        elapsed = time.time() - self.start_time if self.start_time else 0
        
        # Find dominant emotion
        if total_emotions > 0:
            dominant_emotion = max(self.emotion_counts.items(), key=lambda x: x[1])
            dominant_name = dominant_emotion[0]
            dominant_count = dominant_emotion[1]
            dominant_percentage = (dominant_count / total_emotions) * 100
        else:
            dominant_name = "Khong xac dinh"
            dominant_count = 0
            dominant_percentage = 0
        
        # Summary info
        info_text = tk.Text(
            content_frame,
            font=("Courier", 11),
            bg='#1e1e1e',
            fg='#ffffff',
            wrap=tk.WORD,
            height=25,
            state=tk.NORMAL
        )
        info_text.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Build summary text
        summary = f"""
{'='*50}
           THONG TIN VIDEO
{'='*50}

Nguon:              {'Camera' if self.video_source == 'camera' else 'Video File'}
Thoi gian xu ly:    {elapsed:.1f}s
Tong khung hinh:    {self.frame_count}
Tong khuon mat:     {self.total_faces}

{'='*50}
         CAM XUC PHO BIEN NHAT
{'='*50}

    >>> {dominant_name.upper()} <<<
    
    So lan xuat hien: {dominant_count}
    Ti le: {dominant_percentage:.1f}%

{'='*50}
        PHAN BO TAT CA CAM XUC
{'='*50}

"""
        
        # Add all emotions with bar chart
        if total_emotions > 0:
            sorted_emotions = sorted(
                self.emotion_counts.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            for emotion, count in sorted_emotions:
                percentage = (count / total_emotions) * 100
                bar_length = int(percentage / 2)
                bar = "█" * bar_length
                
                # Highlight dominant emotion
                if emotion == dominant_name:
                    summary += f">>> {emotion:12s}: {count:4d} ({percentage:5.1f}%)\n"
                    summary += f"    {bar}\n\n"
                else:
                    summary += f"    {emotion:12s}: {count:4d} ({percentage:5.1f}%)\n"
                    summary += f"    {bar}\n\n"
        else:
            summary += "Khong phat hien cam xuc nao\n"
        
        # Performance stats
        if self.classifier:
            perf = self.classifier.get_performance_stats()
            summary += f"""
{'='*50}
            HIEU SUAT XU LY
{'='*50}

Thoi gian trung binh:  {perf['average_time_ms']:.2f}ms
Thoi gian toi thieu:   {perf['min_time_ms']:.2f}ms
Thoi gian toi da:      {perf['max_time_ms']:.2f}ms
Dat yeu cau <30ms:     {'YES' if perf['meets_requirement'] else 'NO'}

"""
        
        info_text.insert(1.0, summary)
        info_text.config(state=tk.DISABLED)
        
        # Close button
        close_button = tk.Button(
            summary_window,
            text="DONG",
            font=("Arial", 12, "bold"),
            bg='#4CAF50',
            fg='#ffffff',
            activebackground='#45a049',
            command=summary_window.destroy,
            width=15,
            height=2,
            cursor='hand2'
        )
        close_button.pack(pady=20)
    
    def on_video_end(self):
        """Xử lý khi video file kết thúc."""
        self.stop_processing()
        
        # Show emotion summary in new window
        self.show_emotion_summary()
    
    def on_closing(self):
        """Xử lý khi đóng cửa sổ."""
        if self.is_running:
            self.stop_processing()
        self.root.destroy()


def main():
    """Hàm main."""
    root = tk.Tk()
    app = EmotionRecognitionGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == '__main__':
    main()
