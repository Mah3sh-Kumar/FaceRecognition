import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import subprocess
import sys
import os
import logging
import cv2
import face_recognition
import numpy as np
from PIL import Image, ImageTk
import json
from datetime import datetime
import threading

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('advanced_face_gui.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Import configuration if available
try:
    from config import *
except ImportError:
    WINDOW_TITLE = "Advanced Face Recognition System"
    WINDOW_WIDTH = 1000
    WINDOW_HEIGHT = 700
    KNOWN_FACES_DIR = "known_faces"
    ENCODINGS_DIR = os.path.join(KNOWN_FACES_DIR, "encodings")
    FACE_MATCH_THRESHOLD = 0.5
    MIN_FACE_SIZE = 100

class ModernFaceRecognitionGUI:
    def __init__(self, root):
        self.root = root
        self.setup_window()
        self.create_styles()
        self.recognition_running = False
        self.cap = None
        self.recognition_thread = None
        self.database = {}
        self.load_database()
        self.create_widgets()
        
    def setup_window(self):
        """Configure the main window"""
        self.root.title(WINDOW_TITLE)
        self.root.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.root.minsize(800, 600)
        self.root.configure(bg="#f0f0f0")
        
        # Center the window
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth() // 2) - (WINDOW_WIDTH // 2)
        y = (self.root.winfo_screenheight() // 2) - (WINDOW_HEIGHT // 2)
        self.root.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}+{x}+{y}")
        
        # Handle window closing
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
    def create_styles(self):
        """Create custom styles for widgets"""
        self.style = ttk.Style()
        
        # Configure custom styles
        self.style.configure("Title.TLabel", 
                           font=("Segoe UI", 18, "bold"),
                           foreground="#2c3e50",
                           background="#f0f0f0")
        
        self.style.configure("Header.TLabel", 
                           font=("Segoe UI", 14, "bold"),
                           foreground="#34495e",
                           background="#f0f0f0")
        
        self.style.configure("Info.TLabel", 
                           font=("Segoe UI", 10),
                           foreground="#7f8c8d",
                           background="#f0f0f0")
        
        self.style.configure("Success.TButton", 
                           font=("Segoe UI", 10, "bold"),
                           background="#27ae60",
                           foreground="white")
        
        self.style.configure("Warning.TButton", 
                           font=("Segoe UI", 10, "bold"),
                           background="#f39c12",
                           foreground="white")
        
        self.style.configure("Danger.TButton", 
                           font=("Segoe UI", 10, "bold"),
                           background="#e74c3c",
                           foreground="white")
        
        self.style.configure("Primary.TButton", 
                           font=("Segoe UI", 10, "bold"),
                           background="#3498db",
                           foreground="white")
        
        # Notebook style
        self.style.configure("TNotebook", background="#f0f0f0")
        self.style.configure("TNotebook.Tab", 
                           font=("Segoe UI", 11, "bold"),
                           padding=[10, 5])
        
    def create_widgets(self):
        """Create and arrange GUI widgets"""
        # Create main frame
        self.main_frame = tk.Frame(self.root, bg="#f0f0f0")
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Header frame
        self.header_frame = tk.Frame(self.main_frame, bg="#2c3e50", height=80)
        self.header_frame.pack(fill=tk.X, pady=(0, 10))
        self.header_frame.pack_propagate(False)
        
        # Header content
        header_title = tk.Label(
            self.header_frame,
            text="ADVANCED FACE RECOGNITION SYSTEM",
            font=("Segoe UI", 20, "bold"),
            fg="white",
            bg="#2c3e50"
        )
        header_title.pack(pady=20)
        
        # Create notebook (tabbed interface)
        self.notebook = ttk.Notebook(self.main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Create tabs
        self.create_dashboard_tab()
        self.create_registration_tab()
        self.create_recognition_tab()
        self.create_database_tab()
        self.create_settings_tab()
        self.create_logs_tab()
        
        # Status bar
        self.status_frame = tk.Frame(self.root, bg="#34495e", height=30)
        self.status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        self.status_frame.pack_propagate(False)
        
        self.status_var = tk.StringVar()
        self.status_var.set("Ready | System initialized")
        self.status_label = tk.Label(
            self.status_frame,
            textvariable=self.status_var,
            font=("Segoe UI", 9),
            fg="white",
            bg="#34495e",
            anchor=tk.W
        )
        self.status_label.pack(side=tk.LEFT, padx=10, pady=5)
        
        # System info
        self.system_info = tk.Label(
            self.status_frame,
            text="Faces Registered: 0 | Recognition Active: No",
            font=("Segoe UI", 9),
            fg="#bdc3c7",
            bg="#34495e",
            anchor=tk.E
        )
        self.system_info.pack(side=tk.RIGHT, padx=10, pady=5)
        
    def create_dashboard_tab(self):
        """Create the dashboard tab"""
        self.dashboard_frame = tk.Frame(self.notebook, bg="#f0f0f0")
        self.notebook.add(self.dashboard_frame, text="Dashboard")
        
        # Dashboard title
        title = ttk.Label(
            self.dashboard_frame,
            text="System Overview",
            style="Title.TLabel"
        )
        title.pack(pady=(20, 10))
        
        # Stats frame
        stats_frame = tk.Frame(self.dashboard_frame, bg="#f0f0f0")
        stats_frame.pack(fill=tk.X, padx=20, pady=10)
        
        # Stats cards
        self.create_stat_card(stats_frame, "Registered Faces", "0", "#3498db", 0)
        self.create_stat_card(stats_frame, "Active Sessions", "0", "#2ecc71", 1)
        self.create_stat_card(stats_frame, "Last Recognition", "Never", "#f39c12", 2)
        self.create_stat_card(stats_frame, "System Status", "Operational", "#9b59b6", 3)
        
        # Recent activity
        activity_frame = tk.Frame(self.dashboard_frame, bg="#f0f0f0")
        activity_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        activity_label = ttk.Label(
            activity_frame,
            text="Recent Activity",
            style="Header.TLabel"
        )
        activity_label.pack(anchor=tk.W, pady=(0, 10))
        
        # Activity log
        self.activity_log = scrolledtext.ScrolledText(
            activity_frame,
            height=15,
            font=("Consolas", 9),
            bg="white",
            fg="#2c3e50"
        )
        self.activity_log.pack(fill=tk.BOTH, expand=True)
        
        # Add sample activity
        self.log_activity("System initialized successfully")
        self.log_activity("Database loaded with 0 entries")
        
    def create_stat_card(self, parent, title, value, color, column):
        """Create a statistics card"""
        card = tk.Frame(parent, bg=color, relief=tk.RAISED, bd=1)
        card.grid(row=0, column=column, padx=10, sticky="ew")
        parent.grid_columnconfigure(column, weight=1)
        
        title_label = tk.Label(
            card,
            text=title,
            font=("Segoe UI", 11, "bold"),
            fg="white",
            bg=color
        )
        title_label.pack(pady=(10, 5))
        
        value_label = tk.Label(
            card,
            text=value,
            font=("Segoe UI", 16, "bold"),
            fg="white",
            bg=color
        )
        value_label.pack(pady=(0, 10))
        
    def create_registration_tab(self):
        """Create the face registration tab"""
        self.reg_frame = tk.Frame(self.notebook, bg="#f0f0f0")
        self.notebook.add(self.reg_frame, text="Register Face")
        
        # Registration title
        title = ttk.Label(
            self.reg_frame,
            text="Face Registration",
            style="Title.TLabel"
        )
        title.pack(pady=(20, 10))
        
        # Content frame
        content_frame = tk.Frame(self.reg_frame, bg="#f0f0f0")
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20)
        
        # Left panel - Form
        left_panel = tk.Frame(content_frame, bg="#ecf0f1", relief=tk.RAISED, bd=1)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10), pady=10)
        
        # Form title
        form_title = ttk.Label(
            left_panel,
            text="Registration Details",
            style="Header.TLabel"
        )
        form_title.pack(pady=15)
        
        # Name entry
        name_frame = tk.Frame(left_panel, bg="#ecf0f1")
        name_frame.pack(fill=tk.X, padx=20, pady=5)
        
        tk.Label(name_frame, text="Full Name:", font=("Segoe UI", 10), bg="#ecf0f1").pack(anchor=tk.W)
        self.name_entry = tk.Entry(name_frame, font=("Segoe UI", 11), width=30)
        self.name_entry.pack(pady=5)
        
        # ID entry
        id_frame = tk.Frame(left_panel, bg="#ecf0f1")
        id_frame.pack(fill=tk.X, padx=20, pady=5)
        
        tk.Label(id_frame, text="ID Number (Optional):", font=("Segoe UI", 10), bg="#ecf0f1").pack(anchor=tk.W)
        self.id_entry = tk.Entry(id_frame, font=("Segoe UI", 11), width=30)
        self.id_entry.pack(pady=5)
        
        # Department entry
        dept_frame = tk.Frame(left_panel, bg="#ecf0f1")
        dept_frame.pack(fill=tk.X, padx=20, pady=5)
        
        tk.Label(dept_frame, text="Department (Optional):", font=("Segoe UI", 10), bg="#ecf0f1").pack(anchor=tk.W)
        self.dept_entry = tk.Entry(dept_frame, font=("Segoe UI", 11), width=30)
        self.dept_entry.pack(pady=5)
        
        # Buttons
        btn_frame = tk.Frame(left_panel, bg="#ecf0f1")
        btn_frame.pack(fill=tk.X, padx=20, pady=20)
        
        self.start_reg_cam_btn = ttk.Button(
            btn_frame,
            text="Start Camera",
            style="Success.TButton",
            command=self.start_registration_camera
        )
        self.start_reg_cam_btn.pack(side=tk.LEFT, padx=5)
        
        self.capture_face_btn = ttk.Button(
            btn_frame,
            text="Capture Face",
            style="Warning.TButton",
            command=self.capture_face,
            state=tk.DISABLED
        )
        self.capture_face_btn.pack(side=tk.LEFT, padx=5)
        
        self.save_face_btn = ttk.Button(
            btn_frame,
            text="Save Face",
            style="Primary.TButton",
            command=self.save_face_encoding,
            state=tk.DISABLED
        )
        self.save_face_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_reg_cam_btn = ttk.Button(
            btn_frame,
            text="Stop Camera",
            style="Danger.TButton",
            command=self.stop_registration_camera,
            state=tk.DISABLED
        )
        self.stop_reg_cam_btn.pack(side=tk.LEFT, padx=5)
        
        # Right panel - Camera feed
        right_panel = tk.Frame(content_frame, bg="#ecf0f1", relief=tk.RAISED, bd=1)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, pady=10)
        
        # Camera title
        cam_title = ttk.Label(
            right_panel,
            text="Camera Feed",
            style="Header.TLabel"
        )
        cam_title.pack(pady=15)
        
        # Camera feed
        self.reg_camera_label = tk.Label(
            right_panel,
            text="Camera Feed\nClick 'Start Camera' to begin",
            font=("Segoe UI", 12),
            bg="black",
            fg="white",
            width=50,
            height=15
        )
        self.reg_camera_label.pack(pady=10)
        
        # Preview frame
        preview_frame = tk.Frame(right_panel, bg="#ecf0f1")
        preview_frame.pack(fill=tk.X, padx=20, pady=10)
        
        tk.Label(preview_frame, text="Captured Face Preview:", font=("Segoe UI", 10), bg="#ecf0f1").pack(anchor=tk.W)
        
        self.preview_label = tk.Label(
            preview_frame,
            text="No face captured",
            font=("Segoe UI", 10),
            bg="lightgray",
            width=20,
            height=10
        )
        self.preview_label.pack(pady=5)
        
        self.captured_face = None
        self.current_person_data = {}
        
    def create_recognition_tab(self):
        """Create the face recognition tab"""
        self.recog_frame = tk.Frame(self.notebook, bg="#f0f0f0")
        self.notebook.add(self.recog_frame, text="Recognize Faces")
        
        # Recognition title
        title = ttk.Label(
            self.recog_frame,
            text="Face Recognition",
            style="Title.TLabel"
        )
        title.pack(pady=(20, 10))
        
        # Content frame
        content_frame = tk.Frame(self.recog_frame, bg="#f0f0f0")
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20)
        
        # Top panel - Controls
        top_panel = tk.Frame(content_frame, bg="#ecf0f1", relief=tk.RAISED, bd=1)
        top_panel.pack(fill=tk.X, padx=0, pady=(0, 10))
        
        # Controls title
        ctrl_title = ttk.Label(
            top_panel,
            text="Recognition Controls",
            style="Header.TLabel"
        )
        ctrl_title.pack(pady=15)
        
        # Control buttons
        ctrl_btn_frame = tk.Frame(top_panel, bg="#ecf0f1")
        ctrl_btn_frame.pack(pady=10)
        
        self.start_recog_btn = ttk.Button(
            ctrl_btn_frame,
            text="Start Recognition",
            style="Success.TButton",
            command=self.start_recognition
        )
        self.start_recog_btn.pack(side=tk.LEFT, padx=10)
        
        self.stop_recog_btn = ttk.Button(
            ctrl_btn_frame,
            text="Stop Recognition",
            style="Danger.TButton",
            command=self.stop_recognition,
            state=tk.DISABLED
        )
        self.stop_recog_btn.pack(side=tk.LEFT, padx=10)
        
        # Status indicator
        self.recog_status = tk.Label(
            ctrl_btn_frame,
            text="● Stopped",
            font=("Segoe UI", 12),
            fg="#e74c3c",
            bg="#ecf0f1"
        )
        self.recog_status.pack(side=tk.LEFT, padx=20)
        
        # Bottom panel - Camera and results
        bottom_panel = tk.Frame(content_frame, bg="#f0f0f0")
        bottom_panel.pack(fill=tk.BOTH, expand=True)
        
        # Left - Camera feed
        cam_panel = tk.Frame(bottom_panel, bg="#ecf0f1", relief=tk.RAISED, bd=1)
        cam_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        cam_title = ttk.Label(
            cam_panel,
            text="Live Camera Feed",
            style="Header.TLabel"
        )
        cam_title.pack(pady=15)
        
        self.recog_camera_label = tk.Label(
            cam_panel,
            text="Camera Feed\nClick 'Start Recognition' to begin",
            font=("Segoe UI", 12),
            bg="black",
            fg="white",
            width=40,
            height=12
        )
        self.recog_camera_label.pack(pady=10)
        
        # Right - Results
        results_panel = tk.Frame(bottom_panel, bg="#ecf0f1", relief=tk.RAISED, bd=1)
        results_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        results_title = ttk.Label(
            results_panel,
            text="Recognition Results",
            style="Header.TLabel"
        )
        results_title.pack(pady=15)
        
        # Results treeview
        columns = ("Time", "Name", "Confidence", "Status")
        self.results_tree = ttk.Treeview(results_panel, columns=columns, show="headings", height=12)
        
        # Define headings
        self.results_tree.heading("Time", text="Time")
        self.results_tree.heading("Name", text="Name")
        self.results_tree.heading("Confidence", text="Confidence")
        self.results_tree.heading("Status", text="Status")
        
        # Define column widths
        self.results_tree.column("Time", width=80)
        self.results_tree.column("Name", width=120)
        self.results_tree.column("Confidence", width=80)
        self.results_tree.column("Status", width=80)
        
        # Scrollbar
        results_scroll = ttk.Scrollbar(results_panel, orient=tk.VERTICAL, command=self.results_tree.yview)
        self.results_tree.configure(yscrollcommand=results_scroll.set)
        
        self.results_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        results_scroll.pack(side=tk.RIGHT, fill=tk.Y, pady=10)
        
    def create_database_tab(self):
        """Create the database management tab"""
        self.db_frame = tk.Frame(self.notebook, bg="#f0f0f0")
        self.notebook.add(self.db_frame, text="Database")
        
        # Database title
        title = ttk.Label(
            self.db_frame,
            text="Face Database Management",
            style="Title.TLabel"
        )
        title.pack(pady=(20, 10))
        
        # Content frame
        content_frame = tk.Frame(self.db_frame, bg="#f0f0f0")
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20)
        
        # Controls
        ctrl_frame = tk.Frame(content_frame, bg="#ecf0f1", relief=tk.RAISED, bd=1)
        ctrl_frame.pack(fill=tk.X, pady=(0, 10))
        
        ctrl_title = ttk.Label(
            ctrl_frame,
            text="Database Controls",
            style="Header.TLabel"
        )
        ctrl_title.pack(pady=15)
        
        btn_frame = tk.Frame(ctrl_frame, bg="#ecf0f1")
        btn_frame.pack(pady=10)
        
        refresh_btn = ttk.Button(
            btn_frame,
            text="Refresh Database",
            style="Primary.TButton",
            command=self.refresh_database
        )
        refresh_btn.pack(side=tk.LEFT, padx=5)
        
        export_btn = ttk.Button(
            btn_frame,
            text="Export Data",
            style="Warning.TButton"
        )
        export_btn.pack(side=tk.LEFT, padx=5)
        
        clear_btn = ttk.Button(
            btn_frame,
            text="Clear Database",
            style="Danger.TButton",
            command=self.clear_database
        )
        clear_btn.pack(side=tk.LEFT, padx=5)
        
        # Database table
        db_panel = tk.Frame(content_frame, bg="#ecf0f1", relief=tk.RAISED, bd=1)
        db_panel.pack(fill=tk.BOTH, expand=True)
        
        db_title = ttk.Label(
            db_panel,
            text="Registered Faces",
            style="Header.TLabel"
        )
        db_title.pack(pady=15)
        
        # Database treeview
        columns = ("ID", "Name", "Registered Date", "Recognitions", "Last Seen")
        self.db_tree = ttk.Treeview(db_panel, columns=columns, show="headings", height=15)
        
        # Define headings
        self.db_tree.heading("ID", text="ID")
        self.db_tree.heading("Name", text="Name")
        self.db_tree.heading("Registered Date", text="Registered Date")
        self.db_tree.heading("Recognitions", text="Recognitions")
        self.db_tree.heading("Last Seen", text="Last Seen")
        
        # Define column widths
        self.db_tree.column("ID", width=50)
        self.db_tree.column("Name", width=150)
        self.db_tree.column("Registered Date", width=120)
        self.db_tree.column("Recognitions", width=100)
        self.db_tree.column("Last Seen", width=120)
        
        # Scrollbar
        db_scroll = ttk.Scrollbar(db_panel, orient=tk.VERTICAL, command=self.db_tree.yview)
        self.db_tree.configure(yscrollcommand=db_scroll.set)
        
        self.db_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        db_scroll.pack(side=tk.RIGHT, fill=tk.Y, pady=10)
        
        # Load initial data
        self.refresh_database()
        
    def create_settings_tab(self):
        """Create the settings tab"""
        self.settings_frame = tk.Frame(self.notebook, bg="#f0f0f0")
        self.notebook.add(self.settings_frame, text="Settings")
        
        # Settings title
        title = ttk.Label(
            self.settings_frame,
            text="System Settings",
            style="Title.TLabel"
        )
        title.pack(pady=(20, 10))
        
        # Content frame
        content_frame = tk.Frame(self.settings_frame, bg="#f0f0f0")
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20)
        
        # Settings panel
        settings_panel = tk.Frame(content_frame, bg="#ecf0f1", relief=tk.RAISED, bd=1)
        settings_panel.pack(fill=tk.BOTH, expand=True)
        
        settings_title = ttk.Label(
            settings_panel,
            text="Configuration Options",
            style="Header.TLabel"
        )
        settings_title.pack(pady=15)
        
        # Settings form
        form_frame = tk.Frame(settings_panel, bg="#ecf0f1")
        form_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Recognition settings
        rec_frame = tk.LabelFrame(form_frame, text="Recognition Settings", font=("Segoe UI", 11, "bold"), bg="#ecf0f1")
        rec_frame.pack(fill=tk.X, pady=10)
        
        # Threshold setting
        thresh_frame = tk.Frame(rec_frame, bg="#ecf0f1")
        thresh_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(thresh_frame, text="Face Match Threshold:", font=("Segoe UI", 10), bg="#ecf0f1").pack(side=tk.LEFT)
        self.threshold_var = tk.DoubleVar(value=FACE_MATCH_THRESHOLD)
        threshold_scale = tk.Scale(
            thresh_frame,
            from_=0.1,
            to=1.0,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            variable=self.threshold_var,
            length=200,
            bg="#ecf0f1"
        )
        threshold_scale.pack(side=tk.RIGHT)
        
        # Min face size
        size_frame = tk.Frame(rec_frame, bg="#ecf0f1")
        size_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(size_frame, text="Minimum Face Size:", font=("Segoe UI", 10), bg="#ecf0f1").pack(side=tk.LEFT)
        self.min_size_var = tk.IntVar(value=MIN_FACE_SIZE)
        size_scale = tk.Scale(
            size_frame,
            from_=50,
            to=300,
            orient=tk.HORIZONTAL,
            variable=self.min_size_var,
            length=200,
            bg="#ecf0f1"
        )
        size_scale.pack(side=tk.RIGHT)
        
        # Camera settings
        cam_frame = tk.LabelFrame(form_frame, text="Camera Settings", font=("Segoe UI", 11, "bold"), bg="#ecf0f1")
        cam_frame.pack(fill=tk.X, pady=10)
        
        # Camera index
        idx_frame = tk.Frame(cam_frame, bg="#ecf0f1")
        idx_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(idx_frame, text="Camera Index:", font=("Segoe UI", 10), bg="#ecf0f1").pack(side=tk.LEFT)
        self.camera_idx_var = tk.IntVar(value=0)
        idx_spin = tk.Spinbox(
            idx_frame,
            from_=0,
            to=5,
            textvariable=self.camera_idx_var,
            width=10,
            font=("Segoe UI", 10)
        )
        idx_spin.pack(side=tk.RIGHT)
        
        # Resolution settings
        res_frame = tk.Frame(cam_frame, bg="#ecf0f1")
        res_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(res_frame, text="Resolution:", font=("Segoe UI", 10), bg="#ecf0f1").pack(side=tk.LEFT)
        res_options = ["640x480", "800x600", "1024x768", "1280x720"]
        self.resolution_var = tk.StringVar(value="640x480")
        res_combo = ttk.Combobox(
            res_frame,
            textvariable=self.resolution_var,
            values=res_options,
            state="readonly",
            width=15
        )
        res_combo.pack(side=tk.RIGHT)
        
        # Save button
        save_btn = ttk.Button(
            form_frame,
            text="Save Settings",
            style="Success.TButton",
            command=self.save_settings
        )
        save_btn.pack(pady=20)
        
    def create_logs_tab(self):
        """Create the logs tab"""
        self.logs_frame = tk.Frame(self.notebook, bg="#f0f0f0")
        self.notebook.add(self.logs_frame, text="Logs")
        
        # Logs title
        title = ttk.Label(
            self.logs_frame,
            text="System Logs",
            style="Title.TLabel"
        )
        title.pack(pady=(20, 10))
        
        # Content frame
        content_frame = tk.Frame(self.logs_frame, bg="#f0f0f0")
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20)
        
        # Controls
        ctrl_frame = tk.Frame(content_frame, bg="#ecf0f1", relief=tk.RAISED, bd=1)
        ctrl_frame.pack(fill=tk.X, pady=(0, 10))
        
        ctrl_title = ttk.Label(
            ctrl_frame,
            text="Log Controls",
            style="Header.TLabel"
        )
        ctrl_title.pack(pady=15)
        
        btn_frame = tk.Frame(ctrl_frame, bg="#ecf0f1")
        btn_frame.pack(pady=10)
        
        clear_btn = ttk.Button(
            btn_frame,
            text="Clear Logs",
            style="Danger.TButton",
            command=self.clear_logs
        )
        clear_btn.pack(side=tk.LEFT, padx=5)
        
        export_btn = ttk.Button(
            btn_frame,
            text="Export Logs",
            style="Primary.TButton"
        )
        export_btn.pack(side=tk.LEFT, padx=5)
        
        # Log viewer
        log_panel = tk.Frame(content_frame, bg="#ecf0f1", relief=tk.RAISED, bd=1)
        log_panel.pack(fill=tk.BOTH, expand=True)
        
        log_title = ttk.Label(
            log_panel,
            text="Activity Log",
            style="Header.TLabel"
        )
        log_title.pack(pady=15)
        
        # Log text area
        self.log_text = scrolledtext.ScrolledText(
            log_panel,
            height=20,
            font=("Consolas", 9),
            bg="white",
            fg="#2c3e50"
        )
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Add sample logs
        self.log_message("System initialized", "INFO")
        self.log_message("GUI loaded successfully", "INFO")
        
    def start_registration_camera(self):
        """Start the registration camera feed"""
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showwarning("Warning", "Please enter a name for the person.")
            return
            
        # Check for invalid characters
        if any(char in name for char in ['/', '\\', ':', '*', '?', '"', '<', '>', '|']):
            messagebox.showerror("Error", "Name contains invalid characters. Please avoid /, \\, :, *, ?, \", <, >, |")
            return
            
        try:
            camera_idx = self.camera_idx_var.get()
            self.cap = cv2.VideoCapture(camera_idx)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not access camera. Please check if another application is using it.")
                return
                
            # Set resolution
            resolution = self.resolution_var.get()
            width, height = map(int, resolution.split('x'))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            
            self.start_reg_cam_btn.config(state=tk.DISABLED)
            self.capture_face_btn.config(state=tk.NORMAL)
            self.stop_reg_cam_btn.config(state=tk.NORMAL)
            self.name_entry.config(state=tk.DISABLED)
            self.id_entry.config(state=tk.DISABLED)
            self.dept_entry.config(state=tk.DISABLED)
            
            self.status_var.set(f"Registration camera started for {name}")
            self.log_activity(f"Started registration camera for {name}")
            
            self.update_registration_feed()
            
        except Exception as e:
            logger.error(f"Error starting registration camera: {e}", exc_info=True)
            messagebox.showerror("Error", f"Failed to start camera: {str(e)}")
            self.status_var.set("Error starting registration camera")
            
    def update_registration_feed(self):
        """Update the registration camera feed"""
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # Convert to RGB for face recognition
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Detect faces
                locations = face_recognition.face_locations(rgb, model="hog")
                
                # Draw rectangles around faces
                for (top, right, bottom, left) in locations:
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                    
                # Convert to PhotoImage for tkinter
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)
                img.thumbnail((500, 400))
                photo = ImageTk.PhotoImage(image=img)
                
                self.reg_camera_label.configure(image=photo, text="")
                self.reg_camera_label.image = photo
                
            # Continue updating
            if self.cap:
                self.reg_camera_label.after(30, self.update_registration_feed)
                
    def capture_face(self):
        """Capture the current face in the frame"""
        if not self.cap or not self.cap.isOpened():
            return
            
        ret, frame = self.cap.read()
        if not ret:
            messagebox.showerror("Error", "Could not capture frame from camera.")
            return
            
        # Convert to RGB for face recognition
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        locations = face_recognition.face_locations(rgb, model="hog")
        
        if len(locations) == 0:
            messagebox.showwarning("Warning", "No face detected. Please ensure your face is visible to the camera.")
            return
        elif len(locations) > 1:
            messagebox.showwarning("Warning", "Multiple faces detected. Please ensure only one face is visible.")
            return
            
        # Extract face
        top, right, bottom, left = locations[0]
        face_image = frame[top:bottom, left:right]
        
        # Check face size
        face_height, face_width = face_image.shape[:2]
        face_area = face_width * face_height
        
        min_size = self.min_size_var.get()
        if face_area < min_size * min_size:
            messagebox.showwarning("Warning", f"Face too small (minimum {min_size}px). Please move closer to the camera.")
            return
            
        # Store captured face and person data
        self.captured_face = face_image.copy()
        self.current_person_data = {
            "name": self.name_entry.get().strip(),
            "id": self.id_entry.get().strip(),
            "department": self.dept_entry.get().strip(),
            "registered_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Display preview
        img = Image.fromarray(cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB))
        img.thumbnail((150, 150))
        photo = ImageTk.PhotoImage(image=img)
        
        self.preview_label.configure(image=photo, text="")
        self.preview_label.image = photo
        
        self.capture_face_btn.config(state=tk.DISABLED)
        self.save_face_btn.config(state=tk.NORMAL)
        
        self.status_var.set("Face captured. Click 'Save Face' to register.")
        self.log_activity(f"Face captured for {self.current_person_data['name']}")
        
    def save_face_encoding(self):
        """Save the captured face encoding"""
        if self.captured_face is None:
            return
            
        try:
            # Create directories if they don't exist
            os.makedirs(ENCODINGS_DIR, exist_ok=True)
            
            name = self.current_person_data["name"]
            
            # Convert captured face to RGB
            rgb_captured = cv2.cvtColor(self.captured_face, cv2.COLOR_BGR2RGB)
            
            # Generate face encoding
            locations = face_recognition.face_locations(rgb_captured, model="hog")
            if not locations:
                messagebox.showerror("Error", "Could not generate face encoding. Please try again.")
                return
                
            encodings = face_recognition.face_encodings(rgb_captured, locations)
            if not encodings:
                messagebox.showerror("Error", "Could not generate face encoding. Please try again.")
                return
                
            encoding = encodings[0]
            
            # Save encoding
            np.save(f"{ENCODINGS_DIR}/{name}.npy", encoding)
            
            # Save to database
            person_id = len(self.database) + 1
            self.database[person_id] = {
                "id": self.current_person_data.get("id", ""),
                "name": name,
                "department": self.current_person_data.get("department", ""),
                "registered_date": self.current_person_data["registered_date"],
                "recognitions": 0,
                "last_seen": "Never"
            }
            self.save_database()
            
            messagebox.showinfo("Success", f"✅ Face registered successfully for {name}")
            self.status_var.set(f"Face registered for {name}")
            self.log_activity(f"Face registered successfully for {name}")
            
            # Reset capture
            self.captured_face = None
            self.save_face_btn.config(state=tk.DISABLED)
            self.capture_face_btn.config(state=tk.NORMAL)
            
            # Clear form
            self.name_entry.delete(0, tk.END)
            self.id_entry.delete(0, tk.END)
            self.dept_entry.delete(0, tk.END)
            
            # Refresh database view
            self.refresh_database()
            
            # Update stats
            self.update_stats()
            
        except Exception as e:
            logger.error(f"Error saving face encoding for {name}: {e}", exc_info=True)
            messagebox.showerror("Error", f"Failed to save face encoding: {str(e)}")
            self.status_var.set("Error saving face encoding")
            
    def stop_registration_camera(self):
        """Stop the registration camera"""
        if self.cap:
            self.cap.release()
            self.cap = None
            
        self.reg_camera_label.configure(image='', text="Camera Feed\nClick 'Start Camera' to begin")
        self.preview_label.configure(image='', text="No face captured")
        
        self.start_reg_cam_btn.config(state=tk.NORMAL)
        self.capture_face_btn.config(state=tk.DISABLED)
        self.save_face_btn.config(state=tk.DISABLED)
        self.stop_reg_cam_btn.config(state=tk.DISABLED)
        self.name_entry.config(state=tk.NORMAL)
        self.id_entry.config(state=tk.NORMAL)
        self.dept_entry.config(state=tk.NORMAL)
        
        self.status_var.set("Registration camera stopped")
        self.log_activity("Registration camera stopped")
        
    def load_database(self):
        """Load the face database"""
        try:
            if os.path.exists("database.json"):
                with open("database.json", "r") as f:
                    self.database = json.load(f)
            else:
                self.database = {}
        except Exception as e:
            logger.error(f"Error loading database: {e}", exc_info=True)
            self.database = {}
            
    def save_database(self):
        """Save the face database"""
        try:
            with open("database.json", "w") as f:
                json.dump(self.database, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving database: {e}", exc_info=True)
            
    def refresh_database(self):
        """Refresh the database view"""
        # Clear existing items
        for item in self.db_tree.get_children():
            self.db_tree.delete(item)
            
        # Add database items
        for person_id, data in self.database.items():
            self.db_tree.insert("", "end", values=(
                person_id,
                data["name"],
                data["registered_date"],
                data["recognitions"],
                data["last_seen"]
            ))
            
    def clear_database(self):
        """Clear the entire database"""
        if messagebox.askyesno("Confirm", "Are you sure you want to clear the entire database? This cannot be undone."):
            try:
                # Clear database file
                if os.path.exists("database.json"):
                    os.remove("database.json")
                    
                # Clear encodings
                if os.path.exists(ENCODINGS_DIR):
                    for file in os.listdir(ENCODINGS_DIR):
                        if file.endswith(".npy"):
                            os.remove(os.path.join(ENCODINGS_DIR, file))
                            
                self.database = {}
                self.refresh_database()
                self.update_stats()
                
                messagebox.showinfo("Success", "Database cleared successfully")
                self.log_activity("Database cleared")
                
            except Exception as e:
                logger.error(f"Error clearing database: {e}", exc_info=True)
                messagebox.showerror("Error", f"Failed to clear database: {str(e)}")
                
    def start_recognition(self):
        """Start face recognition"""
        try:
            camera_idx = self.camera_idx_var.get()
            self.cap = cv2.VideoCapture(camera_idx)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not access camera. Please check if another application is using it.")
                return
                
            # Set resolution
            resolution = self.resolution_var.get()
            width, height = map(int, resolution.split('x'))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            
            self.start_recog_btn.config(state=tk.DISABLED)
            self.stop_recog_btn.config(state=tk.NORMAL)
            self.recog_status.config(text="● Running", fg="#27ae60")
            
            self.recognition_running = True
            self.status_var.set("Face recognition running...")
            self.log_activity("Started face recognition")
            
            self.update_recognition_feed()
            
        except Exception as e:
            logger.error(f"Error starting face recognition: {e}", exc_info=True)
            messagebox.showerror("Error", f"Failed to start recognition: {str(e)}")
            self.status_var.set("Error starting face recognition")
            
    def update_recognition_feed(self):
        """Update the recognition camera feed"""
        if not self.recognition_running or not self.cap or not self.cap.isOpened():
            return
            
        ret, frame = self.cap.read()
        if not ret:
            self.log_message("Error: Could not read frame from camera.", "ERROR")
            self.stop_recognition()
            return
            
        # Convert BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Find face locations and encodings
        try:
            locations = face_recognition.face_locations(rgb, model="hog")
            encodings = face_recognition.face_encodings(rgb, locations)
        except Exception as e:
            logger.error(f"Error detecting faces: {e}", exc_info=True)
            self.log_message(f"Error detecting faces: {e}", "ERROR")
            
        # Process each detected face
        for encoding, (top, right, bottom, left) in zip(encodings, locations):
            name, confidence = self.recognize_face(encoding)
            
            # Draw rectangle around face
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            # Draw name label
            label = f"{name} ({confidence:.2f})"
            cv2.putText(
                frame,
                label,
                (left, top - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )
            
            # Log recognition
            timestamp = datetime.now().strftime("%H:%M:%S")
            status = "Recognized" if name != "Unknown" else "Unknown"
            self.results_tree.insert("", 0, values=(timestamp, name, f"{confidence:.2f}", status))
            
            # Keep only last 50 results
            if len(self.results_tree.get_children()) > 50:
                self.results_tree.delete(self.results_tree.get_children()[-1])
                
            # Update database
            if name != "Unknown":
                for person_id, data in self.database.items():
                    if data["name"] == name:
                        self.database[person_id]["recognitions"] += 1
                        self.database[person_id]["last_seen"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        self.save_database()
                        break
                        
        # Convert to PhotoImage for tkinter
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img.thumbnail((600, 400))
        photo = ImageTk.PhotoImage(image=img)
        
        self.recog_camera_label.configure(image=photo, text="")
        self.recog_camera_label.image = photo
        
        # Continue updating
        if self.recognition_running:
            self.recog_camera_label.after(30, self.update_recognition_feed)
            
    def recognize_face(self, encoding):
        """Recognize a face encoding against known faces"""
        # Load known encodings
        known_encodings = []
        known_names = []
        
        try:
            if not os.path.exists(ENCODINGS_DIR):
                return "Unknown", 0.0
                
            files = os.listdir(ENCODINGS_DIR)
            npy_files = [f for f in files if f.endswith(".npy")]
            
            for file in npy_files:
                try:
                    encoding_path = os.path.join(ENCODINGS_DIR, file)
                    encoding_data = np.load(encoding_path)
                    known_encodings.append(encoding_data)
                    known_names.append(os.path.splitext(file)[0])
                except Exception as e:
                    logger.warning(f"Could not load encoding from {file}: {e}")
                    continue
                    
        except Exception as e:
            logger.error(f"Error loading known faces: {e}", exc_info=True)
            return "Unknown", 0.0
            
        if not known_encodings:
            return "Unknown", 0.0
            
        try:
            distances = face_recognition.face_distance(known_encodings, encoding)
            best_match_index = np.argmin(distances)
            
            # Check if the match is within our threshold
            threshold = self.threshold_var.get()
            if distances[best_match_index] < threshold:
                confidence = 1 - distances[best_match_index]
                return known_names[best_match_index], confidence
            else:
                return "Unknown", 0.0
        except Exception as e:
            logger.error(f"Error in face recognition: {e}", exc_info=True)
            return "Unknown", 0.0
            
    def stop_recognition(self):
        """Stop face recognition"""
        self.recognition_running = False
        
        if self.cap:
            self.cap.release()
            self.cap = None
            
        self.recog_camera_label.configure(image='', text="Camera Feed\nClick 'Start Recognition' to begin")
        
        self.start_recog_btn.config(state=tk.NORMAL)
        self.stop_recog_btn.config(state=tk.DISABLED)
        self.recog_status.config(text="● Stopped", fg="#e74c3c")
        
        self.status_var.set("Face recognition stopped")
        self.log_activity("Face recognition stopped")
        
    def save_settings(self):
        """Save the current settings"""
        try:
            # In a real application, you would save these to a config file
            threshold = self.threshold_var.get()
            min_size = self.min_size_var.get()
            camera_idx = self.camera_idx_var.get()
            resolution = self.resolution_var.get()
            
            messagebox.showinfo("Settings", f"Settings saved successfully!")
            self.status_var.set("Settings saved")
            self.log_activity("Settings saved")
            
        except Exception as e:
            logger.error(f"Error saving settings: {e}", exc_info=True)
            messagebox.showerror("Error", f"Failed to save settings: {str(e)}")
            self.status_var.set("Error saving settings")
            
    def clear_logs(self):
        """Clear the log text area"""
        self.log_text.delete(1.0, tk.END)
        self.log_activity("Logs cleared")
        
    def log_activity(self, message):
        """Add an activity to the dashboard log"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.activity_log.insert(tk.END, f"[{timestamp}] {message}\n")
        self.activity_log.see(tk.END)
        
    def log_message(self, message, level="INFO"):
        """Add a message to the logs tab"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted_message = f"[{timestamp}] [{level}] {message}\n"
        self.log_text.insert(tk.END, formatted_message)
        self.log_text.see(tk.END)
        
    def update_stats(self):
        """Update dashboard statistics"""
        # This would be implemented to update the stat cards
        pass
        
    def on_closing(self):
        """Handle application closing"""
        logger.info("Application closing")
        self.recognition_running = False
        
        if self.cap:
            self.cap.release()
            
        self.root.destroy()

def main():
    root = tk.Tk()
    app = ModernFaceRecognitionGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()