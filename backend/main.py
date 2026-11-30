# im_treat_full.py
import tkinter as tk
from tkinter import ttk, filedialog, simpledialog, messagebox, scrolledtext
from PIL import Image, ImageTk, ImageFilter, ImageEnhance, ImageOps, ImageDraw, ImageFont
import cv2
import numpy as np
import math
import os
import datetime

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from io import BytesIO
import uuid

# ---------- Utilities ----------
def read_image_arabic(path):
    """Open images from paths that may contain non-ASCII characters."""
    try:
        with open(path, 'rb') as f:
            data = f.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(img)
    except Exception:
        try:
            # fallback to PIL open
            return Image.open(path).convert('RGB')
        except Exception:
            return None

def pil_to_cv(img_pil):
    arr = np.array(img_pil.convert('RGB'))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def cv_to_pil(img_cv):
    img = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img)

def mse(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return np.mean((a - b) ** 2)

def rmse(a, b):
    return math.sqrt(mse(a, b))

def psnr(a, b, maxval=255.0):
    err = mse(a, b)
    if err == 0:
        return float('inf')
    return 10 * math.log10((maxval ** 2) / err)

# ---------- Main Application ----------
class PhotoEditorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('IM_TREAT - Photo Editor')
        self.geometry('1320x820')
        self.minsize(1000, 700)

        # Theme: Default to 'dark' for a catchier interface
        self.theme = tk.StringVar(value='dark') 
        self.style = ttk.Style()
        
        # Image state
        self.orig_image = None    # PIL Image (original)
        self.current_image = None # PIL Image (processed)
        self.display_image = None # PhotoImage for canvas
        self.image_path = None 
        
        # Compare state
        self.compare_mode = False 

        # Undo/Redo
        self.undo_stack = []
        self.redo_stack = []
        self.max_history = 25

        # Remove/Inpaint state
        self.remove_mode = False
        self.remove_mask = None  # PIL Image L, same size as current_image
        self.remove_brush_radius = 20
        self.refine_with_grabcut = tk.BooleanVar(value=False)
        self.inpaint_method = tk.StringVar(value='telea')  # 'telea' or 'ns'

        # Build UI and apply initial theme
        self._build_ui()
        self._apply_theme() # Re-apply theme after building UI to configure new widgets

    def _apply_theme(self):
        # Light theme styling 
        if self.theme.get() == 'light':
            bg = '#f0f0f0'       
            panel_bg = '#ffffff' 
            right_panel = '#ffffff' 
            fg = '#333333'       
            accent = '#007aff'   
            btn_bg = '#e8e8e8'   
            canvas_bg = '#fdfdfd'
            listbox_bg = '#ffffff'
            listbox_fg = '#333333'
            slider_trough = '#cccccc'
        else: # Dark theme
            bg = '#1c1c1c'
            panel_bg = '#252525'
            right_panel = '#333333'
            fg = '#e0e0e0'
            accent = '#5e94ff'   # blue accent
            btn_bg = '#444444'
            canvas_bg = '#1a1a1a'
            listbox_bg = '#252525'
            listbox_fg = '#e0e0e0'
            slider_trough = '#555555'

        self.configure(bg=bg)
        
        self._colors = {
            'bg': bg,
            'panel_bg': panel_bg,
            'right_panel': right_panel,
            'fg': fg,
            'accent': accent,
            'btn_bg': btn_bg,
            'canvas_bg': canvas_bg,
            'listbox_bg': listbox_bg,
            'listbox_fg': listbox_fg,
            'slider_trough': slider_trough,
        }
        
        # ttk style customizations
        try:
            self.style.theme_use('clam')
        except Exception:
            pass
        self.style.configure('TFrame', background=bg)
        self.style.configure('TLabel', background=bg, foreground=fg)
        self.style.configure('TButton', background=btn_bg, foreground=fg, borderwidth=0, relief='flat')
        self.style.configure('TCheckbutton', background=bg, foreground=fg)
        self.style.configure('TCombobox', padding=4, fieldbackground=listbox_bg, foreground=listbox_fg)
        self.style.configure('TSeparator', background=slider_trough)
        self.style.configure('TEntry', fieldbackground=listbox_bg, foreground=listbox_fg)
        
        self.style.configure('LeftToolbar.TFrame', background=panel_bg)
        self.style.configure('Icon.LeftToolbar.TButton', 
                             background=panel_bg, 
                             relief='flat', 
                             padding=10,
                             font=('Segoe UI', 18))
        self.style.configure('LeftToolbar.TLabel', background=panel_bg, foreground=fg, anchor='center')
        self.style.map('Icon.LeftToolbar.TButton',
                       background=[('active', btn_bg), ('pressed', accent)],
                       foreground=[('active', accent)])
        
        self.style.configure('RightPanel.TFrame', background=right_panel)
        self.style.configure('RightPanel.TLabel', background=right_panel, foreground=fg)
        self.style.configure('RightPanel.TCheckbutton', background=right_panel, foreground=fg)
        
        # Scrollbar style
        self.style.configure('Blue.Vertical.TScrollbar', 
                             troughcolor=slider_trough, 
                             background=btn_bg, 
                             arrowcolor=fg, 
                             bordercolor=right_panel, 
                             relief='flat')
        self.style.map('Blue.Vertical.TScrollbar',
                       background=[('active', '#ffffff'), ('!active', '#ffffff')],
                       troughcolor=[('active', slider_trough)])
        
        # ========== MODERN BIG BLUE SLIDER STYLE ==========
        # Make it big, glossy, and consistent across platforms
        self.style.configure(
            'RightPanel.Horizontal.TScale',
            background=right_panel,
            troughcolor=slider_trough,
            sliderlength=30,     # bigger thumb
            thickness=14,        # thicker track
        )

        # Create a custom slider element and layout
        # Use a custom element name to avoid collisions
        try:
            self.style.element_create('custom.slider', 'from', 'clam')
        except tk.TclError:
            # Some platforms may not allow re-creation; ignore if exists
            pass

        self.style.layout('RightPanel.Horizontal.TScale', [
            ('Horizontal.Scale.trough', {
                'children': [
                    ('custom.slider', {'side': 'left', 'sticky': ''})
                ],
                'sticky': 'we'
            })
        ])

        self.style.configure(
            'custom.slider',
            background=accent,
            width=26,
            relief='flat',
            borderwidth=0,
        )

        self.style.map(
            'custom.slider',
            background=[('active', accent), ('pressed', accent)],
        )
        # ==================================================

        self.style.configure('Flat.Tab.TButton', 
                             background=panel_bg, 
                             foreground=fg, 
                             borderwidth=0, 
                             relief='flat', 
                             padding=[10, 8])
        
        self.style.configure('Active.Flat.Tab.TButton', 
                             background=right_panel, 
                             foreground=accent, 
                             font=('Segoe UI', 10, 'bold'))
        self.style.map('Flat.Tab.TButton', background=[('active', right_panel)])

        self.style.configure('Apply.TButton', background=accent, foreground='#ffffff', font=('Segoe UI', 10, 'bold'))
        self.style.map('Apply.TButton', background=[('active', accent)])
        
        # Special style for filter buttons
        self.style.configure('Filter.TButton', 
                            background=self._colors['btn_bg'], 
                            foreground=self._colors['fg'], 
                            font=('Segoe UI', 9),
                            padding=8,
                            borderwidth=1,
                            relief='solid')
        self.style.map('Filter.TButton',
                      background=[('active', self._colors['accent']), 
                                 ('pressed', self._colors['accent'])],
                      foreground=[('active', '#ffffff'), 
                                 ('pressed', '#ffffff')])
        
        # Update Canvas/Listbox colors immediately if present
        if hasattr(self, 'canvas'):
             self.canvas.config(bg=self._colors['canvas_bg'], highlightbackground=self._colors['slider_trough'])
        if hasattr(self, 'controls_canvas'):
             self.controls_canvas.config(bg=self._colors['right_panel'])
        
        # FIX: Update IM_TREAT label background color
        if hasattr(self, 'im_treat_label'):
            if self.theme.get() == 'light':
                self.im_treat_label.configure(background="#f7efef")  # Off-white for light theme
            else:
                self.im_treat_label.configure(background=self._colors['bg'])  # Use bg color for dark theme
        
        # FIX: Update logo label background color
        if hasattr(self, 'logo_label'):
            if self.theme.get() == 'light':
                self.logo_label.configure(background='#ffffff')  # Off-white for light theme
            else:
                self.logo_label.configure(background=self._colors['panel_bg'])  # Use panel_bg color for dark theme

    def _build_ui(self):
        # Top menu
        menubar = tk.Menu(self)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label='Open', command=self.open_image)
        file_menu.add_command(label='Save As', command=self.save_as)
        file_menu.add_separator()
        file_menu.add_command(label='Exit', command=self.quit)
        menubar.add_cascade(label='File', menu=file_menu)

        edit_menu = tk.Menu(menubar, tearoff=0)
        edit_menu.add_command(label='Undo', command=self.undo)
        edit_menu.add_command(label='Redo', command=self.redo)
        menubar.add_cascade(label='Edit', menu=edit_menu)

        view_menu = tk.Menu(menubar, tearoff=0)
        view_menu.add_radiobutton(label='Light Theme', variable=self.theme, value='light', command=self.switch_theme)
        view_menu.add_radiobutton(label='Dark Theme', variable=self.theme, value='dark', command=self.switch_theme)
        menubar.add_cascade(label='View', menu=view_menu)

        tools_menu = tk.Menu(menubar, tearoff=0)
        tools_menu.add_command(label='Auto Enhance', command=self.auto_enhance)
        menubar.add_cascade(label='Tools', menu=tools_menu)

        self.config(menu=menubar)

        # Layout frames: Left toolbar, Center canvas, Right panels
        container = ttk.Frame(self, style='TFrame')
        container.pack(fill='both', expand=True)
        self._apply_theme() 

        # LEFT vertical toolbar - RESTORED ORIGINAL LAYOUT WITH UNDO/REDO IN PROPER PLACE
        left_outer = ttk.Frame(container, style='LeftToolbar.TFrame', width=80)
        left_outer.pack(side='left', fill='y')
        left_outer.pack_propagate(False)

        # Logo at top
        logo_frame = ttk.Frame(left_outer, style='LeftToolbar.TFrame', height=60)
        logo_frame.pack(fill='x', pady=0)
        logo_frame.pack_propagate(False)
        
        self.logo_label = ttk.Label(logo_frame, text='✨', font=('Arial', 24, 'bold'), 
                                    foreground=self._colors.get('accent','#5e94ff'))
        self.logo_label.pack(padx=5, pady=5)
        
        # Main toolbar buttons - UNDO/REDO MOVED BACK TO THEIR ORIGINAL POSITION AFTER SEPARATOR
        toolbar_buttons_catchy = [
            ('📂', 'Open', self.open_image),
            ('💾', 'Save', self.save_as),
            ('✂️', 'Crop', self.activate_crop),
            ('Aa', 'Text', self.add_text),
            ('✍️', 'Draw', self.activate_draw),
            ('🧹', 'Remove', self.activate_remove), 
        ]
        
        for (icon, txt, cmd) in toolbar_buttons_catchy:
            b = ttk.Button(left_outer, text=icon, command=cmd, style='Icon.LeftToolbar.TButton')
            label = ttk.Label(left_outer, text=txt, style='LeftToolbar.TLabel', font=('Segoe UI', 7))
            b.pack(padx=0, pady=(4, 0), ipadx=0, ipady=0, fill='x')
            label.pack(fill='x', padx=0, pady=(0, 4))
        
        # Separator and Undo/Redo buttons - RESTORED TO ORIGINAL POSITION
        ttk.Separator(left_outer, orient='horizontal').pack(fill='x', pady=5)
        
        # Undo button
        undo_btn = ttk.Button(left_outer, text='↺', command=self.undo, style='Icon.LeftToolbar.TButton')
        undo_btn.pack(padx=0, pady=0, ipadx=0, ipady=8, fill='x')
        ttk.Label(left_outer, text='Undo', style='LeftToolbar.TLabel', font=('Segoe UI', 7)).pack(fill='x', padx=0, pady=(0, 2))
        
        # Redo button
        redo_btn = ttk.Button(left_outer, text='↻', command=self.redo, style='Icon.LeftToolbar.TButton')
        redo_btn.pack(padx=0, pady=0, ipadx=0, ipady=8, fill='x')
        ttk.Label(left_outer, text='Redo', style='LeftToolbar.TLabel', font=('Segoe UI', 7)).pack(fill='x', padx=0, pady=(0, 4))

        # CENTER area (canvas)
        center_outer = ttk.Frame(container, style='TFrame')
        center_outer.pack(side='left', expand=True, fill='both')

        center_top_bar = ttk.Frame(center_outer, style='TFrame')
        center_top_bar.pack(side='top', fill='x', padx=0, pady=0)
        
        toolbar_frame = ttk.Frame(center_top_bar, style='TFrame')
        toolbar_frame.pack(fill='x', padx=10, pady=5)

        self.im_treat_label = ttk.Label(toolbar_frame, text='IM_TREAT', font=('Segoe UI', 14, 'bold'), 
                                        foreground=self._colors.get('accent','#5e94ff'))
        self.im_treat_label.pack(side='left', padx=10)
        
        utility_group = ttk.Frame(toolbar_frame, style='TFrame')
        utility_group.pack(side='right')
        
        canvas_frame = ttk.Frame(center_outer, style='TFrame')
        canvas_frame.pack(side='top', expand=True, fill='both', padx=10, pady=10)
        
        self.canvas = tk.Canvas(canvas_frame, bg=self._colors['canvas_bg'], highlightthickness=1, highlightbackground=self._colors['slider_trough'])
        self.canvas.pack(expand=True, fill='both')
        self.canvas.bind('<Configure>', self._on_canvas_resize)
        
        self.canvas.create_text(
            self.canvas.winfo_width()//2, self.canvas.winfo_height()//2, 
            text="No image loaded\nClick 'Open' to load an image and start editing", 
            fill=self._colors['fg'], font=('Segoe UI', 14), tag='placeholder'
        )
        self.canvas.bind('<Button-1>', self._handle_canvas_click)

        # RIGHT big panel: control tabs and scrollable controls
        right_outer = ttk.Frame(container, width=380, style='RightPanel.TFrame')
        right_outer.pack(side='right', fill='y')
        right_outer.pack_propagate(False)

        tool_tabs = ttk.Frame(right_outer, style='RightPanel.TFrame')
        tool_tabs.pack(fill='x', pady=0, padx=0)
        
        self.active_tool_var = tk.StringVar(value='adjust')
        
        tab_buttons = []
        def create_tab_button(parent, text, value):
            btn = ttk.Button(parent, text=text, style='Flat.Tab.TButton', command=lambda: self.show_right_panel(value))
            btn.pack(side='left', fill='x', expand=True, padx=0, pady=0)
            return btn
        
        tab_buttons.append(create_tab_button(tool_tabs, 'Adjust', 'adjust'))
        tab_buttons.append(create_tab_button(tool_tabs, 'Filters', 'filters'))
        tab_buttons.append(create_tab_button(tool_tabs, 'Advanced', 'advanced'))
        tab_buttons.append(create_tab_button(tool_tabs, 'Tools', 'tools'))
        
        def show_right_panel(panel_name):
            for btn in tab_buttons:
                btn.config(style='Flat.Tab.TButton')
            for btn in tab_buttons:
                if btn['text'].lower() == panel_name:
                    btn.config(style='Active.Flat.Tab.TButton')
                    break
            self.adjust_panel.pack_forget()
            self.filters_panel.pack_forget()
            self.advanced_panel.pack_forget()
            self.tools_panel.pack_forget()
            if panel_name == 'adjust':
                self.adjust_panel.pack(fill='both', expand=True)
            elif panel_name == 'filters':
                self.filters_panel.pack(fill='both', expand=True)
            elif panel_name == 'advanced':
                self.advanced_panel.pack(fill='both', expand=True)
            elif panel_name == 'tools':
                self.tools_panel.pack(fill='both', expand=True)
            self.active_tool_var.set(panel_name)

        self.show_right_panel = show_right_panel

        right_content_frame = ttk.Frame(right_outer, style='RightPanel.TFrame')
        right_content_frame.pack(fill='both', expand=True, padx=10, pady=10)

        # --- ADJUSTMENTS PANEL ---
        self.adjust_panel = ttk.Frame(right_content_frame, style='RightPanel.TFrame')
        self.controls_canvas = tk.Canvas(self.adjust_panel, borderwidth=0, highlightthickness=0, bg=self._colors['right_panel'])
        controls_vscroll = ttk.Scrollbar(self.adjust_panel, orient="vertical", command=self.controls_canvas.yview, style='Blue.Vertical.TScrollbar')
        self.controls_canvas.configure(yscrollcommand=controls_vscroll.set)
        controls_vscroll.pack(side="right", fill="y")
        self.controls_canvas.pack(side="left", fill="both", expand=True)
        controls_frame = ttk.Frame(self.controls_canvas, style='RightPanel.TFrame')
        self.controls_canvas.create_window((0, 0), window=controls_frame, anchor='nw', width=350)
        self.controls_frame = controls_frame

        def _on_controls_config(event):
            self.controls_canvas.configure(scrollregion=self.controls_canvas.bbox("all"))
            try:
                self.controls_canvas.itemconfigure(self.controls_canvas.winfo_children()[0], width=self.controls_canvas.winfo_width()-4)
            except Exception:
                pass
        controls_frame.bind("<Configure>", _on_controls_config)
        
        def create_adjustment_slider(parent, text, variable, from_val, to_val, command_fn, icon='⚡'):
            header_frame = ttk.Frame(parent, style='RightPanel.TFrame')
            header_frame.pack(fill='x', padx=8, pady=(15, 5))
            ttk.Label(header_frame, text=f'{icon} {text}', font=('Segoe UI', 10, 'bold'), style='RightPanel.TLabel').pack(side='left')
            value_label = ttk.Label(header_frame, text=f'{variable.get():.2f}', style='RightPanel.TLabel')
            value_label.pack(side='right')

            def update_value_label(*args):
                val = variable.get()
                if text in ['Brightness', 'Contrast', 'Saturation']:
                    value_label.config(text=f'{val*100:.0f}%')
                else:
                    value_label.config(text=f'{val:.2f}')
                command_fn(*args)

            variable.trace_add('write', update_value_label)
            slider = ttk.Scale(parent, from_=from_val, to=to_val, variable=variable, command=update_value_label, style='RightPanel.Horizontal.TScale')
            slider.pack(fill='x', padx=8, pady=4)
            update_value_label()

        self.brightness = tk.DoubleVar(value=1.0)
        create_adjustment_slider(controls_frame, 'Brightness', self.brightness, 0.2, 2.5, self.preview_adjust, icon='💡')
        self.contrast = tk.DoubleVar(value=1.0)
        create_adjustment_slider(controls_frame, 'Contrast', self.contrast, 0.2, 2.5, self.preview_adjust, icon='⚫')
        self.saturation = tk.DoubleVar(value=1.0)
        create_adjustment_slider(controls_frame, 'Saturation', self.saturation, 0.0, 2.0, self.preview_adjust, icon='💧')
        self.gamma = tk.DoubleVar(value=1.0)
        create_adjustment_slider(controls_frame, 'Gamma', self.gamma, 0.2, 3.0, self.preview_adjust, icon='⚡')

        apply_reset_frame = ttk.Frame(controls_frame, style='RightPanel.TFrame')
        apply_reset_frame.pack(fill='x', padx=8, pady=15)
        ttk.Button(apply_reset_frame, text='Apply Changes', command=self.apply_changes, style='Apply.TButton').pack(side='left', expand=True, fill='x', padx=4)
        ttk.Button(apply_reset_frame, text='Reset All', command=self.reset_changes, style='TButton').pack(side='left', expand=True, fill='x', padx=4)

        ttk.Separator(controls_frame, style='TSeparator').pack(fill='x', pady=8, padx=8)
        ttk.Label(controls_frame, text='📊 Image Metrics', font=('Segoe UI', 10, 'bold'), style='RightPanel.TLabel').pack(anchor='w', padx=8, pady=(4,6))
        metrics_display_frame = ttk.Frame(controls_frame, style='RightPanel.TFrame')
        metrics_display_frame.pack(fill='x', padx=8, pady=4)
        ttk.Label(metrics_display_frame, text='PSNR:', style='RightPanel.TLabel').pack(side='left')
        ttk.Label(metrics_display_frame, text='RMSE:', style='RightPanel.TLabel').pack(side='left', padx=(40, 0))
        self.metrics_label = ttk.Label(metrics_display_frame, text='-    -', style='RightPanel.TLabel', foreground=self._colors['accent'])
        self.metrics_label.pack(side='right')
        ttk.Button(controls_frame, text='Compare Original vs Current', command=self.toggle_compare_view).pack(fill='x', padx=8, pady=8)

        # --- FILTERS PANEL --- (REDESIGNED WITH BUTTONS)
        self.filters_panel = ttk.Frame(right_content_frame, style='RightPanel.TFrame')
        filters_controls_frame = ttk.Frame(self.filters_panel, style='RightPanel.TFrame')
        filters_controls_frame.pack(fill='both', expand=True)
        
        # Scrollable canvas for filters
        filters_canvas = tk.Canvas(filters_controls_frame, borderwidth=0, highlightthickness=0, bg=self._colors['right_panel'])
        filters_scroll = ttk.Scrollbar(filters_controls_frame, orient="vertical", command=filters_canvas.yview, style='Blue.Vertical.TScrollbar')
        filters_canvas.configure(yscrollcommand=filters_scroll.set)
        filters_scroll.pack(side="right", fill="y")
        filters_canvas.pack(side="left", fill="both", expand=True)
        
        filters_container = ttk.Frame(filters_canvas, style='RightPanel.TFrame')
        filters_canvas.create_window((0, 0), window=filters_container, anchor='nw', width=350)
        
        def _on_filters_config(event):
            filters_canvas.configure(scrollregion=filters_canvas.bbox("all"))
            try:
                filters_canvas.itemconfigure(filters_canvas.winfo_children()[0], width=filters_canvas.winfo_width()-4)
            except Exception:
                pass
        filters_container.bind("<Configure>", _on_filters_config)
        
        # Color & Tone Filters
        ttk.Label(filters_container, text='🎨 Color & Tone', font=('Segoe UI', 11, 'bold'), style='RightPanel.TLabel').pack(anchor='w', padx=8, pady=(15,6))
        color_filters_frame = ttk.Frame(filters_container, style='RightPanel.TFrame')
        color_filters_frame.pack(fill='x', padx=8)
        
        color_filters = [
            ('Grayscale', '⚫', self.apply_grayscale),
            ('Sepia', '🟫', self.apply_sepia),
            ('Invert', '🔄', self.apply_invert),
            ('CLAHE', '🌓', self.apply_clahe),
            ('Histogram Eq', '📊', self.apply_hist_eq),
        ]
        
        for i, (name, icon, func) in enumerate(color_filters):
            row, col = divmod(i, 3)
            if col == 0:
                row_frame = ttk.Frame(color_filters_frame, style='RightPanel.TFrame')
                row_frame.pack(fill='x', pady=2)
            btn = ttk.Button(row_frame, text=f'{icon} {name}', command=func, style='Filter.TButton')
            btn.pack(side='left', expand=True, fill='x', padx=2, pady=2)
        
        ttk.Separator(filters_container, style='TSeparator').pack(fill='x', pady=15, padx=8)
        
        # Sharpening & Detail Filters
        ttk.Label(filters_container, text='🔍 Sharpening & Detail', font=('Segoe UI', 11, 'bold'), style='RightPanel.TLabel').pack(anchor='w', padx=8, pady=(4,6))
        sharp_filters_frame = ttk.Frame(filters_container, style='RightPanel.TFrame')
        sharp_filters_frame.pack(fill='x', padx=8)
        
        sharp_filters = [
            ('Sharpen', '⚡', self.apply_sharpen),
            ('Unsharp Mask', '🎯', self.apply_unsharp),
            ('Sobel Edge', '🔲', self.apply_sobel),
            ('Canny Edge', '📐', self.apply_canny),
            ('Emboss', '🏛️', self.apply_emboss),
        ]
        
        for i, (name, icon, func) in enumerate(sharp_filters):
            row, col = divmod(i, 3)
            if col == 0:
                row_frame = ttk.Frame(sharp_filters_frame, style='RightPanel.TFrame')
                row_frame.pack(fill='x', pady=2)
            btn = ttk.Button(row_frame, text=f'{icon} {name}', command=func, style='Filter.TButton')
            btn.pack(side='left', expand=True, fill='x', padx=2, pady=2)
        
        ttk.Separator(filters_container, style='TSeparator').pack(fill='x', pady=15, padx=8)
        
        # Smoothing & Noise Filters
        ttk.Label(filters_container, text='🌀 Smoothing & Noise', font=('Segoe UI', 11, 'bold'), style='RightPanel.TLabel').pack(anchor='w', padx=8, pady=(4,6))
        smooth_filters_frame = ttk.Frame(filters_container, style='RightPanel.TFrame')
        smooth_filters_frame.pack(fill='x', padx=8)
        
        smooth_filters = [
            ('Gaussian Blur', '🌫️', self.apply_gaussian),
            ('Median Blur', '🔘', self.apply_median),
            ('Bilateral', '🎭', self.apply_bilateral),
            ('Denoise', '🧹', self.apply_denoise),
            ('Smoothing', '💎', self.apply_smoothing),
        ]
        
        for i, (name, icon, func) in enumerate(smooth_filters):
            row, col = divmod(i, 3)
            if col == 0:
                row_frame = ttk.Frame(smooth_filters_frame, style='RightPanel.TFrame')
                row_frame.pack(fill='x', pady=2)
            btn = ttk.Button(row_frame, text=f'{icon} {name}', command=func, style='Filter.TButton')
            btn.pack(side='left', expand=True, fill='x', padx=2, pady=2)
        
        ttk.Separator(filters_container, style='TSeparator').pack(fill='x', pady=15, padx=8)
        
        # Special Effects Filters
        ttk.Label(filters_container, text='✨ Special Effects', font=('Segoe UI', 11, 'bold'), style='RightPanel.TLabel').pack(anchor='w', padx=8, pady=(4,6))
        special_filters_frame = ttk.Frame(filters_container, style='RightPanel.TFrame')
        special_filters_frame.pack(fill='x', padx=8)
        
        special_filters = [
            ('Low Pass', '📉', self.apply_lowpass),
            ('High Pass', '📈', self.apply_highpass),
            ('Salt & Pepper', '🧂', self.apply_salt_pepper),
        ]
        
        for i, (name, icon, func) in enumerate(special_filters):
            row, col = divmod(i, 3)
            if col == 0:
                row_frame = ttk.Frame(special_filters_frame, style='RightPanel.TFrame')
                row_frame.pack(fill='x', pady=2)
            btn = ttk.Button(row_frame, text=f'{icon} {name}', command=func, style='Filter.TButton')
            btn.pack(side='left', expand=True, fill='x', padx=2, pady=2)
        
        # Add some empty space at the bottom
        ttk.Frame(filters_container, height=20, style='RightPanel.TFrame').pack()

        # --- ADVANCED PANEL ---
        self.advanced_panel = ttk.Frame(right_content_frame, style='RightPanel.TFrame')
        ttk.Label(self.advanced_panel, text='🎨 Smart Remove / Inpaint', font=('Segoe UI', 11, 'bold'), style='RightPanel.TLabel').pack(anchor='w', padx=8, pady=(15,4))
        ttk.Button(self.advanced_panel, text='Start Remove Brush', command=self.activate_remove).pack(fill='x', padx=8, pady=4)
        ttk.Label(self.advanced_panel, text='Brush radius', style='RightPanel.TLabel').pack(anchor='w', padx=8, pady=(8,0))
        self.brush_slider = ttk.Scale(self.advanced_panel, from_=5, to=200, command=self._update_brush_radius, style='RightPanel.Horizontal.TScale')
        self.brush_slider.set(self.remove_brush_radius)
        self.brush_slider.pack(fill='x', padx=8, pady=4)
        ttk.Checkbutton(self.advanced_panel, text='Refine mask with GrabCut', variable=self.refine_with_grabcut, style='RightPanel.TCheckbutton').pack(anchor='w', padx=8, pady=4)
        ttk.Label(self.advanced_panel, text='Inpaint method', style='RightPanel.TLabel').pack(anchor='w', padx=8, pady=(8,0))
        inpaint_combo = ttk.Combobox(self.advanced_panel, textvariable=self.inpaint_method, values=['telea', 'ns'], state='readonly', style='TCombobox')
        inpaint_combo.pack(fill='x', padx=8, pady=4)
        ttk.Button(self.advanced_panel, text='Apply Inpainting', command=self.apply_inpainting, style='Apply.TButton').pack(fill='x', padx=8, pady=10)
        ttk.Button(self.advanced_panel, text='Clear Remove Mask', command=self.clear_remove_mask).pack(fill='x', padx=8, pady=4)

        # --- TOOLS PANEL ---
        self.tools_panel = ttk.Frame(right_content_frame, style='RightPanel.TFrame')
        ttk.Label(self.tools_panel, text='✂️ Transformation Tools', font=('Segoe UI', 11, 'bold'), style='RightPanel.TLabel').pack(anchor='w', padx=8, pady=(15,4))
        ttk.Button(self.tools_panel, text='Crop Image', command=self.activate_crop).pack(fill='x', padx=8, pady=4)
        ttk.Button(self.tools_panel, text='Rotate 90° CW', command=lambda: self._rotate_preview(90)).pack(fill='x', padx=8, pady=4)
        ttk.Button(self.tools_panel, text='Create 2x2 Collage', command=self.create_collage).pack(fill='x', padx=8, pady=4)
        ttk.Separator(self.tools_panel, style='TSeparator').pack(fill='x', pady=15, padx=8) 
        ttk.Label(self.tools_panel, text='✨ Utility Tools', font=('Segoe UI', 11, 'bold'), style='RightPanel.TLabel').pack(anchor='w', padx=8, pady=(4,6))
        ttk.Button(self.tools_panel, text='Auto Enhance (Denoise + CLAHE + Unsharp)', command=self.auto_enhance).pack(fill='x', padx=8, pady=4)
        ttk.Button(self.tools_panel, text='Add Text', command=self.add_text).pack(fill='x', padx=8, pady=4)
        ttk.Button(self.tools_panel, text='Draw on Image (Black)', command=self.activate_draw).pack(fill='x', padx=8, pady=4)

        self.show_right_panel('adjust')
        
        # Initialize crop/draw flags
        self.crop_mode = False
        self.draw_mode = False
        self.crop_start = None
        self.crop_rect = None

    # ---------- File operations ----------
    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[('Images', '*.png;*.jpg;*.jpeg;*.bmp;*.tiff;*.webp')])
        if not path:
            return
        img = read_image_arabic(path)
        if img is None:
            messagebox.showerror('Error', 'Could not open the selected image.')
            return
        self.image_path = path
        self.orig_image = img.copy()
        self.current_image = img.copy()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._push_undo()
        self.remove_mask = Image.new('L', self.current_image.size, 0)
        self._refresh_canvas()
        self.update_metrics()
        self.canvas.delete('placeholder')

    def _handle_canvas_click(self, event):
        if self.current_image is None:
            tags = self.canvas.gettags('placeholder')
            if 'placeholder' in tags:
                self.canvas.delete('placeholder')
                self.open_image()

    def save_as(self):
        if self.current_image is None:
            return
        path = filedialog.asksaveasfilename(defaultextension='.jpg', filetypes=[('JPEG', '*.jpg'), ('PNG', '*.png'), ('All files', '*.*')])
        if path:
            self.current_image.save(path)
            messagebox.showinfo('Saved', f'Saved to {path}')

    # ---------- Undo / Redo ----------
    def _push_undo(self):
        if self.current_image is None:
            return
        self.undo_stack.append(self.current_image.copy())
        if len(self.undo_stack) > self.max_history:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def undo(self):
        if len(self.undo_stack) <= 1:
            return
        if self.compare_mode:
            self.compare_mode = False
        self.redo_stack.append(self.undo_stack.pop())
        self.current_image = self.undo_stack[-1].copy()
        self._refresh_canvas()
        self.update_metrics()

    def redo(self):
        if not self.redo_stack:
            return
        if self.compare_mode:
            self.compare_mode = False
        img = self.redo_stack.pop()
        self.current_image = img.copy()
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    # ---------- UI Helpers ----------
    def switch_theme(self):
        self._apply_theme()
        self._refresh_canvas()

    def _on_canvas_resize(self, event):
        self._refresh_canvas()

    def _refresh_canvas(self):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        self.canvas.delete('split_line', 'compare_label')
        
        if self.current_image is None:
            self.canvas.delete('all')
            self.canvas.create_text(
                cw//2, ch//2, 
                text="No image loaded\nClick 'Open' to load an image and start editing", 
                fill=self._colors['fg'], font=('Segoe UI', 14), tag='placeholder'
            )
            return

        # Comparison mode
        if self.compare_mode and self.orig_image is not None:
            self.canvas.delete('all')
            o = self.orig_image.copy().convert('RGB')
            c = self.current_image.copy().convert('RGB')
            if o.size != c.size:
                c = c.resize(o.size, Image.LANCZOS)
            w, h = o.size
            comparison_img = Image.new('RGB', (w * 2, h))
            comparison_img.paste(o, (0, 0))
            comparison_img.paste(c, (w, 0))
            iw, ih = comparison_img.size
            scale = min(max(0.1, cw / iw), max(0.1, ch / ih))
            new_w = int(iw * scale)
            new_h = int(ih * scale)
            img_resized = comparison_img.resize((new_w, new_h), Image.LANCZOS)
            self.display_image = ImageTk.PhotoImage(img_resized)
            self.canvas.create_image(cw // 2, ch // 2, image=self.display_image, anchor='center')
            line_x = cw // 2
            self.canvas.create_line(line_x, 0, line_x, ch, fill='white', width=2, tags='split_line')
            mid_x = cw // 2
            mid_y = ch // 2
            self.canvas.create_text(
                mid_x - new_w // 4, mid_y - new_h // 2 + 10,
                text='ORIGINAL', fill='white', font=('Segoe UI', 12, 'bold'), anchor='n', tags='compare_label'
            )
            self.canvas.create_text(
                mid_x + new_w // 4, mid_y - new_h // 2 + 10,
                text='CURRENT', fill=self._colors['accent'], font=('Segoe UI', 12, 'bold'), anchor='n', tags='compare_label'
            )
            return

        # Normal single image display
        img = self.current_image.copy()
        iw, ih = img.size
        scale = min(max(0.1, cw / iw), max(0.1, ch / ih))
        new_w = int(iw * scale)
        new_h = int(ih * scale)
        img_resized = img.resize((new_w, new_h), Image.LANCZOS)
        
        # If remove mask painting mode: overlay mask preview
        if self.remove_mode and self.remove_mask is not None:
            mask_preview = self.remove_mask.resize((new_w, new_h), Image.NEAREST)
            overlay = Image.new('RGBA', (new_w, new_h), (255,0,0,0))
            overlay_arr = np.array(overlay)
            mask_arr = np.array(mask_preview)
            overlay_arr[mask_arr>0, 0] = 255
            overlay_arr[mask_arr>0, 1] = 0
            overlay_arr[mask_arr>0, 2] = 0
            overlay_arr[mask_arr>0, 3] = 90
            overlay = Image.fromarray(overlay_arr, mode='RGBA')
            base = img_resized.convert('RGBA')
            combined = Image.alpha_composite(base, overlay)
            self.display_image = ImageTk.PhotoImage(combined)
        else:
            self.display_image = ImageTk.PhotoImage(img_resized)
    
        self.canvas.delete('all')
        self.canvas.create_image(cw//2, ch//2, image=self.display_image, anchor='center')

    # ---------- Preview adjustments (non-destructive preview) ----------
    def preview_adjust(self, *_):
        if self.orig_image is None:
            return
        if self.compare_mode:
            self.compare_mode = False
        img = self.orig_image.copy()
        enh_b = ImageEnhance.Brightness(img).enhance(self.brightness.get())
        enh_c = ImageEnhance.Contrast(enh_b).enhance(self.contrast.get())
        img = enh_c
        g = self.gamma.get()
        if abs(g - 1.0) > 1e-3:
            lut = [pow(i / 255., 1.0 / g) * 255 for i in range(256)]
            lut = lut * 3
            img = img.point(lut)
        sat = self.saturation.get()
        if abs(sat - 1.0) > 1e-3:
            converter = ImageEnhance.Color(img)
            img = converter.enhance(sat)
        self.current_image = img
        if self.remove_mask is None or self.remove_mask.size != self.current_image.size:
            self.remove_mask = Image.new('L', self.current_image.size, 0)
        self._refresh_canvas()
        self.update_metrics()

    def apply_changes(self):
        if self.current_image is None:
            return
        if self.compare_mode:
            self.compare_mode = False
        self._push_undo()
        self.orig_image = self.current_image.copy()
        self.update_metrics()
        self._refresh_canvas()

    def reset_changes(self):
        if self.orig_image is None:
            return
        if self.compare_mode:
            self.compare_mode = False
        self.current_image = self.orig_image.copy()
        self._push_undo()
        self.remove_mask = Image.new('L', self.current_image.size, 0)
        self.brightness.set(1.0)
        self.contrast.set(1.0)
        self.saturation.set(1.0)
        self.gamma.set(1.0)
        self._refresh_canvas()
        self.update_metrics()

    # ---------- Filters & Effects ----------
    def _exit_compare_mode(self):
        if self.compare_mode:
            self.compare_mode = False

    def apply_grayscale(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        self.current_image = ImageOps.grayscale(self.current_image).convert('RGB')
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_sharpen(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        self.current_image = self.current_image.filter(ImageFilter.SHARPEN)
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_unsharp(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        self.current_image = self.current_image.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_gaussian(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        self.current_image = self.current_image.filter(ImageFilter.GaussianBlur(radius=2))
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_median(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        self.current_image = self.current_image.filter(ImageFilter.MedianFilter(size=3))
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_bilateral(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        cv = pil_to_cv(self.current_image)
        out = cv2.bilateralFilter(cv, d=9, sigmaColor=75, sigmaSpace=75)
        self.current_image = cv_to_pil(out)
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_denoise(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        cv = pil_to_cv(self.current_image)
        out = cv2.fastNlMeansDenoisingColored(cv, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21)
        self.current_image = cv_to_pil(out)
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_clahe(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        cv = pil_to_cv(self.current_image)
        lab = cv2.cvtColor(cv, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl,a,b))
        out = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        self.current_image = cv_to_pil(out)
        self._push_undo() 
        self._refresh_canvas()
        self.update_metrics()

    def apply_hist_eq(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        cv = pil_to_cv(self.current_image)
        img_yuv = cv2.cvtColor(cv, cv2.COLOR_BGR2YUV)
        img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
        out = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
        self.current_image = cv_to_pil(out)
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_canny(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        cv = pil_to_cv(self.current_image)
        gray = cv2.cvtColor(cv, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        self.current_image = cv_to_pil(edges_bgr)
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_invert(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        self.current_image = ImageOps.invert(self.current_image.convert('RGB'))
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_sepia(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        arr = np.array(self.current_image.convert('RGB'))
        tr = (arr[:,:,0] * 0.393 + arr[:,:,1] * 0.769 + arr[:,:,2] * 0.189)
        tg = (arr[:,:,0] * 0.349 + arr[:,:,1] * 0.686 + arr[:,:,2] * 0.168)
        tb = (arr[:,:,0] * 0.272 + arr[:,:,1] * 0.534 + arr[:,:,2] * 0.131)
        out = np.stack([tr,tg,tb], axis=2)
        out = np.clip(out, 0, 255).astype(np.uint8)
        self.current_image = Image.fromarray(out)
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_emboss(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        self.current_image = self.current_image.filter(ImageFilter.EMBOSS)
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    # ---------- NEW FILTERS ----------
    
    def apply_smoothing(self):
        """Apply smoothing filter using averaging"""
        if self.current_image is None: return
        self._exit_compare_mode()
        cv = pil_to_cv(self.current_image)
        kernel = np.ones((5, 5), np.float32) / 25
        smoothed = cv2.filter2D(cv, -1, kernel)
        self.current_image = cv_to_pil(smoothed)
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_lowpass(self):
        """Apply low-pass filter (blurring)"""
        if self.current_image is None: return
        self._exit_compare_mode()
        cv = pil_to_cv(self.current_image)
        # Gaussian blur as low-pass filter
        lowpass = cv2.GaussianBlur(cv, (9, 9), 3)
        self.current_image = cv_to_pil(lowpass)
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_highpass(self):
        """Apply high-pass filter (edge enhancement)"""
        if self.current_image is None: return
        self._exit_compare_mode()
        cv = pil_to_cv(self.current_image)
        # Convert to grayscale
        gray = cv2.cvtColor(cv, cv2.COLOR_BGR2GRAY)
        # Apply Gaussian blur (low-pass)
        lowpass = cv2.GaussianBlur(gray, (9, 9), 3)
        # Subtract low-pass from original to get high-pass
        highpass = cv2.subtract(gray, lowpass)
        # Convert back to 3 channels
        highpass_bgr = cv2.cvtColor(highpass, cv2.COLOR_GRAY2BGR)
        self.current_image = cv_to_pil(highpass_bgr)
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_salt_pepper(self):
        """Add salt and pepper noise"""
        if self.current_image is None: return
        self._exit_compare_mode()
        cv = pil_to_cv(self.current_image)
        # Add salt and pepper noise
        noise = cv.copy()
        # Salt noise (white pixels)
        salt = np.random.randint(0, 255, cv.shape[:2])
        noise[salt < 10] = [255, 255, 255]
        # Pepper noise (black pixels)
        pepper = np.random.randint(0, 255, cv.shape[:2])
        noise[pepper < 10] = [0, 0, 0]
        self.current_image = cv_to_pil(noise)
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def apply_sobel(self):
        """Apply Sobel edge detection"""
        if self.current_image is None: return
        self._exit_compare_mode()
        cv = pil_to_cv(self.current_image)
        # Convert to grayscale
        gray = cv2.cvtColor(cv, cv2.COLOR_BGR2GRAY)
        # Apply Sobel in X and Y directions
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        # Combine
        sobel = np.sqrt(sobelx**2 + sobely**2)
        # Normalize to 0-255
        sobel = np.uint8(np.clip(sobel, 0, 255))
        # Convert back to 3 channels
        sobel_bgr = cv2.cvtColor(sobel, cv2.COLOR_GRAY2BGR)
        self.current_image = cv_to_pil(sobel_bgr)
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    # ---------- Tools ----------
    def auto_enhance(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        # Denoise -> CLAHE -> Unsharp
        self.apply_denoise()
        self.apply_clahe()
        self.apply_unsharp()
        messagebox.showinfo('Auto Enhance', 'Auto-enhancement applied (denoise -> CLAHE -> unsharp)')

    def create_collage(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        img = self.current_image.copy()
        w,h = img.size
        new = Image.new('RGB', (w*2, h*2))
        new.paste(img, (0,0))
        new.paste(img.rotate(90), (w,0))
        new.paste(img.rotate(180), (0,h))
        new.paste(img.rotate(270), (w,h))
        self.current_image = new
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    # ---------- Crop / Draw / Text ----------
    def activate_crop(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        self.crop_mode = True
        self.draw_mode = False
        self.remove_mode = False
        self.canvas.unbind('<B1-Motion>')
        self.canvas.unbind('<ButtonPress-1>')
        self.canvas.unbind('<ButtonRelease-1>')
        self.canvas.bind('<ButtonPress-1>', self._crop_start)
        self.canvas.bind('<B1-Motion>', self._crop_drag)
        self.canvas.bind('<ButtonRelease-1>', self._crop_end)
        messagebox.showinfo('Crop', 'Drag on the image to select crop area')

    def _crop_start(self, event):
        self.crop_start = (event.x, event.y)
        self.crop_rect = None

    def _crop_drag(self, event):
        if self.crop_start is None: return
        x0,y0 = self.crop_start
        x1,y1 = event.x, event.y
        self.canvas.delete('croprect')
        self.canvas.create_rectangle(x0,y0,x1,y1, outline='red', tag='croprect')

    def _crop_end(self, event):
        if self.crop_start is None: return
        x0,y0 = self.crop_start
        x1,y1 = event.x, event.y
        self.canvas.delete('croprect')
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        iw, ih = self.current_image.size
        scale = min(max(0.1, canvas_w / iw), max(0.1, canvas_h / ih))
        img_w, img_h = int(iw*scale), int(ih*scale)
        tx = (canvas_w - img_w)//2
        ty = (canvas_h - img_h)//2
        left = int(max(0, (min(x0, x1) - tx) / scale))
        upper = int(max(0, (min(y0, y1) - ty) / scale))
        right = int(min(iw, (max(x0, x1) - tx) / scale))
        lower = int(min(ih, (max(y0, y1) - ty) / scale))
        if right <= left or lower <= upper: 
            self.crop_start = None
            self.canvas.bind('<Button-1>', self._handle_canvas_click)
            return
        img = self.current_image
        cropped = img.crop((left, upper, right, lower))
        self.current_image = cropped
        if self.remove_mask is not None:
            self.remove_mask = self.remove_mask.crop((left, upper, right, lower))
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()
        self.crop_start = None
        self.canvas.bind('<Button-1>', self._handle_canvas_click)

    def add_text(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        txt = simpledialog.askstring('Add Text', 'Enter text to overlay:')
        if not txt: return
        img = self.current_image.copy()
        d = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype('arial.ttf', 48)
        except Exception:
            font = ImageFont.load_default()
        d.text((10,10), txt, fill=(255, 200, 0), font=font)
        self.current_image = img
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

    def activate_draw(self):
        if self.current_image is None: return
        self._exit_compare_mode()
        self.draw_mode = True
        self.crop_mode = False
        self.remove_mode = False
        self.canvas.unbind('<ButtonPress-1>')
        self.canvas.unbind('<ButtonRelease-1>')
        self.canvas.unbind('<B1-Motion>')
        self.canvas.bind('<B1-Motion>', self._draw_on_canvas)
        self.canvas.bind('<ButtonRelease-1>', self._draw_release) 
        messagebox.showinfo('Draw', 'Drag the mouse to draw on the image (black color)')

    def _draw_on_canvas(self, event):
        if not self.draw_mode: return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        iw, ih = self.current_image.size
        scale = min(max(0.1, cw / iw), max(0.1, ch / ih))
        img_w, img_h = int(iw*scale), int(ih*scale)
        tx = (cw - img_w)//2
        ty = (ch - img_h)//2
        relx = (event.x - tx) / scale
        rely = (event.y - ty) / scale
        brush_size = 5
        l = int(max(0, relx - brush_size))
        u = int(max(0, rely - brush_size))
        r = int(min(iw, relx + brush_size))
        d = int(min(ih, rely + brush_size))
        if r<=l or d<=u: return
        img_arr = np.array(self.current_image)
        img_arr[u:d, l:r] = [0,0,0]
        self.current_image = Image.fromarray(img_arr)
        self._refresh_canvas()

    def _draw_release(self, event):
        self._push_undo()
        self.update_metrics()
        self.canvas.unbind('<ButtonRelease-1>')
        self.canvas.unbind('<B1-Motion>')
        self.canvas.bind('<Button-1>', self._handle_canvas_click)

    # ---------- Remove / Inpainting tools ----------
    def activate_remove(self):
        if self.current_image is None:
            messagebox.showwarning('No Image', 'Load an image first.')
            return
        self._exit_compare_mode()
        if self.remove_mask is None or self.remove_mask.size != self.current_image.size:
            self.remove_mask = Image.new('L', self.current_image.size, 0)
        self.remove_mode = True
        self.crop_mode = False
        self.draw_mode = False
        self.canvas.unbind('<ButtonPress-1>')
        self.canvas.unbind('<ButtonRelease-1>')
        self.canvas.unbind('<B1-Motion>')
        self.canvas.bind('<B1-Motion>', self._paint_remove_mask)
        self.canvas.bind('<ButtonRelease-1>', lambda e: None)
        messagebox.showinfo('Remove Mode', 'Paint over the unwanted object/person (it will show as red). Use Apply Inpainting when ready.\nUse Clear Remove Mask to reset.')

    def _update_brush_radius(self, val):
        try:
            self.remove_brush_radius = int(float(val))
        except:
            pass

    def _paint_remove_mask(self, event):
        if not self.remove_mode or self.remove_mask is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        iw, ih = self.current_image.size
        scale = min(max(0.1, cw / iw), max(0.1, ch / ih))
        img_w, img_h = int(iw*scale), int(ih*scale)
        tx = (cw - img_w)//2
        ty = (ch - img_h)//2
        relx = (event.x - tx) / scale
        rely = (event.y - ty) / scale
        r = self.remove_brush_radius
        l = int(relx - r)
        u = int(rely - r)
        right = int(relx + r)
        d = int(rely + r)
        draw = ImageDraw.Draw(self.remove_mask)
        draw.ellipse((l, u, right, d), fill=255)
        self._refresh_canvas()

    def clear_remove_mask(self):
        if self.remove_mask is None:
            return
        self._exit_compare_mode()
        self.remove_mask = Image.new('L', self.current_image.size, 0)
        self.remove_mode = False
        self.canvas.unbind('<B1-Motion>')
        self.canvas.unbind('<ButtonRelease-1>')
        self.canvas.bind('<Button-1>', self._handle_canvas_click)
        self._refresh_canvas()
        messagebox.showinfo('Remove Mask', 'Remove mask cleared. Exited Remove Mode.')

    def apply_inpainting(self):
        if self.current_image is None:
            messagebox.showwarning('No Image', 'Load an image first.')
            return
        if self.remove_mask is None:
            messagebox.showwarning('No mask', 'Draw the remove mask first (Start Remove Brush).')
            return
        self._exit_compare_mode()
        mask_arr = np.array(self.remove_mask.convert('L'))
        if mask_arr.sum() == 0:
            messagebox.showwarning('Empty Mask', 'Remove mask is empty — paint over the object to remove first.')
            return
        if self.refine_with_grabcut.get():
            try:
                img_cv = pil_to_cv(self.current_image)
                ys, xs = np.where(mask_arr > 0)
                if len(xs) > 0 and len(ys) > 0:
                    x0, x1 = xs.min(), xs.max()
                    y0, y1 = ys.min(), ys.max()
                    margin = 10
                    rect = (max(0, x0-margin), max(0, y0-margin), min(img_cv.shape[1]-1, x1+margin), min(img_cv.shape[0]-1, y1+margin))
                    rect_gc = (rect[0], rect[1], rect[2]-rect[0], rect[3]-rect[1])
                    mask_gc = np.zeros(img_cv.shape[:2], np.uint8)
                    bgdModel = np.zeros((1, 65), np.float64)
                    fgdModel = np.zeros((1, 65), np.float64)
                    try:
                        cv2.grabCut(img_cv, mask_gc, rect_gc, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
                        newmask = np.where((mask_gc == 2) | (mask_gc == 0), 0, 255).astype('uint8')
                        mask_arr = np.clip(mask_arr | newmask, 0, 255)
                    except Exception:
                        pass
            except Exception:
                pass
        try:
            img_cv = pil_to_cv(self.current_image)
            inp_mask = (mask_arr > 0).astype('uint8') * 255
            method = cv2.INPAINT_TELEA if self.inpaint_method.get() == 'telea' else cv2.INPAINT_NS
            h, w = inp_mask.shape
            radius = max(3, int(min(w, h) * 0.01))
            out = cv2.inpaint(img_cv, inp_mask, radius, method)
            self._push_undo()
            self.current_image = cv_to_pil(out)
            self.remove_mask = Image.new('L', self.current_image.size, 0)
            self.remove_mode = False
            self.canvas.unbind('<B1-Motion>')
            self.canvas.unbind('<ButtonRelease-1>')
            self.canvas.bind('<Button-1>', self._handle_canvas_click) 
            self._refresh_canvas()
            self.update_metrics()
            messagebox.showinfo('Inpainting', 'Inpainting applied successfully.')
        except Exception as e:
            messagebox.showerror('Inpainting Error', str(e))

    # ---------- Compare Toggle ----------
    def toggle_compare_view(self):
        if self.orig_image is None or self.current_image is None:
            return
        self.compare_mode = not self.compare_mode
        self._refresh_canvas()
        if self.compare_mode:
            messagebox.showinfo('Compare View', 'Split-screen comparison enabled. Click the button again to exit.')
        else:
            self.canvas.unbind('<ButtonPress-1>')
            self.canvas.unbind('<ButtonRelease-1>')
            self.canvas.unbind('<B1-Motion>')
            self.canvas.bind('<Button-1>', self._handle_canvas_click)
            messagebox.showinfo('Compare View', 'Split-screen comparison disabled.')

    # ---------- Utilities for mapping canvas <-> image coords ----------
    def _canvas_to_image_bbox(self, cx, cy, cw, ch):
        if self.current_image is None: return None
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        iw, ih = self.current_image.size
        scale = min(max(0.1, canvas_w / iw), max(0.1, canvas_h / ih))
        img_w, img_h = int(iw*scale), int(ih*scale)
        tx = (canvas_w - img_w)//2
        ty = (canvas_h - img_h)//2
        relx = (cx - tx) / scale
        rely = (cy - ty) / scale
        left = int(max(0, relx))
        upper = int(max(0, rely))
        right = int(min(iw, relx + cw/scale))
        lower = int(min(ih, rely + ch/scale))
        if right<=left or lower<=upper: return None
        return (left, upper, right, lower)

    # ---------- Metrics ----------
    def update_metrics(self):
        if self.orig_image is None or self.current_image is None:
            self.metrics_label.config(text='PSNR: -    RMSE: -')
            return
        o = np.array(self.orig_image.convert('RGB')).astype(np.float64)
        c = np.array(self.current_image.convert('RGB')).astype(np.float64)
        if o.shape != c.shape:
            c = cv2.resize(c, (o.shape[1], o.shape[0])).astype(np.float64)
        p = psnr(o, c)
        r = rmse(o, c)
        p_text = '∞' if p==float('inf') else f'{p:.2f} dB'
        self.metrics_label.config(text=f'PSNR: {p_text}    RMSE: {r:.2f}')

    def _rotate_preview(self, deg):
        if self.current_image is None: return
        self._exit_compare_mode()
        self.current_image = self.current_image.rotate(-deg, expand=True)
        self._push_undo()
        self._refresh_canvas()
        self.update_metrics()

_web_app = FastAPI(title="Image Processing Toolbox")
_web_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_uploaded_images = {}

def _decode_upload(data):
    arr = np.frombuffer(data, dtype=np.uint8)
    cv = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if cv is None:
        raise HTTPException(status_code=400, detail="Could not decode the uploaded image")
    if cv.ndim == 2:
        pil = Image.fromarray(cv, mode="L").convert("RGB")
    elif cv.shape[2] == 4:
        pil = Image.fromarray(cv2.cvtColor(cv, cv2.COLOR_BGRA2RGBA)).convert("RGB")
    else:
        pil = Image.fromarray(cv2.cvtColor(cv, cv2.COLOR_BGR2RGB))
    return pil

def _encode_image(image):
    output = BytesIO()
    image.convert("RGB").save(output, format="PNG")
    return output.getvalue()

def _store_image(image, filename):
    image_id = uuid.uuid4().hex
    _uploaded_images[image_id] = {"image": image.convert("RGB").copy(), "filename": filename}
    return image_id

def _get_image(image_id):
    record = _uploaded_images.get(image_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Unknown or expired image ID")
    return record["image"].copy(), record["filename"]

LABS = {
    "lab1": {
        "title": "Color & Tone",
        "operations": {
            "grayscale": {"name": "Grayscale", "parameters": []},
            "invert": {"name": "Invert", "parameters": []},
            "sepia": {"name": "Sepia", "parameters": []},
            "brightness": {"name": "Brightness", "parameters": [
                {"id": "factor", "label": "Brightness factor", "type": "number", "default": 1.0, "min": 0.2, "max": 2.5, "step": 0.05}
            ]},
            "contrast": {"name": "Contrast", "parameters": [
                {"id": "factor", "label": "Contrast factor", "type": "number", "default": 1.0, "min": 0.2, "max": 2.5, "step": 0.05}
            ]},
            "saturation": {"name": "Saturation", "parameters": [
                {"id": "factor", "label": "Saturation factor", "type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}
            ]},
            "gamma": {"name": "Gamma", "parameters": [
                {"id": "gamma", "label": "Gamma", "type": "number", "default": 1.0, "min": 0.2, "max": 3.0, "step": 0.05}
            ]},
            "clahe": {"name": "CLAHE", "parameters": [
                {"id": "clip_limit", "label": "Clip limit", "type": "number", "default": 2.0, "min": 0.1, "max": 10.0, "step": 0.1},
                {"id": "tile_size", "label": "Tile grid size", "type": "number", "default": 8, "min": 2, "max": 64, "step": 1}
            ]},
            "histogram_equalization": {"name": "Histogram Equalization", "parameters": []},
        },
    },
    "lab2": {
        "title": "Detail & Noise",
        "operations": {
            "sharpen": {"name": "Sharpen", "parameters": []},
            "unsharp": {"name": "Unsharp Mask", "parameters": [
                {"id": "radius", "label": "Radius", "type": "number", "default": 2.0, "min": 0.1, "max": 20.0, "step": 0.1},
                {"id": "percent", "label": "Percent", "type": "number", "default": 150, "min": 1, "max": 500, "step": 1},
                {"id": "threshold", "label": "Threshold", "type": "number", "default": 3, "min": 0, "max": 255, "step": 1}
            ]},
            "gaussian": {"name": "Gaussian Blur", "parameters": [
                {"id": "radius", "label": "Radius", "type": "number", "default": 2.0, "min": 0.1, "max": 30.0, "step": 0.1}
            ]},
            "median": {"name": "Median Blur", "parameters": [
                {"id": "size", "label": "Kernel size", "type": "number", "default": 3, "min": 3, "max": 31, "step": 2}
            ]},
            "bilateral": {"name": "Bilateral Filter", "parameters": [
                {"id": "diameter", "label": "Diameter", "type": "number", "default": 9, "min": 1, "max": 31, "step": 1},
                {"id": "sigma_color", "label": "Sigma color", "type": "number", "default": 75.0, "min": 1.0, "max": 250.0, "step": 1.0},
                {"id": "sigma_space", "label": "Sigma space", "type": "number", "default": 75.0, "min": 1.0, "max": 250.0, "step": 1.0}
            ]},
            "denoise": {"name": "Fast NLM Denoise", "parameters": [
                {"id": "h", "label": "Luma strength", "type": "number", "default": 10.0, "min": 1.0, "max": 50.0, "step": 1.0},
                {"id": "h_color", "label": "Color strength", "type": "number", "default": 10.0, "min": 1.0, "max": 50.0, "step": 1.0}
            ]},
            "smoothing": {"name": "Averaging Smoothing", "parameters": [
                {"id": "kernel_size", "label": "Kernel size", "type": "number", "default": 5, "min": 1, "max": 31, "step": 2}
            ]},
            "emboss": {"name": "Emboss", "parameters": []},
        },
    },
    "lab3": {
        "title": "Edge & Frequency",
        "operations": {
            "canny": {"name": "Canny Edge", "parameters": [
                {"id": "threshold1", "label": "Lower threshold", "type": "number", "default": 100, "min": 0, "max": 255, "step": 1},
                {"id": "threshold2", "label": "Upper threshold", "type": "number", "default": 200, "min": 0, "max": 255, "step": 1}
            ]},
            "sobel": {"name": "Sobel Combined", "parameters": [
                {"id": "kernel_size", "label": "Kernel size", "type": "number", "default": 3, "min": 1, "max": 31, "step": 2}
            ]},
            "lowpass": {"name": "Low Pass", "parameters": [
                {"id": "kernel_size", "label": "Kernel size", "type": "number", "default": 9, "min": 3, "max": 31, "step": 2},
                {"id": "sigma", "label": "Sigma", "type": "number", "default": 3.0, "min": 0.1, "max": 30.0, "step": 0.1}
            ]},
            "highpass": {"name": "High Pass", "parameters": [
                {"id": "kernel_size", "label": "Kernel size", "type": "number", "default": 9, "min": 3, "max": 31, "step": 2},
                {"id": "sigma", "label": "Sigma", "type": "number", "default": 3.0, "min": 0.1, "max": 30.0, "step": 0.1}
            ]},
        },
    },
    "lab4": {
        "title": "Geometric Tools",
        "operations": {
            "rotate": {"name": "Rotate", "parameters": [
                {"id": "degrees", "label": "Degrees clockwise", "type": "number", "default": 90, "min": -360, "max": 360, "step": 1}
            ]},
            "crop": {"name": "Crop", "parameters": [
                {"id": "left", "label": "Left", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "top", "label": "Top", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "right", "label": "Right", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "bottom", "label": "Bottom", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1}
            ]},
            "collage": {"name": "2x2 Collage", "parameters": []},
        },
    },
    "lab5": {
        "title": "Drawing & Text",
        "operations": {
            "add_text": {"name": "Add Text", "parameters": [
                {"id": "text", "label": "Text", "type": "text", "default": "Text"},
                {"id": "x", "label": "X position", "type": "number", "default": 10, "min": 0, "max": 100000, "step": 1},
                {"id": "y", "label": "Y position", "type": "number", "default": 10, "min": 0, "max": 100000, "step": 1},
                {"id": "font_size", "label": "Font size", "type": "number", "default": 48, "min": 6, "max": 500, "step": 1}
            ]},
            "draw_black": {"name": "Draw Black Rectangle", "parameters": [
                {"id": "left", "label": "Left", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "top", "label": "Top", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "right", "label": "Right", "type": "number", "default": 10, "min": 1, "max": 100000, "step": 1},
                {"id": "bottom", "label": "Bottom", "type": "number", "default": 10, "min": 1, "max": 100000, "step": 1}
            ]},
        },
    },
    "lab6": {
        "title": "Noise & Enhancement",
        "operations": {
            "salt_pepper": {"name": "Salt & Pepper Noise", "parameters": [
                {"id": "amount", "label": "Amount threshold", "type": "number", "default": 10, "min": 1, "max": 255, "step": 1}
            ]},
            "auto_enhance": {"name": "Auto Enhance", "parameters": []},
        },
    },
    "lab7": {
        "title": "Object Removal",
        "operations": {
            "inpaint": {"name": "Inpaint Region", "parameters": [
                {"id": "left", "label": "Region left", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "top", "label": "Region top", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "right", "label": "Region right", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "bottom", "label": "Region bottom", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "radius", "label": "Inpaint radius", "type": "number", "default": 3, "min": 1, "max": 100, "step": 1},
                {"id": "method", "label": "Inpaint method", "type": "select", "default": "telea", "options": ["telea", "ns"]}
            ]},
        },
    },
}

def _odd_kernel(value, minimum=1):
    value = max(minimum, int(value))
    if value % 2 == 0:
        value += 1
    return value

def _process_image(image, operation_id, params):
    cv = pil_to_cv(image)
    result = image.copy()

    if operation_id == "grayscale":
        result = ImageOps.grayscale(image).convert("RGB")
    elif operation_id == "invert":
        result = ImageOps.invert(image.convert("RGB"))
    elif operation_id == "sepia":
        arr = np.array(image.convert("RGB"), dtype=np.float64)
        tr = arr[:,:,0] * 0.393 + arr[:,:,1] * 0.769 + arr[:,:,2] * 0.189
        tg = arr[:,:,0] * 0.349 + arr[:,:,1] * 0.686 + arr[:,:,2] * 0.168
        tb = arr[:,:,0] * 0.272 + arr[:,:,1] * 0.534 + arr[:,:,2] * 0.131
        result = Image.fromarray(np.clip(np.stack([tr,tg,tb], axis=2), 0, 255).astype(np.uint8))
    elif operation_id in ("brightness", "contrast", "saturation"):
        factory = {"brightness": ImageEnhance.Brightness, "contrast": ImageEnhance.Contrast, "saturation": ImageEnhance.Color}[operation_id]
        result = factory(image).enhance(float(params.get("factor", 1.0)))
    elif operation_id == "gamma":
        gamma = float(params.get("gamma", 1.0))
        if gamma <= 0:
            raise HTTPException(status_code=400, detail="Gamma must be greater than zero")
        lut = [pow(i / 255.0, 1.0 / gamma) * 255 for i in range(256)]
        result = image.point(lut * 3)
    elif operation_id == "clahe":
        lab = cv2.cvtColor(cv, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=float(params.get("clip_limit", 2.0)), tileGridSize=(int(params.get("tile_size", 8)), int(params.get("tile_size", 8))))
        out = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
        result = cv_to_pil(out)
    elif operation_id == "histogram_equalization":
        yuv = cv2.cvtColor(cv, cv2.COLOR_BGR2YUV)
        yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
        result = cv_to_pil(cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR))
    elif operation_id == "sharpen":
        result = image.filter(ImageFilter.SHARPEN)
    elif operation_id == "unsharp":
        result = image.filter(ImageFilter.UnsharpMask(radius=float(params.get("radius", 2)), percent=int(params.get("percent", 150)), threshold=int(params.get("threshold", 3))))
    elif operation_id == "gaussian":
        result = image.filter(ImageFilter.GaussianBlur(radius=float(params.get("radius", 2))))
    elif operation_id == "median":
        result = image.filter(ImageFilter.MedianFilter(size=_odd_kernel(params.get("size", 3), 3)))
    elif operation_id == "bilateral":
        out = cv2.bilateralFilter(cv, d=int(params.get("diameter", 9)), sigmaColor=float(params.get("sigma_color", 75)), sigmaSpace=float(params.get("sigma_space", 75)))
        result = cv_to_pil(out)
    elif operation_id == "denoise":
        out = cv2.fastNlMeansDenoisingColored(cv, None, h=float(params.get("h", 10)), hColor=float(params.get("h_color", 10)), templateWindowSize=7, searchWindowSize=21)
        result = cv_to_pil(out)
    elif operation_id == "smoothing":
        k = _odd_kernel(params.get("kernel_size", 5), 1)
        out = cv2.filter2D(cv, -1, np.ones((k,k), np.float32) / (k*k))
        result = cv_to_pil(out)
    elif operation_id == "emboss":
        result = image.filter(ImageFilter.EMBOSS)
    elif operation_id == "canny":
        gray = cv2.cvtColor(cv, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, int(params.get("threshold1", 100)), int(params.get("threshold2", 200)))
        result = cv_to_pil(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))
    elif operation_id == "sobel":
        gray = cv2.cvtColor(cv, cv2.COLOR_BGR2GRAY)
        k = _odd_kernel(params.get("kernel_size", 3), 1)
        sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
        sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
        out = np.uint8(np.clip(np.sqrt(sx**2 + sy**2), 0, 255))
        result = cv_to_pil(cv2.cvtColor(out, cv2.COLOR_GRAY2BGR))
    elif operation_id in ("lowpass", "highpass"):
        k = _odd_kernel(params.get("kernel_size", 9), 3)
        sigma = float(params.get("sigma", 3))
        low = cv2.GaussianBlur(cv, (k,k), sigma)
        if operation_id == "lowpass":
            out = low
        else:
            gray = cv2.cvtColor(cv, cv2.COLOR_BGR2GRAY)
            low_gray = cv2.GaussianBlur(gray, (k,k), sigma)
            out = cv2.cvtColor(cv2.subtract(gray, low_gray), cv2.COLOR_GRAY2BGR)
        result = cv_to_pil(out)
    elif operation_id == "rotate":
        degrees = float(params.get("degrees", 90))
        result = image.rotate(-degrees, expand=True)
    elif operation_id == "crop":
        w, h = image.size
        left = max(0, int(params.get("left", 0)))
        top = max(0, int(params.get("top", 0)))
        right = int(params.get("right", w))
        bottom = int(params.get("bottom", h))
        if right == 0: right = w
        if bottom == 0: bottom = h
        if right <= left or bottom <= top or right > w or bottom > h:
            raise HTTPException(status_code=400, detail="Invalid crop bounds")
        result = image.crop((left, top, right, bottom))
    elif operation_id == "collage":
        w,h = image.size
        new = Image.new("RGB", (w*2,h*2))
        new.paste(image, (0,0))
        new.paste(image.rotate(90), (w,0))
        new.paste(image.rotate(180), (0,h))
        new.paste(image.rotate(270), (w,h))
        result = new
    elif operation_id == "add_text":
        text = str(params.get("text", "Text"))
        d = ImageDraw.Draw(result)
        size = int(params.get("font_size", 48))
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except Exception:
            font = ImageFont.load_default()
        d.text((int(params.get("x", 10)), int(params.get("y", 10))), text, fill=(255,200,0), font=font)
    elif operation_id == "draw_black":
        d = ImageDraw.Draw(result)
        box = (int(params.get("left",0)), int(params.get("top",0)), int(params.get("right",10)), int(params.get("bottom",10)))
        d.rectangle(box, fill=(0,0,0))
    elif operation_id == "salt_pepper":
        noise = cv.copy()
        amount = int(params.get("amount", 10))
        salt = np.random.randint(0,255,cv.shape[:2])
        pepper = np.random.randint(0,255,cv.shape[:2])
        noise[salt < amount] = [255,255,255]
        noise[pepper < amount] = [0,0,0]
        result = cv_to_pil(noise)
    elif operation_id == "auto_enhance":
        denoised = cv2.fastNlMeansDenoisingColored(cv, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21)
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l,a,b = cv2.split(lab)
        cl = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(l)
        enhanced = cv2.cvtColor(cv2.merge((cl,a,b)), cv2.COLOR_LAB2BGR)
        result = cv_to_pil(enhanced).filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    elif operation_id == "inpaint":
        w,h = image.size
        left = max(0,int(params.get("left",0)))
        top = max(0,int(params.get("top",0)))
        right = int(params.get("right",w))
        bottom = int(params.get("bottom",h))
        if right == 0: right = w
        if bottom == 0: bottom = h
        if right <= left or bottom <= top or right > w or bottom > h:
            raise HTTPException(status_code=400, detail="Invalid inpaint region")
        mask = np.zeros((h,w),dtype=np.uint8)
        mask[top:bottom,left:right] = 255
        method = cv2.INPAINT_TELEA if params.get("method","telea") == "telea" else cv2.INPAINT_NS
        radius = max(1,int(params.get("radius",3)))
        result = cv_to_pil(cv2.inpaint(cv,mask,radius,method))
    elif operation_id == "metrics":
        arr = np.array(image.convert("RGB"), dtype=np.float64)
        original, _ = _get_image(getattr(_process_image, "_source_id", ""))
        raise HTTPException(status_code=400, detail="Metrics require an original and processed image")
    else:
        raise HTTPException(status_code=400, detail=f"Unknown operation: {operation_id}")
    return result

@_web_app.get("/api/labs")
async def api_labs():
    return {"labs": LABS}

@_web_app.get("/api/health")
async def api_health():
    return {"status": "ok"}

@_web_app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)):
    data = await file.read()
    image = _decode_upload(data)
    image_id = _store_image(image, file.filename or "image.png")
    arr = np.array(image)
    return {
        "image_id": image_id,
        "filename": file.filename or "image.png",
        "rows": image.height,
        "columns": image.width,
        "channels": 1 if arr.ndim == 2 else arr.shape[2],
        "dtype": str(arr.dtype),
        "total_pixels": image.width * image.height,
        "content_type": file.content_type,
    }

@_web_app.get("/api/image/{image_id}")
async def api_image_info(image_id: str):
    image, filename = _get_image(image_id)
    arr = np.array(image)
    return {
        "image_id": image_id,
        "filename": filename,
        "rows": image.height,
        "columns": image.width,
        "channels": 1 if arr.ndim == 2 else arr.shape[2],
        "dtype": str(arr.dtype),
        "total_pixels": image.width * image.height,
    }

@_web_app.post("/api/process/{lab_id}/{operation_id}")
async def api_process(lab_id: str, operation_id: str, image_id: str = Form(...), params: str = Form("{}")):
    import json
    if lab_id not in LABS or operation_id not in LABS[lab_id]["operations"]:
        raise HTTPException(status_code=404, detail="Unknown lab or operation")
    try:
        parsed_params = json.loads(params)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON parameters")
    image, filename = _get_image(image_id)
    if operation_id == "metrics":
        o = np.array(image, dtype=np.float64)
        value = psnr(o,o)
        rm = rmse(o,o)
        metadata = {"metrics": {"psnr": value, "rmse": rm}}
        png = _encode_image(image)
        return Response(
            content=png,
            media_type="image/png",
            headers={"X-Metadata": json.dumps(metadata), "X-Image-ID": image_id},
        )
    result = _process_image(image, operation_id, parsed_params)
    new_id = _store_image(result, filename)
    png = _encode_image(result)
    metadata = {"operation": operation_id, "lab": lab_id, "parameters": parsed_params}
    return Response(
        content=png,
        media_type="image/png",
        headers={"X-Metadata": json.dumps(metadata), "X-Image-ID": new_id},
    )

_project_root = Path(__file__).resolve().parent.parent
_frontend_dir = _project_root / "frontend"
if _frontend_dir.exists():
    _web_app.mount("/", StaticFiles(directory=str(_frontend_dir), html=True), name="frontend")

app = _web_app

if __name__ == '__main__':
    if os.environ.get("IMAGE_TOOLBOX_WEB", "0").lower() in ("1","true","yes"):
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT","8000")))
    else:
        PhotoEditorApp().mainloop()