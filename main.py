import pygame
import sys
import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import random
import time
from enum import Enum
from tkinter import filedialog
import tkinter as tk
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any
import json
import os

# Configuration
DEFAULT_CONFIG = {
    "model_path": "yolov8x.pt",
    "pose_model_path": "yolov8x-pose.pt",
    "helmet_confidence": 0.7,
    "lane_departure_threshold": 50,
    "min_stop_line_distance": 100,
    "ui_theme": "light",
    "default_green_duration": 10,
    "default_yellow_duration": 3,
    "simulation_speed": 1.0,
    "show_detections": True,
    "window_width": 1440,
    "window_height": 960,
    "ui_scale": 1.0
}

# Color schemes
THEMES = {
    "light": {
        "background": (245, 245, 250),
        "primary": (70, 130, 180),
        "secondary": (255, 165, 0),
        "text": (60, 60, 70),
        "panel": (255, 255, 255),
        "road": (100, 100, 100),
        "intersection": (50, 50, 50),
        "white": (255, 255, 255),
        "success": (50, 200, 100),
        "warning": (255, 200, 50),
        "danger": (220, 60, 60)
    },
    "dark": {
        "background": (25, 25, 30),
        "primary": (100, 150, 200),
        "secondary": (255, 185, 60),
        "text": (220, 220, 230),
        "panel": (40, 40, 45),
        "road": (60, 60, 70),
        "intersection": (30, 30, 35),
        "white": (255, 255, 255),
        "success": (60, 180, 80),
        "warning": (220, 170, 40),
        "danger": (200, 50, 50)
    },
    "blue": {
        "background": (230, 240, 255),
        "primary": (0, 100, 200),
        "secondary": (255, 150, 50),
        "text": (20, 40, 80),
        "panel": (240, 245, 255),
        "road": (80, 100, 120),
        "intersection": (40, 60, 80),
        "white": (255, 255, 255),
        "success": (40, 180, 90),
        "warning": (240, 160, 30),
        "danger": (210, 50, 60)
    }
}

class Colors:
    @staticmethod
    def get_theme(theme_name):
        return THEMES.get(theme_name, THEMES["light"])
    
    BLACK = (0, 0, 0)
    WHITE = (255, 255, 255)
    GRAY = (100, 100, 100)
    DARK_GRAY = (50, 50, 50)
    RED = (255, 0, 0)
    YELLOW = (255, 255, 0)
    GREEN = (0, 255, 0)
    BLUE = (0, 0, 255)
    LIGHT_BLUE = (173, 216, 230)
    PURPLE = (128, 0, 128)
    ORANGE = (255, 165, 0)
    DARK_GREEN = (0, 100, 0)
    LIGHT_GRAY = (200, 200, 200)

class Direction(Enum):
    NORTH = 1
    SOUTH = 2
    EAST = 3
    WEST = 4

class TrafficLightState(Enum):
    RED = 1
    YELLOW = 2
    GREEN = 3

class InputSource(Enum):
    RANDOM = 1
    LIVE_CAMERA = 2
    VIDEO = 3

@dataclass
class RoadConfig:
    input_source: InputSource
    video_path: Optional[str] = None
    cap: Optional[cv2.VideoCapture] = None
    vehicle_count: int = 0
    paused: bool = False
    last_detection_time: float = 0
    detection_fps: float = 0
    processing_time: float = 0
    show_video: bool = True

class Button:
    def __init__(self, x, y, width, height, text, 
                 color=None, hover_color=None, text_color=None,
                 border_radius=8, font_size=18, icon=None, 
                 theme="light", tooltip="", padding=10):
        self.rect = pygame.Rect(x, y, width, height)
        self.text = text
        self.theme = theme
        self.colors = Colors.get_theme(theme)
        self.padding = padding
        
        self.color = color or self.colors["primary"]
        self.hover_color = hover_color or self._adjust_color(self.color, 1.2)
        self.text_color = text_color or self.colors["text"]
        self.border_radius = border_radius
        self.font = pygame.font.SysFont('Segoe UI', font_size)
        self.is_hovered = False
        self.clicked = False
        self.icon = icon
        self.tooltip = tooltip
        self.show_tooltip = False
        self.tooltip_delay = 0
    
    def _adjust_color(self, color, factor):
        return tuple(min(255, max(0, int(c * factor))) for c in color)

    def draw(self, surface):
        # Draw button with shadow effect
        shadow_rect = self.rect.move(2, 2)
        pygame.draw.rect(surface, (*self.colors["text"][:3], 30), shadow_rect, 
                        border_radius=self.border_radius)
        
        color = self.hover_color if self.is_hovered else self.color
        pygame.draw.rect(surface, color, self.rect, border_radius=self.border_radius)
        pygame.draw.rect(surface, self._adjust_color(color, 0.8), self.rect, 
                         border_radius=self.border_radius, width=2)
        
        # Draw icon if available
        content_x = self.rect.x + self.padding
        if self.icon:
            icon_rect = self.icon.get_rect(midleft=(content_x, self.rect.centery))
            surface.blit(self.icon, icon_rect)
            content_x += icon_rect.width + 5
        
        # Draw text with proper padding
        text_surf = self.font.render(self.text, True, self.text_color)
        text_rect = text_surf.get_rect(midleft=(content_x, self.rect.centery))
        surface.blit(text_surf, text_rect)
        
        # Draw tooltip if needed
        if self.show_tooltip and self.tooltip:
            self._draw_tooltip(surface)
    
    def _draw_tooltip(self, surface):
        tooltip_font = pygame.font.SysFont('Segoe UI', 14)
        padding = 5
        text_surf = tooltip_font.render(self.tooltip, True, self.colors["text"])
        bg_rect = text_surf.get_rect(
            topleft=(self.rect.left, self.rect.bottom + 5),
            width=text_surf.get_width() + padding * 2,
            height=text_surf.get_height() + padding * 2
        )
        
        pygame.draw.rect(surface, self.colors["panel"], bg_rect, border_radius=4)
        pygame.draw.rect(surface, self.colors["primary"], bg_rect, 1, border_radius=4)
        surface.blit(text_surf, (bg_rect.x + padding, bg_rect.y + padding))
    
    def check_hover(self, pos, current_time):
        was_hovered = self.is_hovered
        self.is_hovered = self.rect.collidepoint(pos)
        
        if self.is_hovered and not was_hovered:
            self.tooltip_delay = current_time + 1000  # 1 second delay
            self.show_tooltip = False
        elif not self.is_hovered:
            self.show_tooltip = False
        
        return self.is_hovered
    
    def update_tooltip(self, current_time):
        if self.is_hovered and current_time >= self.tooltip_delay and not self.show_tooltip:
            self.show_tooltip = True
    
    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.is_hovered:
            self.clicked = True
            return True
        return False

class ToggleButton(Button):
    def __init__(self, x, y, width, height, text, on_text, off_text, 
                 on_color=None, off_color=None, initial_state=False, **kwargs):
        super().__init__(x, y, width, height, text, **kwargs)
        self.on_text = on_text
        self.off_text = off_text
        self.on_color = on_color or self._adjust_color(self.colors["primary"], 1.2)
        self.off_color = off_color or self._adjust_color(self.colors["primary"], 0.8)
        self.state = initial_state
        self.update_text()
    
    def update_text(self):
        self.text = self.on_text if self.state else self.off_text
        self.color = self.on_color if self.state else self.off_color
    
    def handle_event(self, event):
        if super().handle_event(event):
            self.state = not self.state
            self.update_text()
            return True
        return False

class Slider:
    def __init__(self, x, y, width, height, min_val, max_val, initial_val, 
                 color=None, handle_color=None, theme="light", label="", step=1):
        self.rect = pygame.Rect(x, y, width, height)
        self.min_val = min_val
        self.max_val = max_val
        self.value = initial_val
        self.theme = theme
        self.colors = Colors.get_theme(theme)
        self.color = color or self.colors["primary"]
        self.handle_color = handle_color or self.colors["secondary"]
        self.label = label
        self.step = step
        self.dragging = False
        self.font = pygame.font.SysFont('Segoe UI', 16)
        
        # Calculate handle position
        self.handle_radius = height * 1.5
        self.handle_x = self._value_to_pos(initial_val)
    
    def _value_to_pos(self, value):
        normalized = (value - self.min_val) / (self.max_val - self.min_val)
        return self.rect.x + normalized * self.rect.width
    
    def _pos_to_value(self, pos):
        pos = max(self.rect.left, min(self.rect.right, pos))
        normalized = (pos - self.rect.x) / self.rect.width
        value = self.min_val + normalized * (self.max_val - self.min_val)
        return round(value / self.step) * self.step
    
    def draw(self, surface):
        # Draw label
        if self.label:
            label_surf = self.font.render(self.label, True, self.colors["text"])
            surface.blit(label_surf, (self.rect.x, self.rect.y - 20))
        
        # Draw track with shadow
        pygame.draw.rect(surface, (*self.colors["text"][:3], 20), 
                         (self.rect.x + 1, self.rect.centery - 2 + 1, 
                          self.rect.width, 4), border_radius=2)
        
        # Draw track
        pygame.draw.rect(surface, self._adjust_color(self.color, 0.7), 
                         (self.rect.x, self.rect.centery - 2, 
                          self.rect.width, 4), border_radius=2)
        
        # Draw filled portion
        fill_width = self.handle_x - self.rect.x
        if fill_width > 0:
            pygame.draw.rect(surface, self.color, 
                            (self.rect.x, self.rect.centery - 2, 
                             fill_width, 4), border_radius=2)
        
        # Draw handle with shadow
        pygame.draw.circle(surface, (*self.colors["text"][:3], 30), 
                          (int(self.handle_x) + 1, self.rect.centery + 1), 
                          self.handle_radius)
        
        # Draw handle
        pygame.draw.circle(surface, self.handle_color, 
                          (int(self.handle_x), self.rect.centery), 
                          self.handle_radius)
        pygame.draw.circle(surface, self._adjust_color(self.handle_color, 0.8), 
                          (int(self.handle_x), self.rect.centery), 
                          self.handle_radius, 2)
        
        # Draw value
        value_surf = self.font.render(f"{self.value:.1f}", True, self.colors["text"])
        value_rect = value_surf.get_rect(midtop=(self.handle_x, self.rect.bottom + 5))
        surface.blit(value_surf, value_rect)
    
    def handle_event(self, event):
        mouse_pos = pygame.mouse.get_pos()
        handle_rect = pygame.Rect(
            self.handle_x - self.handle_radius,
            self.rect.centery - self.handle_radius,
            self.handle_radius * 2,
            self.handle_radius * 2
        )
        
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if handle_rect.collidepoint(mouse_pos) or self.rect.collidepoint(mouse_pos):
                self.dragging = True
                return True
        
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.handle_x = mouse_pos[0]
            self.value = self._pos_to_value(self.handle_x)
            self.handle_x = self._value_to_pos(self.value)  # Snap to step
            return True
        
        return False

class Dropdown:
    def __init__(self, x, y, width, height, options, selected_index=0, 
                 color=None, hover_color=None, text_color=None, theme="light"):
        self.rect = pygame.Rect(x, y, width, height)
        self.options = options
        self.selected_index = selected_index
        self.theme = theme
        self.colors = Colors.get_theme(theme)
        self.color = color or self.colors["primary"]
        self.hover_color = hover_color or self._adjust_color(self.color, 1.2)
        self.text_color = text_color or self.colors["text"]
        self.font = pygame.font.SysFont('Segoe UI', 16)
        self.is_open = False
        self.is_hovered = False
        self.option_rects = []
        
        # Create option rects
        for i in range(len(options)):
            self.option_rects.append(pygame.Rect(
                x, y + height * (i + 1), width, height
            ))
    
    def _adjust_color(self, color, factor):
        return tuple(min(255, max(0, int(c * factor))) for c in color)
    
    def draw(self, surface):
        # Draw main button with shadow
        if self.is_open:
            shadow_rect = pygame.Rect(
                self.rect.x, self.rect.y,
                self.rect.width, self.rect.height * (len(self.options) + 1)
            )
            pygame.draw.rect(surface, (*self.colors["text"][:3], 20), shadow_rect, border_radius=5)
        
        color = self.hover_color if (self.is_hovered or self.is_open) else self.color
        pygame.draw.rect(surface, color, self.rect, border_radius=5)
        pygame.draw.rect(surface, self._adjust_color(color, 0.8), self.rect, 2, border_radius=5)
        
        # Draw text
        text_surf = self.font.render(self.options[self.selected_index], True, self.text_color)
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)
        
        # Draw arrow
        arrow_size = 6
        arrow_y = self.rect.centery + (arrow_size if self.is_open else -arrow_size)
        pygame.draw.polygon(surface, self.text_color, [
            (self.rect.right - 20, arrow_y),
            (self.rect.right - 20 - arrow_size, arrow_y + (-arrow_size if self.is_open else arrow_size)),
            (self.rect.right - 20 + arrow_size, arrow_y + (-arrow_size if self.is_open else arrow_size))
        ])
        
        # Draw options if open
        if self.is_open:
            for i, rect in enumerate(self.option_rects):
                is_selected = i == self.selected_index
                is_hovered = rect.collidepoint(pygame.mouse.get_pos())
                
                color = self._adjust_color(self.color, 1.1) if is_hovered or is_selected else self.color
                pygame.draw.rect(surface, color, rect, border_radius=5 if i == len(self.options)-1 else 0)
                pygame.draw.rect(surface, self._adjust_color(color, 0.8), rect, 2, 
                                border_radius=5 if i == len(self.options)-1 else 0)
                
                text_surf = self.font.render(self.options[i], True, self.text_color)
                text_rect = text_surf.get_rect(center=rect.center)
                surface.blit(text_surf, text_rect)
    
    def handle_event(self, event):
        mouse_pos = pygame.mouse.get_pos()
        self.is_hovered = self.rect.collidepoint(mouse_pos)
        
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.is_open:
                # Check if an option was clicked
                for i, rect in enumerate(self.option_rects):
                    if rect.collidepoint(mouse_pos):
                        self.selected_index = i
                        self.is_open = False
                        return True
                
                # Close if clicked outside
                if not self.rect.collidepoint(mouse_pos):
                    self.is_open = False
            
            elif self.is_hovered:
                self.is_open = True
            
            return True
        
        return False

class TrafficSimulator:
    def __init__(self):
        pygame.init()
        self.load_config()
        
        # Initialize display
        self.screen_width = self.config["window_width"]
        self.screen_height = self.config["window_height"]
        self.screen = pygame.display.set_mode((self.screen_width, self.screen_height), pygame.RESIZABLE)
        pygame.display.set_caption("AI Traffic Management Simulator")
        
        # UI Setup
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Segoe UI', 16)
        self.large_font = pygame.font.SysFont('Segoe UI', 24)
        self.title_font = pygame.font.SysFont('Segoe UI', 32, bold=True)
        self.colors = Colors.get_theme(self.config["ui_theme"])
        
        # Load icons before setting up UI
        self.load_icons()
        
        # Traffic light states
        self.light_states = {
            Direction.NORTH: TrafficLightState.RED,
            Direction.SOUTH: TrafficLightState.RED,
            Direction.EAST: TrafficLightState.RED,
            Direction.WEST: TrafficLightState.RED
        }
        
        # Road configurations
        self.road_configs = {
            Direction.NORTH: RoadConfig(input_source=InputSource.RANDOM),
            Direction.SOUTH: RoadConfig(input_source=InputSource.RANDOM),
            Direction.EAST: RoadConfig(input_source=InputSource.RANDOM),
            Direction.WEST: RoadConfig(input_source=InputSource.RANDOM)
        }
        
        # Vehicle detection model
        try:
            self.vehicle_model = YOLO(self.config["model_path"])
            self.pose_model = YOLO(self.config["pose_model_path"])
        except Exception as e:
            print(f"Error loading models: {e}")
            self.vehicle_model = None
            self.pose_model = None
            
        self.track_history = defaultdict(list)
        
        # Vehicle classes
        self.vehicle_classes = [2, 3, 5, 7]  # COCO dataset classes for vehicles
        self.class_names = {2: 'car', 3: 'bike', 5: 'bus', 7: 'truck'}
        
        # Simulation state
        self.running = True
        self.current_green = None
        self.green_duration = self.config["default_green_duration"]
        self.yellow_duration = self.config["default_yellow_duration"]
        self.last_light_change = 0
        self.cycle_count = 0
        self.simulation_speed = self.config["simulation_speed"]
        self.show_detections = self.config["show_detections"]
        self.emergency_mode = False
        self.emergency_timer = 0
        self.emergency_direction = Direction.NORTH
        self.show_settings = False
        
        # Statistics
        self.total_vehicles_processed = 0
        self.avg_processing_time = 0
        self.frame_count = 0
        self.start_time = time.time()
        
        # UI elements - now called after icons are loaded
        self.setup_ui()
    
    def load_config(self):
        """Load configuration from file or use defaults"""
        self.config = DEFAULT_CONFIG.copy()
        try:
            if os.path.exists("config.json"):
                with open("config.json", "r") as f:
                    saved_config = json.load(f)
                    self.config.update(saved_config)
        except Exception as e:
            print(f"Error loading config: {e}")
    
    def save_config(self):
        """Save current configuration to file"""
        try:
            with open("config.json", "w") as f:
                json.dump(self.config, f, indent=2)
        except Exception as e:
            print(f"Error saving config: {e}")
    
    def load_icons(self):
        """Load icons for buttons"""
        self.icons = {
            "random": self._create_icon("R", self.colors["secondary"]),
            "camera": self._create_icon("📷", self.colors["text"]),
            "video": self._create_icon("🎬", self.colors["text"]),
            "pause": self._create_icon("⏸", self.colors["text"]),
            "play": self._create_icon("▶", self.colors["text"]),
            "settings": self._create_icon("⚙", self.colors["text"]),
            "speed_up": self._create_icon("+", self.colors["text"]),
            "speed_down": self._create_icon("-", self.colors["text"]),
            "detections": self._create_icon("👁", self.colors["text"]),
            "emergency": self._create_icon("⚠", Colors.WHITE),
            "save": self._create_icon("💾", self.colors["text"]),
            "theme": self._create_icon("🎨", self.colors["text"]),
            "info": self._create_icon("ℹ", self.colors["text"])
        }
    
    def _create_icon(self, symbol, color):
        """Create a simple text icon"""
        icon_surf = pygame.Surface((24, 24), pygame.SRCALPHA)
        icon_font = pygame.font.SysFont('Segoe UI Emoji', 20)
        icon_text = icon_font.render(symbol, True, color)
        icon_rect = icon_text.get_rect(center=(12, 12))
        icon_surf.blit(icon_text, icon_rect)
        return icon_surf
    
    # Improved UI Layout and Alignment
    def setup_ui(self):
        """Initialize UI elements with better spacing and organization"""
        # Main intersection area (centered with more space)
        self.intersection_rect = pygame.Rect(
            self.screen_width//2 - 250,  # Reduced width to allow more space for side panels
            self.screen_height//2 - 200,  # Reduced height for better proportions
            500, 400
        )
        
        # Road display areas (more balanced spacing)
        road_width = 300
        road_height = 180
        padding = 20
        self.road_rects = {
            Direction.NORTH: pygame.Rect(
                self.screen_width//2 - road_width//2,
                padding,
                road_width, road_height
            ),
            Direction.SOUTH: pygame.Rect(
                self.screen_width//2 - road_width//2,
                self.screen_height - road_height - padding,
                road_width, road_height
            ),
            Direction.EAST: pygame.Rect(
                self.screen_width - road_width - padding,
                self.screen_height//2 - road_height//2,
                road_width, road_height
            ),
            Direction.WEST: pygame.Rect(
                padding,
                self.screen_height//2 - road_height//2,
                road_width, road_height
            )
        }
        
        # Control panels for each direction (better organized)
        control_width = road_width
        control_height = 60
        self.control_rects = {
            Direction.NORTH: pygame.Rect(
                self.screen_width//2 - control_width//2,
                road_height + padding*2,
                control_width, control_height
            ),
            Direction.SOUTH: pygame.Rect(
                self.screen_width//2 - control_width//2,
                self.screen_height - road_height - control_height - padding*2,
                control_width, control_height
            ),
            Direction.EAST: pygame.Rect(
                self.screen_width - road_width - padding,
                self.screen_height//2 + road_height//2 + padding,
                control_width, control_height
            ),
            Direction.WEST: pygame.Rect(
                padding,
                self.screen_height//2 + road_height//2 + padding,
                control_width, control_height
            )
        }
        
        # Traffic light positions (better visibility)
        light_size = 25
        offset = 40  # Increased offset from intersection for better visibility
        self.light_rects = {
            Direction.NORTH: pygame.Rect(
                self.intersection_rect.centerx - light_size//2,
                self.intersection_rect.top - offset,
                light_size, light_size
            ),
            Direction.SOUTH: pygame.Rect(
                self.intersection_rect.centerx - light_size//2,
                self.intersection_rect.bottom + offset - light_size,
                light_size, light_size
            ),
            Direction.EAST: pygame.Rect(
                self.intersection_rect.right + offset - light_size,
                self.intersection_rect.centery - light_size//2,
                light_size, light_size
            ),
            Direction.WEST: pygame.Rect(
                self.intersection_rect.left - offset,
                self.intersection_rect.centery - light_size//2,
                light_size, light_size
            )
        }
        
        # Create buttons for each control panel with better spacing
        self.buttons = {}
        for direction, rect in self.control_rects.items():
            button_width = (rect.width - 30) // 3  # More spacing between buttons
            button_height = rect.height - 20
            
            self.buttons[f"{direction.name}_random"] = Button(
                rect.left + 10, rect.top + 10, button_width, button_height, "Random",
                icon=self.icons["random"],
                color=self.colors["primary"] if self.road_configs[direction].input_source == InputSource.RANDOM else self.colors["panel"],
                theme=self.config["ui_theme"],
                tooltip="Use random vehicle generation",
                padding=10
            )
            
            self.buttons[f"{direction.name}_camera"] = Button(
                rect.left + 15 + button_width, rect.top + 10, button_width, button_height, "Camera",
                icon=self.icons["camera"],
                color=self.colors["primary"] if self.road_configs[direction].input_source == InputSource.LIVE_CAMERA else self.colors["panel"],
                theme=self.config["ui_theme"],
                tooltip="Use live camera input",
                padding=10
            )
            
            self.buttons[f"{direction.name}_video"] = Button(
                rect.left + 20 + 2*button_width, rect.top + 10, button_width, button_height, "Video",
                icon=self.icons["video"],
                color=self.colors["primary"] if self.road_configs[direction].input_source == InputSource.VIDEO else self.colors["panel"],
                theme=self.config["ui_theme"],
                tooltip="Use video file input",
                padding=10
            )
            
            # Pause button positioned above the control panel
            if self.road_configs[direction].input_source == InputSource.VIDEO:
                self.buttons[f"{direction.name}_pause"] = ToggleButton(
                    rect.right - 40, rect.top - 35, 30, 30, "", 
                    on_text="", off_text="",
                    on_color=self.colors["primary"],
                    off_color=self.colors["panel"],
                    initial_state=not self.road_configs[direction].paused,
                    icon=self.icons["play"] if self.road_configs[direction].paused else self.icons["pause"],
                    theme=self.config["ui_theme"],
                    tooltip="Pause/Play video"
                )
        
        # Global control buttons (better organized in a vertical panel)
        control_panel_x = self.screen_width - 80
        control_panel_y = 100
        button_size = 50
        spacing = 10
        
        self.buttons["speed_up"] = Button(
            control_panel_x, control_panel_y, button_size, button_size, "",
            icon=self.icons["speed_up"],
            theme=self.config["ui_theme"],
            tooltip="Increase simulation speed"
        )
        
        self.buttons["speed_down"] = Button(
            control_panel_x, control_panel_y + button_size + spacing, button_size, button_size, "",
            icon=self.icons["speed_down"],
            theme=self.config["ui_theme"],
            tooltip="Decrease simulation speed"
        )
        
        self.buttons["toggle_detections"] = ToggleButton(
            control_panel_x, control_panel_y + 2*(button_size + spacing), button_size, button_size, "",
            on_text="", off_text="",
            on_color=self.colors["primary"],
            off_color=self.colors["panel"],
            initial_state=self.show_detections,
            icon=self.icons["detections"],
            theme=self.config["ui_theme"],
            tooltip="Toggle object detections"
        )
        
        self.buttons["emergency"] = Button(
            control_panel_x, control_panel_y + 3*(button_size + spacing), button_size, button_size, "",
            icon=self.icons["emergency"],
            color=self.colors["danger"] if self.emergency_mode else self.colors["warning"],
            theme=self.config["ui_theme"],
            tooltip="Emergency mode (all directions stop)"
        )
        
        self.buttons["settings"] = Button(
            self.screen_width - 60, 20, 40, 40, "",
            icon=self.icons["settings"],
            theme=self.config["ui_theme"],
            tooltip="Settings menu"
        )
        
        # Statistics display area (better layout on left side)
        self.stats_rect = pygame.Rect(
            20, 
            100,  # Moved up to avoid overlapping with road displays
            300, 
            200
        )
        
        # Info panel (centered at bottom)
        self.info_rect = pygame.Rect(
            self.screen_width//2 - 300,
            self.screen_height - 80,  # Reduced height
            600,
            60
        )
        
        # Settings panel (right side, below controls)
        settings_panel_width = 300
        self.settings_rect = pygame.Rect(
            self.screen_width - settings_panel_width - 10,
            100 + 4*(button_size + spacing) + 20,
            settings_panel_width,
            200
        )
        
        self.settings_buttons = {
            "save_settings": Button(
                self.settings_rect.left + 20, self.settings_rect.top + 150, 120, 40, "Save",
                icon=self.icons["save"],
                theme=self.config["ui_theme"],
                tooltip="Save current settings"
            ),
            "change_theme": Button(
                self.settings_rect.left + 20, self.settings_rect.top + 100, 120, 40, "Theme",
                icon=self.icons["theme"],
                theme=self.config["ui_theme"],
                tooltip="Change UI theme"
            )
        }
        
        self.settings_sliders = {
            "green_duration": Slider(
                self.settings_rect.left + 20, self.settings_rect.top + 30, 260, 20,
                5, 60, self.green_duration,
                theme=self.config["ui_theme"],
                label="Green Light Duration (s)"
            ),
            "yellow_duration": Slider(
                self.settings_rect.left + 20, self.settings_rect.top + 70, 260, 20,
                1, 10, self.yellow_duration,
                theme=self.config["ui_theme"],
                label="Yellow Light Duration (s)"
            )
        }
        
        self.theme_dropdown = Dropdown(
            self.settings_rect.left + 150, self.settings_rect.top + 100, 130, 30,
            list(THEMES.keys()),
            list(THEMES.keys()).index(self.config["ui_theme"]),
            theme=self.config["ui_theme"]
        )

    def draw_road_displays(self):
        """Draw the input displays for each road with improved visuals and spacing"""
        for direction, rect in self.road_rects.items():
            # Draw container with shadow and improved styling
            shadow_rect = rect.move(3, 3)
            pygame.draw.rect(self.screen, (*self.colors["text"][:3], 30), shadow_rect, border_radius=8)
            
            # Panel background with subtle gradient
            s = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
            pygame.draw.rect(s, (*self.colors["panel"][:3], 220), (0, 0, rect.width, rect.height), border_radius=8)
            self.screen.blit(s, rect)
            
            pygame.draw.rect(self.screen, self.colors["primary"], rect, 2, border_radius=8)
            
            # Draw header with improved styling
            # Draw header with improved styling
            header_height = 30
            header_rect = pygame.Rect(rect.x, rect.y, rect.width, header_height)

            # Create a surface with alpha for transparency
            s = pygame.Surface((rect.width, header_height), pygame.SRCALPHA)

            # Get RGB color from the 'primary' color
            primary_color = self.colors["primary"][:3]

            # Draw rounded rectangle for header background
            pygame.draw.rect(
                s,
                primary_color + (255,),  # Add full opacity
                pygame.Rect(0, 0, rect.width, header_height),
                border_top_left_radius=8,
                border_top_right_radius=8
            )

            # Blit the header surface to the screen
            self.screen.blit(s, header_rect)

            
            # Display road name with shadow
            label = self.font.render(f"{direction.name} ROAD", True, Colors.WHITE)
            label_rect = label.get_rect(center=(rect.centerx, rect.top + 15))
            self.screen.blit(label, label_rect)
            
            # Display vehicle count with improved layout
            count_text = self.font.render(f"Vehicles: {self.road_configs[direction].vehicle_count}", True, self.colors["text"])
            count_rect = count_text.get_rect(topleft=(rect.left + 10, rect.top + 35))
            self.screen.blit(count_text, count_rect)
            
            # Display input source with better layout
            source_text = self.font.render(
                f"Source: {self.road_configs[direction].input_source.name.replace('_', ' ')}", 
                True, self.colors["text"]
            )
            source_rect = source_text.get_rect(topleft=(rect.left + 10, rect.top + 55))
            self.screen.blit(source_text, source_rect)
            
            # Display processing time if not random
            if self.road_configs[direction].input_source != InputSource.RANDOM:
                time_text = self.font.render(
                    f"Process: {self.road_configs[direction].processing_time*1000:.1f}ms", 
                    True, self.colors["text"]
                )
                time_rect = time_text.get_rect(topleft=(rect.left + 10, rect.top + 75))
                self.screen.blit(time_text, time_rect)
            
            # Display video frame if available and enabled (with proper scaling)
            if self.road_configs[direction].show_video:
                frame = self.process_road_input(direction)
                if frame is not None:
                    # Maintain aspect ratio
                    frame_ratio = frame.get_width() / frame.get_height()
                    available_width = rect.width - 20
                    available_height = rect.height - 90
                    
                    if available_width / available_height > frame_ratio:
                        new_width = int(available_height * frame_ratio)
                        new_height = available_height
                    else:
                        new_width = available_width
                        new_height = int(available_width / frame_ratio)
                    
                    frame = pygame.transform.scale(frame, (new_width, new_height))
                    frame_x = rect.left + (rect.width - new_width) // 2
                    frame_y = rect.top + 90
                    self.screen.blit(frame, (frame_x, frame_y))
        
    
    def select_video_file(self):
        """Open file dialog to select video file"""
        root = tk.Tk()
        root.withdraw()
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video Files", "*.mp4;*.avi;*.mov;*.mkv;*.flv;*.wmv"), ("All Files", "*.*")]
        )
        return file_path
    
    def change_input_source(self, direction, source):
        """Change the input source for a road"""
        if self.road_configs[direction].cap is not None:
            self.road_configs[direction].cap.release()
        
        self.road_configs[direction].input_source = source
        self.road_configs[direction].video_path = None
        self.road_configs[direction].cap = None
        self.road_configs[direction].paused = False
        
        # Update button colors
        for btn_type in ["random", "camera", "video"]:
            self.buttons[f"{direction.name}_{btn_type}"].color = self.colors["panel"]
        
        if source == InputSource.RANDOM:
            self.buttons[f"{direction.name}_random"].color = self.colors["primary"]
        elif source == InputSource.LIVE_CAMERA:
            self.buttons[f"{direction.name}_camera"].color = self.colors["primary"]
        elif source == InputSource.VIDEO:
            self.buttons[f"{direction.name}_video"].color = self.colors["primary"]
        
        if source == InputSource.VIDEO:
            video_path = self.select_video_file()
            if video_path:
                self.road_configs[direction].video_path = video_path
                self.road_configs[direction].cap = cv2.VideoCapture(video_path)
                # Add pause button if not exists
                if f"{direction.name}_pause" not in self.buttons:
                    self.buttons[f"{direction.name}_pause"] = ToggleButton(
                        self.control_rects[direction].right - 40, 
                        self.control_rects[direction].top - 30, 
                        30, 30, "", "", "",
                        on_color=self.colors["primary"],
                        off_color=self.colors["panel"],
                        initial_state=True,
                        icon=self.icons["pause"],
                        theme=self.config["ui_theme"],
                        tooltip="Pause/Play video"
                    )
            else:
                self.road_configs[direction].input_source = InputSource.RANDOM
                self.buttons[f"{direction.name}_random"].color = self.colors["primary"]
        
        elif source == InputSource.LIVE_CAMERA:
            try:
                self.road_configs[direction].cap = cv2.VideoCapture(0)
                if not self.road_configs[direction].cap.isOpened():
                    raise RuntimeError("Could not open camera")
                # Remove pause button if exists
                if f"{direction.name}_pause" in self.buttons:
                    del self.buttons[f"{direction.name}_pause"]
            except Exception as e:
                print(f"Error opening camera: {e}")
                self.road_configs[direction].input_source = InputSource.RANDOM
                self.buttons[f"{direction.name}_random"].color = self.colors["primary"]
    
    def toggle_pause(self, direction):
        """Toggle pause state for a video source"""
        if self.road_configs[direction].input_source == InputSource.VIDEO:
            self.road_configs[direction].paused = not self.road_configs[direction].paused
            self.buttons[f"{direction.name}_pause"].state = not self.road_configs[direction].paused
            self.buttons[f"{direction.name}_pause"].icon = self.icons["play"] if self.road_configs[direction].paused else self.icons["pause"]
            self.buttons[f"{direction.name}_pause"].update_text()
    
    def process_road_input(self, direction):
        """Process input for a specific road based on its source"""
        config = self.road_configs[direction]
        
        if config.input_source == InputSource.RANDOM:
            # Generate random vehicle count (0-10) with smoother transitions
            current_time = time.time()
            if current_time - config.last_detection_time > 1.0:  # Update every 1 second
                target_count = random.randint(0, 10)
                # Smooth transition to target count
                if config.vehicle_count < target_count:
                    config.vehicle_count += 1
                elif config.vehicle_count > target_count:
                    config.vehicle_count -= 1
                config.last_detection_time = current_time
            return None
        
        elif config.input_source == InputSource.LIVE_CAMERA or config.input_source == InputSource.VIDEO:
            if config.cap is None:
                return None
                
            if config.paused and self.light_states[direction] == TrafficLightState.RED:
                return None
                
            ret, frame = config.cap.read()
            if not ret:
                if config.input_source == InputSource.VIDEO:
                    config.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = config.cap.read()
                    if not ret:
                        return None
                else:
                    return None
            
            # Process frame with YOLO if model is loaded
            if self.vehicle_model is None:
                return None
                
            start_time = time.time()
            try:
                results = self.vehicle_model.track(frame, persist=True, classes=self.vehicle_classes)
                processing_time = time.time() - start_time
                
                # Update statistics
                config.processing_time = processing_time
                config.last_detection_time = time.time()
                self.total_vehicles_processed += len(results[0].boxes) if results[0].boxes.id is not None else 0
                self.frame_count += 1
                
                if results[0].boxes.id is not None:
                    config.vehicle_count = len(results[0].boxes)
                else:
                    config.vehicle_count = 0
                
                # Draw detections if enabled
                if self.show_detections:
                    annotated_frame = results[0].plot()
                    frame = annotated_frame
                else:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            except Exception as e:
                print(f"Error processing frame: {e}")
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                config.vehicle_count = 0
            
            # Convert frame to Pygame surface
            frame = np.rot90(frame)
            frame = pygame.surfarray.make_surface(frame)
            return frame
        
        return None
    
    def change_light(self, direction, state):
        """Change traffic light state for a direction"""
        self.light_states[direction] = state
        self.last_light_change = time.time()
        
        if state == TrafficLightState.GREEN:
            self.current_green = direction
        elif state == TrafficLightState.RED and direction == self.current_green:
            self.current_green = None
    
    def manage_traffic_lights(self):
        """Manage traffic light timing and changes with better coordination"""
        current_time = time.time()
        
        if self.emergency_mode:
            # In emergency mode, all lights turn red except one direction
            if self.current_green is None:
                # Cycle through directions with coordinated timing
                directions = list(Direction)
                next_idx = (directions.index(self.emergency_direction) + 1) % len(directions)
                self.emergency_direction = directions[next_idx]
                
                # Set all lights to red first
                for direction in Direction:
                    self.change_light(direction, TrafficLightState.RED)
                
                # Then set the emergency direction to green
                self.change_light(self.emergency_direction, TrafficLightState.GREEN)
                
                # Set short duration for emergency mode
                self.green_duration = 5
                self.yellow_duration = 1
            return
        
        elapsed = (current_time - self.last_light_change) * self.simulation_speed
        
        if self.current_green is None:
            # Find direction with most vehicles, with some hysteresis to prevent rapid switching
            max_vehicles = 2  # Minimum threshold to switch
            next_green = None
            
            for direction, config in self.road_configs.items():
                if config.vehicle_count > max_vehicles + 1:  # Need at least 2 more than current max
                    max_vehicles = config.vehicle_count
                    next_green = direction
            
            if next_green is not None and max_vehicles > 0:
                # Change to green with coordinated timing
                self.change_light(next_green, TrafficLightState.GREEN)
                self.cycle_count += 1
                # Reset durations to normal
                self.green_duration = self.settings_sliders["green_duration"].value
                self.yellow_duration = self.settings_sliders["yellow_duration"].value
        else:
            if elapsed > self.green_duration and self.light_states[self.current_green] == TrafficLightState.GREEN:
                # Change to yellow with coordinated timing
                self.change_light(self.current_green, TrafficLightState.YELLOW)
            elif elapsed > self.yellow_duration and self.light_states[self.current_green] == TrafficLightState.YELLOW:
                # Change to red with coordinated timing
                self.change_light(self.current_green, TrafficLightState.RED)
                
                # Reset vehicle count for the direction that just had green
                if self.current_green is not None:
                    self.road_configs[self.current_green].vehicle_count = 0
    
    def draw_intersection(self):
        """Draw the intersection and roads with improved visuals and spacing"""
        # Draw background with subtle gradient
        for y in range(0, self.screen_height, 2):
            alpha = 255 - int(50 * (y / self.screen_height))
            pygame.draw.line(
                self.screen, 
                (*self.colors["background"][:3], alpha), 
                (0, y), (self.screen_width, y)
            )
        
        # Draw title with shadow
        title = self.title_font.render("AI Traffic Management Simulator", True, (*self.colors["text"][:3], 180))
        self.screen.blit(title, (self.screen_width//2 - title.get_width()//2 + 2, 12))
        title = self.title_font.render("AI Traffic Management Simulator", True, self.colors["text"])
        self.screen.blit(title, (self.screen_width//2 - title.get_width()//2, 10))
        
        # Draw intersection (center square with shadow)
        shadow_rect = self.intersection_rect.move(3, 3)
        pygame.draw.rect(self.screen, (*self.colors["intersection"][:3], 50), shadow_rect, border_radius=10)
        pygame.draw.rect(self.screen, self.colors["intersection"], self.intersection_rect, border_radius=10)
        pygame.draw.rect(self.screen, self._adjust_color(self.colors["intersection"], 1.2), self.intersection_rect, 2, border_radius=10)
        
        # Draw roads with improved styling
        road_width = 100
        road_length = 300
        
        # North road
        north_rect = pygame.Rect(
            self.intersection_rect.centerx - road_width//2,
            0,
            road_width,
            self.intersection_rect.top
        )
        pygame.draw.rect(self.screen, self.colors["road"], north_rect)
        
        # South road
        south_rect = pygame.Rect(
            self.intersection_rect.centerx - road_width//2,
            self.intersection_rect.bottom,
            road_width,
            self.screen_height - self.intersection_rect.bottom
        )
        pygame.draw.rect(self.screen, self.colors["road"], south_rect)
        
        # East road
        east_rect = pygame.Rect(
            self.intersection_rect.right,
            self.intersection_rect.centery - road_width//2,
            self.screen_width - self.intersection_rect.right,
            road_width
        )
        pygame.draw.rect(self.screen, self.colors["road"], east_rect)
        
        # West road
        west_rect = pygame.Rect(
            0,
            self.intersection_rect.centery - road_width//2,
            self.intersection_rect.left,
            road_width
        )
        pygame.draw.rect(self.screen, self.colors["road"], west_rect)
        
        # Draw lane markings with better spacing
        lane_width = 3
        lane_spacing = 40
        
        # Horizontal lanes
        for y in range(
            self.intersection_rect.centery - road_width//2 + lane_spacing,
            self.intersection_rect.centery + road_width//2,
            lane_spacing
        ):
            pygame.draw.line(
                self.screen, self.colors["white"], 
                (self.intersection_rect.left - 10, y),
                (self.intersection_rect.right + 10, y),
                lane_width
            )
        
        # Vertical lanes
        for x in range(
            self.intersection_rect.centerx - road_width//2 + lane_spacing,
            self.intersection_rect.centerx + road_width//2,
            lane_spacing
        ):
            pygame.draw.line(
                self.screen, self.colors["white"], 
                (x, self.intersection_rect.top - 10),
                (x, self.intersection_rect.bottom + 10),
                lane_width
            )
    
    def _adjust_color(self, color, factor):
        """Helper to adjust color brightness"""
        return tuple(min(255, max(0, int(c * factor))) for c in color)
    
    def draw_traffic_lights(self):
        """Draw traffic lights for each direction with improved visuals"""
        for direction, rect in self.light_rects.items():
            # Draw light pole with shadow
            if direction in [Direction.NORTH, Direction.SOUTH]:
                pole_length = 50
                pygame.draw.line(
                    self.screen, (*self.colors["intersection"][:3], 50),
                    (rect.centerx + 1, rect.centery + 1),
                    (rect.centerx + 1, rect.centery + pole_length + 1),
                    6
                )
                pygame.draw.line(
                    self.screen, self._adjust_color(self.colors["intersection"], 1.2),
                    (rect.centerx, rect.centery),
                    (rect.centerx, rect.centery + pole_length),
                    6
                )
            else:
                pole_length = 50
                pygame.draw.line(
                    self.screen, (*self.colors["intersection"][:3], 50),
                    (rect.centerx + 1, rect.centery + 1),
                    (rect.centerx + pole_length + 1, rect.centery + 1),
                    6
                )
                pygame.draw.line(
                    self.screen, self._adjust_color(self.colors["intersection"], 1.2),
                    (rect.centerx, rect.centery),
                    (rect.centerx + pole_length, rect.centery),
                    6
                )
            
            # Draw light housing with shadow
            shadow_rect = rect.move(2, 2)
            pygame.draw.rect(self.screen, (*Colors.BLACK[:3], 50), shadow_rect.inflate(8, 8), border_radius=5)
            pygame.draw.rect(self.screen, Colors.BLACK, rect.inflate(8, 8), border_radius=5)
            
            # Draw active light with glow effect
            active_color = {
                TrafficLightState.RED: self.colors["danger"],
                TrafficLightState.YELLOW: self.colors["warning"],
                TrafficLightState.GREEN: self.colors["success"]
            }[self.light_states[direction]]
            
            # Glow effect
            for i in range(3, 0, -1):
                glow_rect = rect.inflate(i*4, i*4)
                pygame.draw.ellipse(
                    self.screen, 
                    (*active_color[:3], 30//i),
                    glow_rect
                )
            
            pygame.draw.ellipse(self.screen, active_color, rect)
            pygame.draw.ellipse(self.screen, Colors.BLACK, rect, 2)
            
            # Draw inactive lights with dimmed colors
            for state in TrafficLightState:
                if state != self.light_states[direction]:
                    inactive_color = {
                        TrafficLightState.RED: (*self.colors["danger"][:3], 60),
                        TrafficLightState.YELLOW: (*self.colors["warning"][:3], 60),
                        TrafficLightState.GREEN: (*self.colors["success"][:3], 60)
                    }[state]
                    
                    # Create a surface with per-pixel alpha
                    s = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
                    pygame.draw.ellipse(s, inactive_color, (0, 0, rect.width, rect.height))
                    self.screen.blit(s, (rect.x, rect.y))
    
    def draw_road_displays(self):
        """Draw the input displays for each road with improved visuals and spacing"""
        for direction, rect in self.road_rects.items():
            # Draw container with shadow and improved styling
            shadow_rect = rect.move(3, 3)
            pygame.draw.rect(self.screen, (*self.colors["text"][:3], 30), shadow_rect, border_radius=12)
            
            # Panel background with subtle gradient
            s = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
            for y in range(rect.height):
                alpha = 255 - int(100 * (y / rect.height))
                pygame.draw.line(
                    s, (*self.colors["panel"][:3], alpha),
                    (0, y), (rect.width, y)
                )
            self.screen.blit(s, rect)
            
            pygame.draw.rect(self.screen, self.colors["primary"], rect, 2, border_radius=12)
            
            # Draw header with improved styling
            header_rect = pygame.Rect(rect.x, rect.y, rect.width, 40)
            s = pygame.Surface((rect.width, 40), pygame.SRCALPHA)
            for i in range(40):
                alpha = 255 - i * 6
                pygame.draw.line(s, (*self.colors["primary"][:3], alpha), (0, i), (rect.width, i))
            self.screen.blit(s, header_rect)
            
            # Display road name with shadow
            label = self.large_font.render(f"{direction.name} ROAD", True, (*Colors.BLACK[:3], 100))
            label_rect = label.get_rect(center=(rect.centerx + 1, rect.top + 21))
            self.screen.blit(label, label_rect)
            
            label = self.large_font.render(f"{direction.name} ROAD", True, Colors.WHITE)
            label_rect = label.get_rect(center=(rect.centerx, rect.top + 20))
            self.screen.blit(label, label_rect)
            
            # Display vehicle count with improved layout
            count_text = self.font.render(f"Vehicles: {self.road_configs[direction].vehicle_count}", True, self.colors["text"])
            count_rect = count_text.get_rect(topleft=(rect.left + 15, rect.top + 50))
            self.screen.blit(count_text, count_rect)
            
            # Draw vehicle icon with better styling
            vehicle_icon = pygame.Surface((24, 16), pygame.SRCALPHA)
            pygame.draw.rect(vehicle_icon, self.colors["primary"], (0, 3, 24, 10), border_radius=3)
            pygame.draw.rect(vehicle_icon, self._adjust_color(self.colors["primary"], 0.7), (0, 3, 24, 10), 1, border_radius=3)
            self.screen.blit(vehicle_icon, (rect.left + 110, rect.top + 50))
            
            # Display input source with better layout
            source_text = self.font.render(
                f"Source: {self.road_configs[direction].input_source.name.replace('_', ' ')}", 
                True, self.colors["text"]
            )
            source_rect = source_text.get_rect(topleft=(rect.left + 15, rect.top + 75))
            self.screen.blit(source_text, source_rect)
            
            # Display processing time if not random
            if self.road_configs[direction].input_source != InputSource.RANDOM:
                time_text = self.font.render(
                    f"Process: {self.road_configs[direction].processing_time*1000:.1f}ms", 
                    True, self.colors["text"]
                )
                time_rect = time_text.get_rect(topleft=(rect.left + 15, rect.top + 100))
                self.screen.blit(time_text, time_rect)
            
            # Display video frame if available and enabled
            if self.road_configs[direction].show_video:
                frame = self.process_road_input(direction)
                if frame is not None:
                    frame = pygame.transform.scale(frame, (rect.width - 30, rect.height - 130))
                    self.screen.blit(frame, (rect.left + 15, rect.top + 130))
    
    def draw_controls(self):
        """Draw control buttons for each road with better spacing"""
        for button in self.buttons.values():
            button.draw(self.screen)
    
    def draw_settings_panel(self):
        """Draw the settings panel with improved layout"""
        if not self.show_settings:
            return
            
        panel_width = 350
        panel_height = 280
        panel_x = self.screen_width - panel_width - 20
        panel_y = 70
        
        # Draw panel background with shadow and improved styling
        shadow_rect = pygame.Rect(panel_x + 3, panel_y + 3, panel_width, panel_height)
        pygame.draw.rect(self.screen, (*self.colors["text"][:3], 30), shadow_rect, border_radius=12)
        
        # Panel background with gradient
        s = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
        for y in range(panel_height):
            alpha = 255 - int(50 * (y / panel_height))
            pygame.draw.line(s, (*self.colors["panel"][:3], alpha), (0, y), (panel_width, y))
        self.screen.blit(s, (panel_x, panel_y))
        
        pygame.draw.rect(self.screen, self.colors["primary"], (panel_x, panel_y, panel_width, panel_height), 2, border_radius=12)
        
        # Draw header with improved styling
        header_rect = pygame.Rect(panel_x, panel_y, panel_width, 40)
        s = pygame.Surface((panel_width, 40), pygame.SRCALPHA)
        for i in range(40):
            alpha = 255 - i * 6
            pygame.draw.line(s, (*self.colors["primary"][:3], alpha), (0, i), (panel_width, i))
        self.screen.blit(s, header_rect)
        
        header_text = self.large_font.render("SETTINGS", True, Colors.WHITE)
        self.screen.blit(header_text, (panel_x + panel_width//2 - header_text.get_width()//2, panel_y + 10))
        
        # Draw sliders with better spacing
        for i, slider in enumerate(self.settings_sliders.values()):
            slider.rect.y = panel_y + 60 + i * 60
            slider.draw(self.screen)
        
        # Draw buttons with better spacing
        self.settings_buttons["save_settings"].rect.topleft = (panel_x + 20, panel_y + 180)
        self.settings_buttons["change_theme"].rect.topleft = (panel_x + 20, panel_y + 230)
        
        for button in self.settings_buttons.values():
            button.draw(self.screen)
        
        # Draw theme dropdown with better positioning
        self.theme_dropdown.rect.topleft = (panel_x + 150, panel_y + 230)
        self.theme_dropdown.draw(self.screen)
    
    def draw_info_panel(self):
        """Draw information panel with improved visuals and layout"""
        # Draw panel with shadow and improved styling
        shadow_rect = self.info_rect.move(3, 3)
        pygame.draw.rect(self.screen, (*self.colors["text"][:3], 30), shadow_rect, border_radius=12)
        
        # Panel background with gradient
        s = pygame.Surface((self.info_rect.width, self.info_rect.height), pygame.SRCALPHA)
        for y in range(self.info_rect.height):
            alpha = 255 - int(50 * (y / self.info_rect.height))
            pygame.draw.line(s, (*self.colors["panel"][:3], alpha), (0, y), (self.info_rect.width, y))
        self.screen.blit(s, self.info_rect)
        
        pygame.draw.rect(self.screen, self.colors["primary"], self.info_rect, 2, border_radius=12)
        
        # Draw panel header with improved styling
        header_rect = pygame.Rect(self.info_rect.x, self.info_rect.y, self.info_rect.width, 30)
        s = pygame.Surface((self.info_rect.width, 30), pygame.SRCALPHA)
        for i in range(30):
            alpha = 255 - i * 8
            pygame.draw.line(s, (*self.colors["primary"][:3], alpha), (0, i), (self.info_rect.width, i))
        self.screen.blit(s, header_rect)
        
        header_text = self.large_font.render("SIMULATION STATUS", True, Colors.WHITE)
        self.screen.blit(header_text, (self.info_rect.centerx - header_text.get_width()//2, self.info_rect.y + 5))
        
        # Current cycle info
        cycle_text = self.font.render(f"Cycle: {self.cycle_count}", True, self.colors["text"])
        self.screen.blit(cycle_text, (self.info_rect.left + 20, self.info_rect.y + 35))
        
        # Current green light info with better layout
        if self.current_green is not None:
            light_color = {
                TrafficLightState.GREEN: self.colors["success"],
                TrafficLightState.YELLOW: self.colors["warning"]
            }[self.light_states[self.current_green]]
            
            light_text = self.font.render(
                f"Active: {self.current_green.name} ({self.light_states[self.current_green].name})", 
                True, light_color
            )
            self.screen.blit(light_text, (self.info_rect.left + 150, self.info_rect.y + 35))
        
        # Timer info with improved progress bar
        if self.current_green is not None:
            elapsed = (time.time() - self.last_light_change) * self.simulation_speed
            duration = self.green_duration if self.light_states[self.current_green] == TrafficLightState.GREEN else self.yellow_duration
            remaining = max(0, duration - elapsed)
            
            # Draw progress bar with shadow
            progress_width = 200
            progress_rect = pygame.Rect(self.info_rect.left + 400, self.info_rect.y + 35, progress_width, 15)
            pygame.draw.rect(self.screen, (*self.colors["text"][:3], 20), progress_rect.move(1, 1), border_radius=7)
            pygame.draw.rect(self.screen, self.colors["panel"], progress_rect, border_radius=7)
            
            progress = 1 - (remaining / duration)
            fill_width = int(progress * progress_width)
            if fill_width > 0:
                fill_rect = pygame.Rect(progress_rect.x, progress_rect.y, fill_width, progress_rect.height)
                color = {
                    TrafficLightState.GREEN: self.colors["success"],
                    TrafficLightState.YELLOW: self.colors["warning"]
                }[self.light_states[self.current_green]]
                pygame.draw.rect(self.screen, color, fill_rect, border_radius=7)
            
            pygame.draw.rect(self.screen, self.colors["primary"], progress_rect, 1, border_radius=7)
            
            timer_text = self.font.render(f"{remaining:.1f}s / {duration}s", True, self.colors["text"])
            self.screen.blit(timer_text, (progress_rect.right + 10, progress_rect.y - 2))
        
        # Simulation speed with better layout
        speed_text = self.font.render(f"Speed: {self.simulation_speed:.1f}x", True, self.colors["text"])
        self.screen.blit(speed_text, (self.info_rect.left + 20, self.info_rect.y + 55))
        
        # Emergency mode indicator with better styling
        if self.emergency_mode:
            emergency_text = self.font.render("EMERGENCY MODE ACTIVE", True, self.colors["danger"])
            self.screen.blit(emergency_text, (self.info_rect.left + 150, self.info_rect.y + 55))
    
    def draw_stats_panel(self):
        """Draw statistics panel with improved layout and visuals"""
        # Draw panel with shadow and improved styling
        shadow_rect = self.stats_rect.move(3, 3)
        pygame.draw.rect(self.screen, (*self.colors["text"][:3], 30), shadow_rect, border_radius=12)
        
        # Panel background with gradient
        s = pygame.Surface((self.stats_rect.width, self.stats_rect.height), pygame.SRCALPHA)
        for y in range(self.stats_rect.height):
            alpha = 255 - int(50 * (y / self.stats_rect.height))
            pygame.draw.line(s, (*self.colors["panel"][:3], alpha), (0, y), (self.stats_rect.width, y))
        self.screen.blit(s, self.stats_rect)
        
        pygame.draw.rect(self.screen, self.colors["primary"], self.stats_rect, 2, border_radius=12)
        
        # Header with improved styling
        header_rect = pygame.Rect(self.stats_rect.x, self.stats_rect.y, self.stats_rect.width, 30)
        s = pygame.Surface((self.stats_rect.width, 30), pygame.SRCALPHA)
        for i in range(30):
            alpha = 255 - i * 8
            pygame.draw.line(s, (*self.colors["primary"][:3], alpha), (0, i), (self.stats_rect.width, i))
        self.screen.blit(s, header_rect)
        
        header_text = self.large_font.render("System Statistics", True, Colors.WHITE)
        self.screen.blit(header_text, (self.stats_rect.left + 10, self.stats_rect.top + 5))
        
        # Calculate average processing time
        total_processing = sum(config.processing_time for config in self.road_configs.values() 
                             if config.input_source != InputSource.RANDOM)
        active_roads = sum(1 for config in self.road_configs.values() 
                          if config.input_source != InputSource.RANDOM)
        avg_time = (total_processing / active_roads * 1000) if active_roads > 0 else 0
        
        # Stats with better layout
        stats = [
            f"Avg. Processing: {avg_time:.1f} ms",
            f"Total Vehicles: {self.total_vehicles_processed}",
            f"Simulation Speed: {self.simulation_speed:.1f}x",
            f"Running Time: {time.time() - self.start_time:.1f} s",
            f"Detection FPS: {self.frame_count / (time.time() - self.start_time):.1f}" if self.frame_count > 0 else "Detection FPS: 0.0"
        ]
        
        for i, stat in enumerate(stats):
            stat_text = self.font.render(stat, True, self.colors["text"])
            self.screen.blit(stat_text, (self.stats_rect.left + 15, self.stats_rect.top + 40 + i * 25))
    
    def handle_events(self):
        """Handle Pygame events with better organization"""
        current_time = pygame.time.get_ticks()
        mouse_pos = pygame.mouse.get_pos()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            elif event.type == pygame.VIDEORESIZE:
                self.screen_width, self.screen_height = event.size
                self.config["window_width"] = self.screen_width
                self.config["window_height"] = self.screen_height
                self.screen = pygame.display.set_mode((self.screen_width, self.screen_height), pygame.RESIZABLE)
                self.setup_ui()  # Recreate UI elements for new size
            
            # Handle button hover states and tooltips
            button_list = list(self.buttons.items())  # Create a list to avoid modification during iteration
            for name, button in button_list:
                button.check_hover(mouse_pos, current_time)
                button.update_tooltip(current_time)
            
            if event.type == pygame.MOUSEBUTTONDOWN:
                # Check control buttons
                button_list = list(self.buttons.items())  # Create a list to avoid modification during iteration
                for name, button in button_list:
                    if button.handle_event(event):
                        if name.endswith("_random"):
                            direction = Direction[name.split("_")[0]]
                            self.change_input_source(direction, InputSource.RANDOM)
                        elif name.endswith("_camera"):
                            direction = Direction[name.split("_")[0]]
                            self.change_input_source(direction, InputSource.LIVE_CAMERA)
                        elif name.endswith("_video"):
                            direction = Direction[name.split("_")[0]]
                            self.change_input_source(direction, InputSource.VIDEO)
                        elif name.endswith("_pause"):
                            direction = Direction[name.split("_")[0]]
                            self.toggle_pause(direction)
                
                # Check global controls
                if self.buttons["speed_up"].handle_event(event):
                    self.simulation_speed = min(5.0, self.simulation_speed + 0.5)
                
                if self.buttons["speed_down"].handle_event(event):
                    self.simulation_speed = max(0.5, self.simulation_speed - 0.5)
                
                if self.buttons["toggle_detections"].handle_event(event):
                    self.show_detections = self.buttons["toggle_detections"].state
                
                if self.buttons["emergency"].handle_event(event):
                    self.emergency_mode = not self.emergency_mode
                    self.buttons["emergency"].color = self.colors["danger"] if self.emergency_mode else self.colors["warning"]
                    
                    if self.emergency_mode:
                        self.emergency_direction = Direction.NORTH
                        # Set all lights to red
                        for direction in Direction:
                            self.change_light(direction, TrafficLightState.RED)
                
                if self.buttons["settings"].handle_event(event):
                    self.show_settings = not self.show_settings
            
            # Handle settings panel events
            if self.show_settings:
                for slider in self.settings_sliders.values():
                    slider.handle_event(event)
                
                self.theme_dropdown.handle_event(event)
                
                for name, button in self.settings_buttons.items():
                    if button.handle_event(event):
                        if name == "save_settings":
                            self.green_duration = self.settings_sliders["green_duration"].value
                            self.yellow_duration = self.settings_sliders["yellow_duration"].value
                            self.config["ui_theme"] = list(THEMES.keys())[self.theme_dropdown.selected_index]
                            self.colors = Colors.get_theme(self.config["ui_theme"])
                            self.save_config()
                            self.setup_ui()  # Recreate UI with new theme
                        elif name == "change_theme":
                            # Theme change is handled in save
                            pass
    
    def run(self):
        """Main simulation loop with coordinated timing"""
        last_frame_time = time.time()
        
        while self.running:
            current_time = time.time()
            delta_time = current_time - last_frame_time
            last_frame_time = current_time
            
            # Process events
            self.handle_events()
            
            # Update simulation with coordinated timing
            self.manage_traffic_lights()
            
            # Draw everything
            self.screen.fill(self.colors["background"])
            self.draw_intersection()
            self.draw_traffic_lights()
            self.draw_road_displays()
            self.draw_controls()
            self.draw_stats_panel()
            self.draw_info_panel()
            self.draw_settings_panel()
            
            pygame.display.flip()
            
            # Maintain consistent frame rate
            self.clock.tick(60)
        
        # Release all video captures
        for config in self.road_configs.values():
            if config.cap is not None:
                config.cap.release()
        
        pygame.quit()
        sys.exit()

if __name__ == "__main__":
    simulator = TrafficSimulator()
    simulator.run()