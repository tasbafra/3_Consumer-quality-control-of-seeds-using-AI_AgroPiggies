import cv2
import sys
import os
import tempfile
import json
import shutil
from datetime import datetime
from PyQt6.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
                             QWidget, QListWidget, QPushButton, QLabel, QFileDialog,
                             QMessageBox, QListWidgetItem, QSplitter, QDialog,
                             QLineEdit, QDialogButtonBox, QTabWidget, QFormLayout,
                             QTextEdit, QComboBox, QSpinBox, QCheckBox, QGroupBox,
                             QScrollArea, QGridLayout)
from PyQt6.QtCore import Qt, QTimer, QSettings, QPoint, QRect
from PyQt6.QtGui import QDragEnterEvent, QDropEvent, QPixmap, QImage, QPainter, QPen, QColor

from AccountManager import AccountManager
import gradio as gr
import numpy as np
from PIL import *
import torch
import torchvision.models as models

# SAM
from segment_anything import sam_model_registry, SamPredictor, SamAutomaticMaskGenerator

# CLIP (for text-to-region similarity)
from transformers import CLIPProcessor, CLIPModel

# -----------------------------
# Config / Tuning
# -----------------------------
SAM_CHECKPOINT = "sam_vit_b_01ec64.pth"  # Put the file in the same folder
SAM_MODEL_TYPE = "vit_b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PRELOAD_MODELS_AT_STARTUP = True   # Preload models at startup (reduces first-interaction lag)
FAST_MASK_SETTINGS = True        # Faster (coarser) SAM masks

CLIP_BATCH_SIZE = 64
USE_SMALL_CLASSIFIER = True  # faster classifier for name prediction

# -----------------------------
# Utilities
# -----------------------------
def pil_to_np_rgb(img_pil: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img_pil.convert("RGB")), cv2.COLOR_RGB2BGR)

def np_to_pil_rgb(img_np_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img_np_bgr, cv2.COLOR_BGR2RGB))

def overlay_mask_on_image(image_bgr, mask, alpha=0.45):
    """Overlay mask and draw mask contours."""
    color = np.random.randint(0, 256, size=(3,), dtype=np.uint8)
    overlay = image_bgr.copy()
    overlay[mask > 0] = (overlay[mask > 0] * (1 - alpha) + color * alpha).astype(np.uint8)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (255, 255, 255), 2)
    return overlay

def crop_by_mask(image_bgr, mask, pad=6):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x0, x1 = max(xs.min()-pad, 0), min(xs.max()+pad, image_bgr.shape[1]-1)
    y0, y1 = max(ys.min()-pad, 0), min(ys.max()+pad, image_bgr.shape[0]-1)
    return image_bgr[y0:y1+1, x0:x1+1], (x0, y0, x1, y1)

def resize_point_to_model_space(point_xy, orig_w, orig_h, img_w, img_h):
    return np.array(point_xy, dtype=np.float32)

# -----------------------------
# Model loaders (same as earlier optimized version)
# -----------------------------
def load_sam_and_helpers(fast: bool = True):
    assert os.path.exists(SAM_CHECKPOINT), f"SAM checkpoint not found: {SAM_CHECKPOINT}"
    sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
            
    sam.to(device=DEVICE)
    predictor = SamPredictor(sam)
    predictor.set_image(_IMAGE)
    if fast:
        mask_generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=16,
            pred_iou_thresh=0.78,
            stability_score_thresh=0.78,
            crop_n_layers=0,
            crop_n_points_downscale_factor=16,
            min_mask_region_area=800
        )
    else:
        mask_generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=32,
            pred_iou_thresh=0.86,
            stability_score_thresh=0.92,
            crop_n_layers=1,
            crop_n_points_downscale_factor=2,
            min_mask_region_area=200
        )
    return predictor, mask_generator

def load_clip():
    #model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
    #proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    #return model, proc
    return None, None

def load_small_classifier():
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = models.mobilenet_v3_small(weights=weights).to(DEVICE)
    model.eval()
    transforms = weights.transforms()
    return model, transforms

def load_resnet():
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    model = models.resnet50(weights=weights).to(DEVICE)
    model.eval()
    transforms = weights.transforms()
    return model, transforms

def load_imagenet_labels_from_weights(weights):
    return weights.meta["categories"]

# -----------------------------
# Globals and optional preload
# -----------------------------
_PREDICTOR, _MASK_GEN = None, None
_CLIP_MODEL, _CLIP_PROC = None, None
_CLASSIFIER, _CLS_TRANS = None, None
_IMAGENET_LABELS = None
_IMAGE = pil_to_np_rgb(Image.open('./wree.jpg'))

if PRELOAD_MODELS_AT_STARTUP:
    print("Preloading models (may take time)...")
    _PREDICTOR, _MASK_GEN = load_sam_and_helpers(fast=FAST_MASK_SETTINGS)
    _CLIP_MODEL, _CLIP_PROC = load_clip()
    #if USE_SMALL_CLASSIFIER:
     #   _CLASSIFIER, _CLS_TRANS = load_small_classifier()
      #  _IMAGENET_LABELS = load_imagenet_labels_from_weights(models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    #else:
     #   _CLASSIFIER, _CLS_TRANS = load_resnet()
      #  _IMAGENET_LABELS = load_imagenet_labels_from_weights(models.ResNet50_Weights.IMAGENET1K_V2)
    print("Preloading finished.")

# -----------------------------
# Segmentation functions
# -----------------------------
def segment_point(image_pil, click_xy):
    image_bgr = pil_to_np_rgb(image_pil)
    h, w = image_bgr.shape[:2]
    predictor = _PREDICTOR
    #predictor.set_image(image_bgr)
    pt = resize_point_to_model_space(click_xy, w, h, w, h).reshape(1, 2)
    labels = np.array([1])
    masks, scores, _ = predictor.predict(point_coords=pt, point_labels=labels, multimask_output=True)
    best_idx = int(np.argmax(scores))
    mask = masks[best_idx].astype(np.uint8)
    # overlay and also draw the point marker
    #over = overlay_mask_on_image(image_bgr, mask)
    #cx, cy = int(click_xy[0]), int(click_xy[1])
    #cv2.circle(over, (cx, cy), max(6, round(min(w,h)*0.01)), (255,255,255), 2)
    #return np_to_pil_rgb(over), mask
    return mask

H, W = 0, 0

def segment_point_preloaded_img(click_xy):
    predictor = _PREDICTOR
    pt = resize_point_to_model_space(click_xy, W, H, W, H).reshape(1, 2)
    labels = np.array([1])
    masks, scores, _ = predictor.predict(point_coords=pt, point_labels=labels, multimask_output=True)
    best_idx = int(np.argmax(scores))
    mask = masks[best_idx].astype(np.uint8)
    # overlay and also draw the point marker
    #over = overlay_mask_on_image(image_bgr, mask)
    #cx, cy = int(click_xy[0]), int(click_xy[1])
    #cv2.circle(over, (cx, cy), max(6, round(min(w,h)*0.01)), (255,255,255), 2)
    #return np_to_pil_rgb(over), mask
    return mask
def segment_box(image_pil, tl_xy, br_xy):
    image_bgr = pil_to_np_rgb(image_pil)
    predictor = _PREDICTOR
    predictor.set_image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    x0, y0 = tl_xy
    x1, y1 = br_xy
    x0, x1 = int(min(x0, x1)), int(max(x0, x1))
    y0, y1 = int(min(y0, y1)), int(max(y0, y1))
    box = np.array([x0, y0, x1, y1])
    masks, scores, _ = predictor.predict(point_coords=None, point_labels=None, box=box[None, :], multimask_output=True)
    best_idx = int(np.argmax(scores))
    mask = masks[best_idx].astype(np.uint8)
    over = overlay_mask_on_image(image_bgr, mask)
    # draw the bounding rectangle for clarity
    cv2.rectangle(over, (x0, y0), (x1, y1), (255,255,255), 2)
    return np_to_pil_rgb(over), mask

def segment_text(image_pil, text_query):
    image_bgr = pil_to_np_rgb(image_pil)
    masks_info = _MASK_GEN.generate(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    if len(masks_info) == 0:
        return image_pil, None

    global _CLIP_MODEL, _CLIP_PROC
    if _CLIP_MODEL is None or _CLIP_PROC is None:
        _CLIP_MODEL, _CLIP_PROC = load_clip()
    clip_model, clip_proc = _CLIP_MODEL, _CLIP_PROC

    crops = []
    masks = []
    for mi in masks_info:
        mask = mi["segmentation"].astype(np.uint8)
        crop_res = crop_by_mask(image_bgr, mask)
        if crop_res is None:
            continue
        crop, _ = crop_res
        pil_crop = np_to_pil_rgb(crop).resize((224,224))
        crops.append(pil_crop)
        masks.append(mask)

    if len(crops) == 0:
        return image_pil, None

    best_score = -1e9
    best_mask = None
    text_input = clip_proc(text=[text_query], return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        text_emb = clip_model.get_text_features(**text_input)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        for i in range(0, len(crops), CLIP_BATCH_SIZE):
            batch = crops[i:i+CLIP_BATCH_SIZE]
            inputs = clip_proc(images=batch, return_tensors="pt").to(DEVICE)
            img_embs = clip_model.get_image_features(**inputs)
            img_embs = img_embs / img_embs.norm(dim=-1, keepdim=True)
            sims = (img_embs @ text_emb.T).squeeze(-1).cpu().numpy()
            for k, s in enumerate(sims):
                if s > best_score:
                    best_score = float(s)
                    best_mask = masks[i + k]

    if best_mask is None:
        return image_pil, None

    over = overlay_mask_on_image(image_bgr, best_mask)
    return np_to_pil_rgb(over), best_mask

def variance_numpy(data, is_sample=False):
    """
    Вычисляет дисперсию с использованием NumPy
    """
    data_array = np.array(data)
    
    if is_sample:
        return np.var(data_array, ddof=1)  # ddof=1 для выборочной дисперсии
    else:
        return np.var(data_array)  # Генеральная дисперсия по умолчанию

def get_mask_perimeter_opencv(mask):
    """
    Вычисляет периметр маски с помощью OpenCV
    """
    # Если маска не бинарная, преобразуем
    if len(mask.shape) > 2:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    
    # Бинаризуем маску (если еще не бинарная)
    _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    # Находим контуры
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Вычисляем общий периметр
    total_perimeter = 0
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        total_perimeter += perimeter
    
    return total_perimeter

def simple_mask_perimeter(mask):
    """
    Простая функция для быстрого получения периметра маски
    """
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    
    return perimeter

def count_outliers_iqr(data, multiplier=1):
    """
    Считает выбросы используя метод межквартильного размаха (IQR)
    
    Parameters:
    data - массив чисел
    multiplier - множитель для IQR (обычно 1.5 или 3)
    
    Returns:
    count - количество выбросов
    outliers - сами выбросы
    """
    data = np.array(data)
    
    # Вычисляем квартили
    Q1 = np.percentile(data, 25)
    Q3 = np.percentile(data, 75)
    IQR = Q3 - Q1
    
    # Определяем границы
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    # Находим выбросы
    outliers = data[(data < lower_bound) | (data > upper_bound)]
    
    return len(outliers)

def count_outliers_iqr_extreme(data, multiplier=10):
    """
    Считает выбросы используя метод межквартильного размаха (IQR)
    
    Parameters:
    data - массив чисел
    multiplier - множитель для IQR (обычно 1.5 или 3)
    
    Returns:
    count - количество выбросов
    outliers - сами выбросы
    """
    data = np.array(data)
    
    # Вычисляем квартили
    Q1 = np.percentile(data, 25)
    Q3 = np.percentile(data, 75)
    IQR = Q3 - Q1
    
    # Определяем границы
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    # Находим выбросы
    outliers = data[(data < lower_bound) | (data > upper_bound)]
    
    return len(outliers)

import math

def calculate_cluster_proximity(point_x, point_y, clusters, target_cluster_index):
    """
    Вычисляет процент приближения точки к целевому кластеру относительно других кластеров.
    
    Parameters:
    point_x (float): X-координата точки
    point_y (float): Y-координата точки
    clusters (list): Список кластеров в формате [(x1, y1), (x2, y2), (x3, y3)]
    target_cluster_index (int): Индекс целевого кластера (0, 1 или 2)
    
    Returns:
    float: Процент приближения к целевому кластеру (0-100%)
    """
    
    def calculate_distance(x1, y1, x2, y2):
        """Вычисляет евклидово расстояние между двумя точками"""
        return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    
    # Вычисляем расстояния от точки до всех кластеров
    distances = []
    for cluster_x, cluster_y in clusters:
        distance = calculate_distance(point_x, point_y, cluster_x, cluster_y)
        distances.append(distance)
    
    # Получаем расстояние до целевого кластера
    target_distance = distances[target_cluster_index]
    
    # Вычисляем сумму обратных расстояний (чем ближе - тем больше вес)
    total_inverse = 0
    for distance in distances:
        # Добавляем маленькое значение чтобы избежать деления на ноль
        total_inverse += 1 / (distance + 1e-10)
    
    # Вычисляем вес целевого кластера
    target_weight = 1 / (target_distance + 1e-10)
    
    # Вычисляем процент приближения
    proximity_percentage = (target_weight / total_inverse) * 100
    
    return proximity_percentage

def analyse_photo_human(img_path, amount_sqrt=25):
    img = Image.open(img_path)
    #img.thumbnail((1000, 1000))
    width, height = img.size
    size = []
    #avg_red = []
    #avg_green = []
    #avg_blue = []
    p_to_s = []
    image_bgr = pil_to_np_rgb(img)
    H, W = image_bgr.shape[:2]
    #predictor.set_image(image_bgr)
    print('image', img_path, 'analyzing...')
    _PREDICTOR.set_image(image_bgr)
    print('in work')
    for x in range(0, int(width), int(width)//amount_sqrt):
        for y in range(0, int(height), int(height)//amount_sqrt):
            mask = segment_point_preloaded_img((x, y))
            xs, ys = np.where(mask > 0)
            space = len(xs) * len(ys)
            xs = []
            xy = []
            size.append(space/1000000)
            p_to_s.append(simple_mask_perimeter(mask)*1000000/space)

    leftovers_by_size = count_outliers_iqr(size)
    not_a_seeds_by_size = count_outliers_iqr_extreme(size)
    bad_seeds_by_size = leftovers_by_size - not_a_seeds_by_size
    all_seeds_by_size = amount_sqrt**2 - not_a_seeds_by_size

    leftovers_by_shape = count_outliers_iqr(p_to_s)
    not_a_seeds_by_shape = count_outliers_iqr_extreme(p_to_s)
    bad_seeds_by_shape = leftovers_by_shape - not_a_seeds_by_shape
    all_seeds_by_shape = amount_sqrt**2 - not_a_seeds_by_shape
    
    #print(variance_numpy(size))
    print(bad_seeds_by_size/all_seeds_by_size*100, '% - исключения по размеру для', img_path)
    #print(variance_numpy(p_to_s))
    print(bad_seeds_by_shape/all_seeds_by_shape*100, '% - исключения по форме для', img_path)
    #print(p_to_s)
    #print(size)
    answer, num = (('bad', 0) if bad_seeds_by_shape/all_seeds_by_shape*100 < 9.0 else ('mid', 1) if bad_seeds_by_size/all_seeds_by_size*100 > 4.5 else ('good', 2))
    return answer + ' ' + str(round(calculate_cluster_proximity(bad_seeds_by_shape/all_seeds_by_shape*100, bad_seeds_by_size/all_seeds_by_size*100, [(2.5, 5.0), (6.0, 13.5), (1.5, 13.7)], num), 4)) + '%'

def analyse_photo(img_path, amount_sqrt=20):
    img = Image.open(img_path)
    #img.thumbnail((1000, 1000))
    width, height = img.size
    size = []
    #avg_red = []
    #avg_green = []
    #avg_blue = []
    p_to_s = []
    image_bgr = pil_to_np_rgb(img)
    H, W = image_bgr.shape[:2]
    #predictor.set_image(image_bgr)
    print('image', img_path, 'analyzing...')
    _PREDICTOR.set_image(image_bgr)
    print('in work')
    for x in range(0, int(width), int(width)//amount_sqrt):
        for y in range(0, int(height), int(height)//amount_sqrt):
            mask = segment_point_preloaded_img((x, y))
            xs, ys = np.where(mask > 0)
            space = len(xs) * len(ys)
            xs = []
            xy = []
            size.append(space/1000000)
            p_to_s.append(simple_mask_perimeter(mask)*1000000/space)

    leftovers_by_size = count_outliers_iqr(size)
    not_a_seeds_by_size = count_outliers_iqr_extreme(size)
    bad_seeds_by_size = leftovers_by_size - not_a_seeds_by_size
    all_seeds_by_size = amount_sqrt**2 - not_a_seeds_by_size

    leftovers_by_shape = count_outliers_iqr(p_to_s)
    not_a_seeds_by_shape = count_outliers_iqr_extreme(p_to_s)
    bad_seeds_by_shape = leftovers_by_shape - not_a_seeds_by_shape
    all_seeds_by_shape = amount_sqrt**2 - not_a_seeds_by_shape
    
    #print(variance_numpy(size))
    print(bad_seeds_by_size/all_seeds_by_size*100, '% - исключения по размеру для', img_path)
    #print(variance_numpy(p_to_s))
    print(bad_seeds_by_shape/all_seeds_by_shape*100, '% - исключения по форме для', img_path)
    #print(p_to_s)
    #print(size)
    return (bad_seeds_by_size/all_seeds_by_size*100, bad_seeds_by_shape/all_seeds_by_shape*100)

def analyse_photo_full(img_path):
    img = Image.open(img_path)
    #img.thumbnail((1000, 1000))
    width, height = img.size
    size = []
    #avg_red = []
    #avg_green = []
    #avg_blue = []
    p_to_s = []
    image_bgr = pil_to_np_rgb(img)
    H, W = image_bgr.shape[:2]
    #predictor.set_image(image_bgr)
    print('image', img_path, 'analyzing...')
    masks = _MASK_GEN.generate(image_bgr)
    print('in work')
    mask = masks[best_idx].astype(np.uint8)
    for _mask in mask:
        xs, ys = np.where(_mask > 0)
        space = len(xs) * len(ys)
        xs = []
        xy = []
        size.append(space/1000000)
        p_to_s.append(simple_mask_perimeter(mask_)*1000000/space)


    leftovers_by_size = count_outliers_iqr(size)
    not_a_seeds_by_size = count_outliers_iqr_extreme(size)
    bad_seeds_by_size = leftovers_by_size - not_a_seeds_by_size
    all_seeds_by_size = len(masks) - not_a_seeds_by_size

    leftovers_by_shape = count_outliers_iqr(p_to_s)
    not_a_seeds_by_shape = count_outliers_iqr_extreme(p_to_s)
    bad_seeds_by_shape = leftovers_by_shape - not_a_seeds_by_shape
    all_seeds_by_shape = len(masks) - not_a_seeds_by_shape
    
    #print(variance_numpy(size))
    print(bad_seeds_by_size/all_seeds_by_size*100, '% - исключения по размеру для', img_path)
    #print(variance_numpy(p_to_s))
    print(bad_seeds_by_shape/all_seeds_by_shape*100, '% - исключения по форме для', img_path)
    #print(p_to_s)
    #print(size)
    return (bad_seeds_by_size/all_seeds_by_size*100, bad_seeds_by_shape/all_seeds_by_shape*100)


class AccountManagementDialog(QDialog):
    def __init__(self, account_manager, parent=None):
        super().__init__(parent)
        self.account_manager = account_manager
        self.setWindowTitle("Управление аккаунтом")
        self.setFixedSize(500, 450)
        self.setup_ui()
        
    def setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Заголовок
        title_label = QLabel("👤 Управление аккаунтом")
        title_label.setObjectName("accountTitle")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_label)
        
        # Получаем данные аккаунта
        account_data = self.account_manager.get_account_data()
        
        # Информация об аккаунте
        info_text = QTextEdit()
        info_text.setObjectName("accountInfo")
        info_text.setReadOnly(True)
        
        if account_data:
            info_text.setHtml(f"""
            <div style="color: black; font-family: Arial; font-size: 14px;">
                <p><b>Информация об аккаунте:</b></p>
                <p>• Пользователь: {account_data['username']}</p>
                <p>• Cloud Access Key: {account_data['cloud_access_key'] or 'Не указан'}</p>
                <p>• Cloud Secret Key: {'*' * 8 if account_data['cloud_secret_key'] else 'Не указан'}</p>
                <p>• Телеграмм ID: {account_data['telegram_id'] or 'Не указан'}</p>
                <br>
                <p><b>Действия:</b></p>
                <p>• "Выйти" - завершить текущую сессию</p>
                <p>• "Обновить данные" - изменить ключи облака и Telegram</p>
            </div>
            """)
        else:
            info_text.setHtml("""
            <div style="color: black; font-family: Arial; font-size: 14px;">
                <p>Нет данных аккаунта</p>
            </div>
            """)
        
        layout.addWidget(info_text)
        
        # Кнопки
        buttons_layout = QHBoxLayout()
        
        self.update_btn = QPushButton("🔄 Обновить данные")
        self.update_btn.setObjectName("greenButton")
        self.update_btn.clicked.connect(self.update_account_data)
        buttons_layout.addWidget(self.update_btn)
        
        self.logout_btn = QPushButton("Выйти")
        self.logout_btn.setObjectName("greenButton")
        self.logout_btn.clicked.connect(self.logout)
        buttons_layout.addWidget(self.logout_btn)
        
        self.close_btn = QPushButton("Закрыть")
        self.close_btn.setObjectName("greenButton")
        self.close_btn.clicked.connect(self.close)
        buttons_layout.addWidget(self.close_btn)
        
        layout.addLayout(buttons_layout)
        
    def update_account_data(self):
        """Открывает диалог обновления данных аккаунта"""
        dialog = UpdateAccountDialog(self.account_manager, self)
        if dialog.exec():
            self.close()
        
    def logout(self):
        self.account_manager.logout()
        self.done(1)


class UpdateAccountDialog(QDialog):
    def __init__(self, account_manager, parent=None):
        super().__init__(parent)
        self.account_manager = account_manager
        self.setWindowTitle("Обновление данных аккаунта")
        self.setFixedSize(500, 400)
        self.setup_ui()
        
    def setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Текущие данные
        current_data = self.account_manager.get_account_data()
        
        form_layout = QFormLayout()
        
        self.cloud_access_edit = QLineEdit()
        self.cloud_access_edit.setPlaceholderText("Введите новый Cloud Access Key")
        if current_data and current_data['cloud_access_key']:
            self.cloud_access_edit.setText(current_data['cloud_access_key'])
        form_layout.addRow("🌐 Cloud Access Key:", self.cloud_access_edit)
        
        self.cloud_secret_edit = QLineEdit()
        self.cloud_secret_edit.setPlaceholderText("Введите новый Cloud Secret Key")
        self.cloud_secret_edit.setEchoMode(QLineEdit.EchoMode.Password)
        form_layout.addRow("🌐 Cloud Secret Key:", self.cloud_secret_edit)
        
        self.telegram_edit = QLineEdit()
        self.telegram_edit.setPlaceholderText("Введите новый Telegram ID")
        if current_data and current_data['telegram_id']:
            self.telegram_edit.setText(current_data['telegram_id'])
        form_layout.addRow("📱 Telegram ID:", self.telegram_edit)
        
        layout.addLayout(form_layout)
        
        # Кнопки
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
    def accept(self):
        """Обновляет данные аккаунта"""
        cloud_access = self.cloud_access_edit.text().strip() or None
        cloud_secret = self.cloud_secret_edit.text().strip() or None
        telegram_id = self.telegram_edit.text().strip() or None
        
        success, message = self.account_manager.update_account_data(
            cloud_access_key=cloud_access,
            cloud_secret_key=cloud_secret,
            telegram_id=telegram_id
        )
        
        if success:
            QMessageBox.information(self, "Успех", message)
            super().accept()
        else:
            QMessageBox.warning(self, "Ошибка", message)


class LoginDialog(QDialog):
    def __init__(self, account_manager, parent=None):
        super().__init__(parent)
        self.account_manager = account_manager
        self.setWindowTitle("Вход в аккаунт")
        self.setFixedSize(500, 450)
        self.setup_ui()
        
    def setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Создаем табы для входа и регистрации
        self.tabs = QTabWidget()
        
        # Таб входа
        login_tab = QWidget()
        login_layout = QFormLayout(login_tab)
        
        self.login_username = QLineEdit()
        self.login_username.setPlaceholderText("Введите имя пользователя")
        login_layout.addRow("👤 Имя пользователя:", self.login_username)
        
        self.login_password = QLineEdit()
        self.login_password.setPlaceholderText("Введите пароль")
        self.login_password.setEchoMode(QLineEdit.EchoMode.Password)
        login_layout.addRow("🔒 Пароль:", self.login_password)
        
        self.tabs.addTab(login_tab, "Вход")
        
        # Таб регистрации
        register_tab = QWidget()
        register_layout = QFormLayout(register_tab)
        
        self.register_username = QLineEdit()
        self.register_username.setPlaceholderText("Придумайте имя пользователя")
        register_layout.addRow("👤 Имя пользователя:", self.register_username)
        
        self.register_password = QLineEdit()
        self.register_password.setPlaceholderText("Придумайте надежный пароль")
        self.register_password.setEchoMode(QLineEdit.EchoMode.Password)
        register_layout.addRow("🔒 Пароль:", self.register_password)
        
        self.register_confirm_password = QLineEdit()
        self.register_confirm_password.setPlaceholderText("Повторите пароль")
        self.register_confirm_password.setEchoMode(QLineEdit.EchoMode.Password)
        register_layout.addRow("🔒 Подтвердите пароль:", self.register_confirm_password)
        
        self.register_admin_password = QLineEdit()
        self.register_admin_password.setPlaceholderText("Обязательно - для создания аккаунта")
        self.register_admin_password.setEchoMode(QLineEdit.EchoMode.Password)
        register_layout.addRow("👑 Админ пароль:", self.register_admin_password)
        
        self.register_cloud_access = QLineEdit()
        self.register_cloud_access.setPlaceholderText("По желанию - ключ доступа к облаку")
        register_layout.addRow("🌐 Cloud Access Key:", self.register_cloud_access)
        
        self.register_cloud_secret = QLineEdit()
        self.register_cloud_secret.setPlaceholderText("По желанию - секретный ключ облака")
        self.register_cloud_secret.setEchoMode(QLineEdit.EchoMode.Password)
        register_layout.addRow("🌐 Cloud Secret Key:", self.register_cloud_secret)
        
        self.register_telegram = QLineEdit()
        self.register_telegram.setPlaceholderText("По желанию - Telegram ID")
        register_layout.addRow("📱 Telegram ID:", self.register_telegram)
        
        # Информация о полях
        info_label = QLabel("Примечание: Админ пароль обязателен для регистрации (по умолчанию: admin123)")
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: #666; font-size: 12px; font-style: italic;")
        register_layout.addRow("", info_label)
        
        self.tabs.addTab(register_tab, "Регистрация")
        
        layout.addWidget(self.tabs)
        
        # Кнопки
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
    def get_login_data(self):
        """Возвращает данные для входа"""
        return {
            'username': self.login_username.text(),
            'password': self.login_password.text()
        }
    
    def get_register_data(self):
        """Возвращает данные для регистрации"""
        return {
            'username': self.register_username.text(),
            'password': self.register_password.text(),
            'confirm_password': self.register_confirm_password.text(),
            'admin_password': self.register_admin_password.text(),
            'cloud_access_key': self.register_cloud_access.text(),
            'cloud_secret_key': self.register_cloud_secret.text(),
            'telegram_id': self.register_telegram.text()
        }
    
    def accept(self):
        """Проверяет данные перед принятием"""
        current_tab = self.tabs.currentIndex()
        
        if current_tab == 0:  # Вход
            data = self.get_login_data()
            if not data['username'] or not data['password']:
                QMessageBox.warning(self, "Ошибка", "Заполните все поля для входа")
                return
                
            # Пытаемся войти
            success, message = self.account_manager.login(data['username'], data['password'])
            if success:
                QMessageBox.information(self, "Успех", message)
                super().accept()
            else:
                QMessageBox.warning(self, "Ошибка", message)
                return
                
        else:  # Регистрация
            data = self.get_register_data()
            required_fields = [data['username'], data['password'], data['confirm_password'], data['admin_password']]
            if not all(required_fields):
                QMessageBox.warning(self, "Ошибка", "Заполните все обязательные поля для регистрации")
                return
            if data['password'] != data['confirm_password']:
                QMessageBox.warning(self, "Ошибка", "Пароли не совпадают")
                return
            if len(data['password']) < 6:
                QMessageBox.warning(self, "Ошибка", "Пароль должен содержать минимум 6 символов")
                return
            
            # Пытаемся создать аккаунт
            success, message = self.account_manager.create_account(
                username=data['username'],
                password=data['password'],
                admin_password=data['admin_password'],
                cloud_access_key=data['cloud_access_key'],
                cloud_secret_key=data['cloud_secret_key'],
                telegram_id=data['telegram_id']
            )
            
            if success:
                QMessageBox.information(self, "Успех", message)
                super().accept()
            else:
                QMessageBox.warning(self, "Ошибка", message)
                return


class CameraDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Сделать фото")
        self.setFixedSize(1200, 700)
        
        self.camera = None
        self.timer = QTimer()
        self.countdown_timer = QTimer()
        self.auto_save_timer = QTimer()
        self.batch_timer = QTimer()
        self.current_frame = None
        self.captured_frame = None
        self.available_cameras = []
        self.countdown_seconds = 0
        self.max_countdown = 10
        self.selection_mode = False
        self.selection_start = QPoint()
        self.selection_end = QPoint()
        self.is_selecting = False
        self.auto_save_seconds = 30
        self.photos_to_take = 1
        self.photos_taken = 0
        self.batch_mode = False
        self.batch_delay = 2
        
        self.setup_ui()
        self.refresh_camera_list()
        
    def setup_ui(self):
        main_layout = QHBoxLayout(self)
        
        # Левая панель с настройками съемки
        left_panel = QWidget()
        left_panel.setMaximumWidth(280)
        left_layout = QVBoxLayout(left_panel)
        
        # Группа выбора камеры
        camera_group = QGroupBox("Выбор камеры")
        camera_layout = QVBoxLayout(camera_group)
        
        camera_combo_layout = QHBoxLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.currentIndexChanged.connect(self.camera_changed)
        camera_combo_layout.addWidget(self.camera_combo)
        
        self.refresh_cameras_btn = QPushButton("🔄 Обновить")
        self.refresh_cameras_btn.setObjectName("greenButton")
        self.refresh_cameras_btn.clicked.connect(self.refresh_camera_list)
        camera_combo_layout.addWidget(self.refresh_cameras_btn)
        
        camera_layout.addLayout(camera_combo_layout)
        left_layout.addWidget(camera_group)
        
        # Группа настроек съемки
        settings_group = QGroupBox("Настройки съемки")
        settings_layout = QVBoxLayout(settings_group)
        
        # Количество фото
        count_layout = QVBoxLayout()
        count_layout.addWidget(QLabel("📸 Количество фото:"))
        self.photos_count_spinbox = QSpinBox()
        self.photos_count_spinbox.setRange(1, 50)
        self.photos_count_spinbox.setValue(1)
        self.photos_count_spinbox.valueChanged.connect(self.update_photos_count)
        count_layout.addWidget(self.photos_count_spinbox)
        settings_layout.addLayout(count_layout)
        
        # Задержка между фото
        delay_layout = QVBoxLayout()
        delay_layout.addWidget(QLabel("⏱️ Задержка между фото (сек):"))
        self.delay_spinbox = QSpinBox()
        self.delay_spinbox.setRange(1, 10)
        self.delay_spinbox.setValue(2)
        self.delay_spinbox.setSuffix(" сек")
        self.delay_spinbox.valueChanged.connect(self.update_delay)
        delay_layout.addWidget(self.delay_spinbox)
        settings_layout.addLayout(delay_layout)
        
        # Обратный отсчет
        countdown_layout = QVBoxLayout()
        countdown_layout.addWidget(QLabel("⏱️ Обратный отсчет (сек):"))
        self.countdown_spinbox = QSpinBox()
        self.countdown_spinbox.setRange(0, self.max_countdown)
        self.countdown_spinbox.setValue(3)
        self.countdown_spinbox.setSuffix(" сек")
        countdown_layout.addWidget(self.countdown_spinbox)
        settings_layout.addLayout(countdown_layout)
        
        # Автосохранение
        auto_save_layout = QVBoxLayout()
        auto_save_layout.addWidget(QLabel("⏰ Автосохранение (сек):"))
        self.auto_save_spinbox = QSpinBox()
        self.auto_save_spinbox.setRange(5, 120)
        self.auto_save_spinbox.setValue(30)
        self.auto_save_spinbox.setSuffix(" сек")
        auto_save_layout.addWidget(self.auto_save_spinbox)
        
        self.auto_save_checkbox = QCheckBox("Включить автосохранение")
        self.auto_save_checkbox.setChecked(True)
        auto_save_layout.addWidget(self.auto_save_checkbox)
        settings_layout.addLayout(auto_save_layout)
        
        left_layout.addWidget(settings_group)
        
        # Группа управления съемкой
        shoot_group = QGroupBox("Управление съемкой")
        shoot_layout = QVBoxLayout(shoot_group)
        
        self.capture_btn = QPushButton("📸 Сделать одно фото")
        self.capture_btn.setObjectName("greenButton")
        self.capture_btn.clicked.connect(self.start_countdown)
        shoot_layout.addWidget(self.capture_btn)
        
        self.batch_capture_btn = QPushButton("🎬 Начать серийную съемку")
        self.batch_capture_btn.setObjectName("greenButton")
        self.batch_capture_btn.clicked.connect(self.start_batch_capture)
        shoot_layout.addWidget(self.batch_capture_btn)
        
        self.stop_batch_btn = QPushButton("⏹️ Остановить серию")
        self.stop_batch_btn.setObjectName("redButton")
        self.stop_batch_btn.clicked.connect(self.stop_batch_capture)
        self.stop_batch_btn.setEnabled(False)
        shoot_layout.addWidget(self.stop_batch_btn)
        
        left_layout.addWidget(shoot_group)
        
        left_layout.addStretch()
        
        # Центральная панель с видео
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        
        # Видео область
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("border: 2px solid #4CAF50; background-color: black;")
        self.video_label.setMinimumSize(600, 450)
        self.video_label.mousePressEvent = self.video_mouse_press
        self.video_label.mouseMoveEvent = self.video_mouse_move
        self.video_label.mouseReleaseEvent = self.video_mouse_release
        center_layout.addWidget(self.video_label)
        
        # Отображение обратного отсчета
        self.countdown_label = QLabel()
        self.countdown_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.countdown_label.setStyleSheet("""
            font-size: 72px; 
            font-weight: bold; 
            color: #FF5722; 
            background-color: rgba(0, 0, 0, 150); 
            border-radius: 50px;
            padding: 20px;
        """)
        self.countdown_label.setVisible(False)
        center_layout.addWidget(self.countdown_label)
        
        # Таймер автосохранения
        self.auto_save_label = QLabel()
        self.auto_save_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.auto_save_label.setStyleSheet("""
            font-size: 16px; 
            font-weight: bold; 
            color: #2196F3; 
            background-color: rgba(255, 255, 255, 200); 
            border-radius: 10px;
            padding: 5px;
        """)
        self.auto_save_label.setVisible(False)
        center_layout.addWidget(self.auto_save_label)
        
        # Прогресс съемки
        self.progress_label = QLabel()
        self.progress_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.progress_label.setStyleSheet("""
            font-size: 14px; 
            font-weight: bold; 
            color: #4CAF50;
            padding: 5px;
        """)
        center_layout.addWidget(self.progress_label)
        
        # Статус
        self.status_label = QLabel("Выберите камеру и нажмите 'Сделать фото'")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        center_layout.addWidget(self.status_label)
        
        # Правая панель с редактированием и сохранением
        right_panel = QWidget()
        right_panel.setMaximumWidth(280)
        right_layout = QVBoxLayout(right_panel)
        
        # Группа редактирования фото
        edit_group = QGroupBox("Редактирование фото")
        edit_layout = QVBoxLayout(edit_group)
        
        self.select_area_btn = QPushButton("🔲 Выбрать область")
        self.select_area_btn.setObjectName("greenButton")
        self.select_area_btn.clicked.connect(self.toggle_selection_mode)
        self.select_area_btn.setEnabled(False)
        edit_layout.addWidget(self.select_area_btn)
        
        self.crop_btn = QPushButton("✂️ Обрезать")
        self.crop_btn.setObjectName("greenButton")
        self.crop_btn.clicked.connect(self.crop_selection)
        self.crop_btn.setEnabled(False)
        edit_layout.addWidget(self.crop_btn)
        
        self.reset_btn = QPushButton("🔄 Сбросить выделение")
        self.reset_btn.setObjectName("greenButton")
        self.reset_btn.clicked.connect(self.reset_selection)
        self.reset_btn.setEnabled(False)
        edit_layout.addWidget(self.reset_btn)
        
        right_layout.addWidget(edit_group)
        
        # Группа сохранения
        save_group = QGroupBox("Сохранение")
        save_layout = QVBoxLayout(save_group)
        
        self.save_original_btn = QPushButton("💾 Сохранить оригинал")
        self.save_original_btn.setObjectName("greenButton")
        self.save_original_btn.clicked.connect(self.save_original_photo)
        self.save_original_btn.setEnabled(False)
        save_layout.addWidget(self.save_original_btn)
        
        self.save_cropped_btn = QPushButton("💾 Сохранить обрезанное")
        self.save_cropped_btn.setObjectName("greenButton")
        self.save_cropped_btn.clicked.connect(self.save_cropped_photo)
        self.save_cropped_btn.setEnabled(False)
        save_layout.addWidget(self.save_cropped_btn)
        
        right_layout.addWidget(save_group)
        
        # Кнопка закрытия
        self.cancel_btn = QPushButton("❌ Закрыть окно съемки")
        self.cancel_btn.setObjectName("greenButton")
        self.cancel_btn.clicked.connect(self.close)
        right_layout.addWidget(self.cancel_btn)
        
        right_layout.addStretch()
        
        # Добавляем панели в основной layout
        main_layout.addWidget(left_panel)
        main_layout.addWidget(center_panel)
        main_layout.addWidget(right_panel)
        
        # Подключаем таймеры
        self.timer.timeout.connect(self.update_frame)
        self.countdown_timer.timeout.connect(self.update_countdown)
        self.auto_save_timer.timeout.connect(self.auto_save_timeout)
        self.batch_timer.timeout.connect(self.batch_capture_next)
    
    def update_photos_count(self):
        """Обновляет количество фото для съемки"""
        self.photos_to_take = self.photos_count_spinbox.value()
        self.update_progress_label()
    
    def update_delay(self):
        """Обновляет задержку между фото"""
        self.batch_delay = self.delay_spinbox.value()
    
    def update_progress_label(self):
        """Обновляет метку прогресса"""
        if self.batch_mode:
            self.progress_label.setText(f"📸 Сделано: {self.photos_taken}/{self.photos_to_take}")
        else:
            self.progress_label.setText("")
    
    def refresh_camera_list(self):
        """Обновляет список доступных камер"""
        self.available_cameras = []
        self.camera_combo.clear()
        
        for i in range(10):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                self.available_cameras.append(i)
                cap.release()
        
        if self.available_cameras:
            for cam_index in self.available_cameras:
                self.camera_combo.addItem(f"Камера {cam_index}", cam_index)
            self.status_label.setText(f"Найдено {len(self.available_cameras)} камер. Выберите камеру.")
        else:
            self.camera_combo.addItem("Камеры не найдены", -1)
            self.status_label.setText("Камеры не найдены. Подключите камеру и нажмите 'Обновить'.")
        
        if self.available_cameras:
            self.camera_combo.setCurrentIndex(0)
    
    def camera_changed(self):
        """Обработчик изменения выбранной камеры"""
        self.stop_camera()
        if self.available_cameras:
            self.start_camera()
    
    def start_camera(self):
        """Запускает выбранную камеру"""
        self.stop_camera()
        
        if not self.available_cameras:
            return False
            
        try:
            camera_index = self.camera_combo.currentData()
            self.camera = cv2.VideoCapture(camera_index)
            
            if not self.camera.isOpened():
                QMessageBox.warning(self, "Ошибка", "Не удалось подключиться к выбранной камере")
                return False
            
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            self.timer.start(30)
            self.status_label.setText("Камера запущена. Нажмите 'Сделать фото'")
            return True
            
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Ошибка инициализации камеры: {str(e)}")
            return False
    
    def stop_camera(self):
        """Останавливает камеру"""
        if self.timer.isActive():
            self.timer.stop()
        if self.countdown_timer.isActive():
            self.countdown_timer.stop()
        if self.auto_save_timer.isActive():
            self.auto_save_timer.stop()
        if self.batch_timer.isActive():
            self.batch_timer.stop()
            
        if self.camera and self.camera.isOpened():
            self.camera.release()
        self.camera = None
        
        self.countdown_label.setVisible(False)
        self.auto_save_label.setVisible(False)
    
    def update_frame(self):
        """Обновляет кадр с камеры"""
        if self.camera and self.camera.isOpened():
            ret, frame = self.camera.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.current_frame = frame.copy()
                
                h, w, ch = frame_rgb.shape
                bytes_per_line = ch * w
                q_image = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
                pixmap = QPixmap.fromImage(q_image)
                
                scaled_pixmap = pixmap.scaled(
                    self.video_label.width(),
                    self.video_label.height(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                )
                
                # Если есть выделенная область, рисуем её
                if self.selection_mode and self.is_selecting and not self.selection_start.isNull() and not self.selection_end.isNull():
                    painter = QPainter(scaled_pixmap)
                    painter.setPen(QPen(QColor(255, 0, 0), 2, Qt.PenStyle.DashLine))
                    rect = QRect(self.selection_start, self.selection_end).normalized()
                    painter.drawRect(rect)
                    painter.end()
                
                self.video_label.setPixmap(scaled_pixmap)
    
    def start_countdown(self):
        """Запускает обратный отсчет перед фото"""
        if self.current_frame is None:
            QMessageBox.warning(self, "Ошибка", "Камера не запущена или нет видеопотока")
            return
        
        self.countdown_seconds = self.countdown_spinbox.value()
        
        if self.countdown_seconds > 0:
            self.countdown_label.setText(str(self.countdown_seconds))
            self.countdown_label.setVisible(True)
            self.capture_btn.setEnabled(False)
            self.batch_capture_btn.setEnabled(False)
            self.countdown_timer.start(1000)
            self.status_label.setText(f"Обратный отсчет: {self.countdown_seconds} сек")
        else:
            self.capture_photo()
    
    def update_countdown(self):
        """Обновляет обратный отсчет"""
        self.countdown_seconds -= 1
        self.countdown_label.setText(str(self.countdown_seconds))
        self.status_label.setText(f"Обратный отсчет: {self.countdown_seconds} сек")
        
        if self.countdown_seconds <= 0:
            self.countdown_timer.stop()
            self.countdown_label.setVisible(False)
            self.capture_photo()
    
    def capture_photo(self):
        """Захватывает текущий кадр как фото"""
        if self.current_frame is not None:
            self.timer.stop()
            self.captured_frame = self.current_frame.copy()
            
            # В режиме серийной съемки сразу сохраняем и планируем следующее фото
            if self.batch_mode:
                self.save_photo_immediately(self.captured_frame, f"batch_{self.photos_taken + 1}")
                self.photos_taken += 1
                self.update_progress_label()
                
                if self.photos_taken < self.photos_to_take:
                    # Планируем следующее фото через указанную задержку
                    self.status_label.setText(f"Фото {self.photos_taken} сохранено. Следующее через {self.batch_delay} сек...")
                    self.batch_timer.start(self.batch_delay * 1000)
                else:
                    # Завершаем серийную съемку
                    self.stop_batch_capture()
                    self.status_label.setText(f"✅ Серийная съемка завершена! Сделано {self.photos_taken} фото.")
            else:
                # Одиночное фото - включаем кнопки для работы с фото
                self.select_area_btn.setEnabled(True)
                self.save_original_btn.setEnabled(True)
                self.capture_btn.setEnabled(True)
                self.batch_capture_btn.setEnabled(True)
                
                self.status_label.setText("Фото сделано! Вы можете выбрать область для обрезки или сохранить оригинал.")
                
                # Запускаем таймер автосохранения если включено
                if self.auto_save_checkbox.isChecked():
                    self.auto_save_seconds = self.auto_save_spinbox.value()
                    self.auto_save_label.setText(f"Автосохранение через: {self.auto_save_seconds} сек")
                    self.auto_save_label.setVisible(True)
                    self.auto_save_timer.start(1000)
    
    def batch_capture_next(self):
        """Делает следующее фото в серийной съемке"""
        self.batch_timer.stop()
        if self.batch_mode and self.photos_taken < self.photos_to_take:
            # Перезапускаем камеру и начинаем обратный отсчет для следующего фото
            self.timer.start(30)
            self.start_countdown()
    
    def start_batch_capture(self):
        """Начинает серийную съемку"""
        self.batch_mode = True
        self.photos_taken = 0
        self.photos_to_take = self.photos_count_spinbox.value()
        self.batch_delay = self.delay_spinbox.value()
        
        self.capture_btn.setEnabled(False)
        self.batch_capture_btn.setEnabled(False)
        self.stop_batch_btn.setEnabled(True)
        self.select_area_btn.setEnabled(False)
        self.save_original_btn.setEnabled(False)
        
        self.update_progress_label()
        self.status_label.setText(f"Начата серийная съемка: 0/{self.photos_to_take}")
        
        # Запускаем первое фото
        self.start_countdown()
    
    def stop_batch_capture(self):
        """Останавливает серийную съемку"""
        self.batch_mode = False
        self.batch_timer.stop()
        self.capture_btn.setEnabled(True)
        self.batch_capture_btn.setEnabled(True)
        self.stop_batch_btn.setEnabled(False)
        self.progress_label.setText("")
        
        # Перезапускаем камеру для обычного режима
        self.timer.start(30)
        self.status_label.setText("Серийная съемка остановлена. Камера готова к работе.")
    
    def auto_save_timeout(self):
        """Обработчик таймера автосохранения"""
        self.auto_save_seconds -= 1
        self.auto_save_label.setText(f"Автосохранение через: {self.auto_save_seconds} сек")
        
        if self.auto_save_seconds <= 0:
            self.auto_save_timer.stop()
            self.auto_save_label.setVisible(False)
            self.save_original_photo()
            self.status_label.setText("Фото автоматически сохранено!")
    
    def toggle_selection_mode(self):
        """Включает/выключает режим выделения области"""
        self.selection_mode = not self.selection_mode
        if self.selection_mode:
            self.select_area_btn.setText("✅ Режим выделения")
            self.status_label.setText("Выделите область на фото щелчком и перетаскиванием")
        else:
            self.select_area_btn.setText("🔲 Выбрать область")
            self.status_label.setText("Режим выделения отключен")
        self.reset_selection()
    
    def video_mouse_press(self, event):
        """Обработчик нажатия мыши на видео"""
        if self.selection_mode and self.captured_frame is not None:
            self.is_selecting = True
            self.selection_start = event.pos()
            self.selection_end = event.pos()
            self.reset_btn.setEnabled(True)
            
            # Сбрасываем таймер автосохранения при действии пользователя
            if self.auto_save_timer.isActive():
                self.auto_save_seconds = self.auto_save_spinbox.value()
                self.auto_save_label.setText(f"Автосохранение через: {self.auto_save_seconds} сек")
    
    def video_mouse_move(self, event):
        """Обработчик движения мыши на видео"""
        if self.selection_mode and self.is_selecting and self.captured_frame is not None:
            self.selection_end = event.pos()
            self.update_frame_display()
    
    def video_mouse_release(self, event):
        """Обработчик отпускания мыши на видео"""
        if self.selection_mode and self.is_selecting and self.captured_frame is not None:
            self.selection_end = event.pos()
            self.is_selecting = False
            self.crop_btn.setEnabled(True)
            self.save_cropped_btn.setEnabled(True)
    
    def reset_selection(self):
        """Сбрасывает выделенную область"""
        self.selection_start = QPoint()
        self.selection_end = QPoint()
        self.is_selecting = False
        self.crop_btn.setEnabled(False)
        self.save_cropped_btn.setEnabled(False)
        self.reset_btn.setEnabled(False)
        self.update_frame_display()
    
    def update_frame_display(self):
        """Обновляет отображение кадра с выделенной областью"""
        if self.captured_frame is not None:
            frame_rgb = cv2.cvtColor(self.captured_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = frame_rgb.shape
            bytes_per_line = ch * w
            q_image = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(q_image)
            
            scaled_pixmap = pixmap.scaled(
                self.video_label.width(),
                self.video_label.height(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            
            # Рисуем выделенную область
            if self.selection_mode and not self.selection_start.isNull() and not self.selection_end.isNull():
                painter = QPainter(scaled_pixmap)
                painter.setPen(QPen(QColor(255, 0, 0), 2, Qt.PenStyle.DashLine))
                rect = QRect(self.selection_start, self.selection_end).normalized()
                painter.drawRect(rect)
                
                # Показываем размеры области
                painter.setPen(QPen(QColor(255, 255, 255)))
                painter.drawText(rect.topLeft() + QPoint(5, -5), 
                               f"{rect.width()}x{rect.height()}")
                painter.end()
            
            self.video_label.setPixmap(scaled_pixmap)
    
    def crop_selection(self):
        """Обрезает выделенную область"""
        if (self.captured_frame is not None and not self.selection_start.isNull() 
            and not self.selection_end.isNull()):
            
            # Получаем координаты выделенной области
            rect = QRect(self.selection_start, self.selection_end).normalized()
            
            # Масштабируем координаты к оригинальному размеру изображения
            pixmap = self.video_label.pixmap()
            if pixmap:
                scale_x = self.captured_frame.shape[1] / pixmap.width()
                scale_y = self.captured_frame.shape[0] / pixmap.height()
                
                x1 = int(rect.left() * scale_x)
                y1 = int(rect.top() * scale_y)
                x2 = int(rect.right() * scale_x)
                y2 = int(rect.bottom() * scale_y)
                
                # Обрезаем изображение
                cropped_frame = self.captured_frame[y1:y2, x1:x2]
                self.captured_frame = cropped_frame
                self.reset_selection()
                self.update_frame_display()
                self.status_label.setText("Область успешно обрезана!")
    
    def save_original_photo(self):
        """Сохраняет оригинальное фото"""
        if self.captured_frame is not None:
            self.save_photo(self.captured_frame, "original")
    
    def save_cropped_photo(self):
        """Сохраняет обрезанное фото"""
        if self.captured_frame is not None:
            self.save_photo(self.captured_frame, "cropped")
    
    def save_photo_immediately(self, frame, photo_type):
        """Сохраняет фото сразу без диалога (для серийной съемки)"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"photo_{timestamp}_{photo_type}.jpg"
            
            photo_dir = os.path.join(os.path.dirname(__file__), "photo")
            os.makedirs(photo_dir, exist_ok=True)
            file_path = os.path.join(photo_dir, filename)
            
            cv2.imwrite(file_path, frame)
            
            if self.parent():
                self.parent().add_file_to_list(file_path)
            
        except Exception as e:
            print(f"Ошибка сохранения фото: {str(e)}")
    
    def save_photo(self, frame, photo_type):
        """Сохраняет фото в файл"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"photo_{timestamp}_{photo_type}.jpg"
            
            photo_dir = os.path.join(os.path.dirname(__file__), "photo")
            os.makedirs(photo_dir, exist_ok=True)
            file_path = os.path.join(photo_dir, filename)
            
            cv2.imwrite(file_path, frame)
            
            if self.parent():
                self.parent().add_file_to_list(file_path)
                self.parent().show_image_preview(file_path)
            
            self.status_label.setText(f"✅ Фото сохранено: {os.path.basename(file_path)}")
            
            # Сбрасываем состояние для нового фото
            self.captured_frame = None
            self.reset_selection()
            self.select_area_btn.setEnabled(False)
            self.save_original_btn.setEnabled(False)
            self.save_cropped_btn.setEnabled(False)
            
            # Останавливаем таймер автосохранения
            if self.auto_save_timer.isActive():
                self.auto_save_timer.stop()
                self.auto_save_label.setVisible(False)
            
            # Перезапускаем камеру
            self.timer.start(30)
            
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Не удалось сохранить фото: {str(e)}")
    
    def showEvent(self, event):
        """Запускаем камеру при открытии диалога"""
        if self.available_cameras:
            self.start_camera()
        
    def closeEvent(self, event):
        """Останавливаем камеру при закрытии"""
        self.stop_camera()


class DragDropWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Анализ семян")
        
        # Инициализируем новый AccountManager
        self.account_manager = AccountManager()
        
        # Создаем папку photo если её нет
        self.photo_dir = os.path.join(os.path.dirname(__file__), "photo")
        os.makedirs(self.photo_dir, exist_ok=True)
        
        # Массив для хранения файлов вместо QListWidget
        self.files_list = []
        
        # Устанавливаем полноэкранный режим
        self.showMaximized()
        
        self.setup_ui()
        self.load_styles()
        self.update_account_button()
        
    def closeEvent(self, event):
        """Очищаем папку photo при закрытии приложения"""
        try:
            if os.path.exists(self.photo_dir):
                shutil.rmtree(self.photo_dir)
                print("Папка photo очищена")
        except Exception as e:
            print(f"Ошибка при очистке папки photo: {e}")
        event.accept()
        
    def load_styles(self):
        """Загружает стили из внешнего CSS файла"""
        try:
            css_file = os.path.join(os.path.dirname(__file__), "styles.css")
            with open(css_file, "r", encoding="utf-8") as file:
                css_content = file.read()
                self.setStyleSheet(css_content)
                QApplication.instance().setStyleSheet(css_content)
        except FileNotFoundError:
            # Стандартные стили с черным текстом
            standard_styles = """
            QMainWindow { background-color: white; }
            QWidget { background-color: white; color: black; }
            QLabel { color: black; }
            QLineEdit { color: black; background-color: white; border: 2px solid #4CAF50; border-radius: 6px; padding: 8px; }
            QPushButton { 
                background-color: #4CAF50; 
                color: white; 
                font-weight: bold; 
                border: none;
                padding: 10px;
                border-radius: 5px;
                min-width: 100px;
            }
            QPushButton:hover { background-color: #45a049; }
            QPushButton:pressed { background-color: #3d8b40; }
            QPushButton#redButton { background-color: #f44336; }
            QPushButton#redButton:hover { background-color: #da190b; }
            QPushButton#redButton:pressed { background-color: #b71c1c; }
            QTextEdit { color: black; background-color: white; }
            QTabWidget::pane { border: 2px solid #4CAF50; background-color: white; }
            QTabBar::tab { background-color: #E8F5E8; color: #2E7D32; padding: 8px 12px; }
            QTabBar::tab:selected { background-color: #4CAF50; color: white; }
            QComboBox { color: black; background-color: white; border: 2px solid #4CAF50; border-radius: 6px; padding: 8px; }
            QSpinBox { color: black; background-color: white; border: 2px solid #4CAF50; border-radius: 6px; padding: 8px; }
            QCheckBox { color: black; }
            QCheckBox::indicator { width: 15px; height: 15px; }
            QCheckBox::indicator:checked { background-color: #4CAF50; border: 1px solid #45a049; }
            QGroupBox { 
                font-weight: bold; 
                border: 2px solid #4CAF50; 
                border-radius: 5px; 
                margin-top: 10px; 
                padding-top: 10px; 
                background-color: #f9f9f9;
            }
            QGroupBox::title { 
                subcontrol-origin: margin; 
                left: 10px; 
                padding: 0 5px 0 5px; 
                color: #2E7D32;
            }
            QListWidget { 
                border: 2px solid #4CAF50; 
                border-radius: 5px; 
                background-color: white;
                color: black;
            }
            QListWidget::item { padding: 5px; }
            QListWidget::item:selected { background-color: #4CAF50; color: white; }
            QScrollArea { border: none; background-color: white; }
            """
            self.setStyleSheet(standard_styles)
            QApplication.instance().setStyleSheet(standard_styles)
        except Exception as e:
            print(f"Ошибка загрузки стилей: {e}")
        
    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Основной горизонтальный layout
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # Создаем сплиттер для разделения на две части
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Левая панель (управление файлами)
        left_panel = QWidget()
        left_panel.setObjectName("leftPanel")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(20, 20, 20, 20)
        
        # Область перетаскивания (ВЫШЕ кнопки)
        drop_label = QLabel("♻️Перетащите файлы или папки сюда")
        drop_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop_label.setObjectName("dropLabel")
        drop_label.setStyleSheet("""
            QLabel {
                background-color: #E8F5E8;
                border: 2px dashed #4CAF50;
                border-radius: 10px;
                padding: 40px;
                font-size: 16px;
                color: #2E7D32;
                font-weight: bold;
            }
        """)
        drop_label.setAcceptDrops(True)
        drop_label.dragEnterEvent = self.drag_enter_event
        drop_label.dropEvent = self.drop_event
        left_layout.addWidget(drop_label)
        
        # Кнопка выбора файлов (ПОД областью DnD)
        self.select_btn = QPushButton("📁 Выбрать файлы")
        self.select_btn.setObjectName("greenButton")
        self.select_btn.clicked.connect(self.select_files)
        left_layout.addWidget(self.select_btn)
        
        # Кнопка выбора папки
        self.select_folder_btn = QPushButton("📂 Выбрать папку")
        self.select_folder_btn.setObjectName("greenButton")
        self.select_folder_btn.clicked.connect(self.select_folder)
        left_layout.addWidget(self.select_folder_btn)
        
        # Кнопка сделать фото (ПОД кнопкой выбора папки)
        self.camera_btn = QPushButton("📷 Сделать фото")
        self.camera_btn.setObjectName("greenButton")
        self.camera_btn.clicked.connect(self.take_photo)
        left_layout.addWidget(self.camera_btn)
        
        # Список файлов (теперь это просто отображение)
        self.file_list_widget = QListWidget()
        self.file_list_widget.setObjectName("fileList")
        self.file_list_widget.itemSelectionChanged.connect(self.on_file_selected)
        left_layout.addWidget(self.file_list_widget)
        
        # Кнопки управления
        buttons_layout = QHBoxLayout()
        
        clear_btn = QPushButton("🗑Очистить список")
        clear_btn.setObjectName("greenButton")
        clear_btn.clicked.connect(self.clear_files)
        buttons_layout.addWidget(clear_btn)
        
        process_btn = QPushButton("☁️Отправить файлы в облако, получить отчет")
        process_btn.setObjectName("greenButton")
        process_btn.clicked.connect(self.process_files)
        buttons_layout.addWidget(process_btn)
        
        left_layout.addLayout(buttons_layout)
        
        # Кнопка Помощь под кнопками управления
        help_btn = QPushButton("❓ Помощь")
        help_btn.setObjectName("greenButton")
        help_btn.clicked.connect(self.show_help)
        left_layout.addWidget(help_btn)
        
        # Добавляем растягивающий элемент чтобы кнопки были сверху
        left_layout.addStretch()
        
        # Правая панель (предпросмотр)
        right_panel = QWidget()
        right_panel.setObjectName("rightPanel")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(20, 20, 20, 20)
        
        # Кнопка Аккаунт вверху справа
        self.account_btn = QPushButton("👤 Аккаунт")
        self.account_btn.setObjectName("accountButton")
        self.account_btn.clicked.connect(self.show_account_menu)
        right_layout.addWidget(self.account_btn)
        
        # Область для предпросмотра изображений
        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setObjectName("previewLabel")
        self.preview_label.setStyleSheet("""
            QLabel {
                background-color: #f5f5f5;
                border: 2px solid #4CAF50;
                border-radius: 10px;
                color: #666;
                font-size: 14px;
            }
        """)
        self.preview_label.setText("Здесь будет отображаться предпросмотр выбранного изображения или папки")
        self.preview_label.setScaledContents(False)
        right_layout.addWidget(self.preview_label)
        
        # Информация о файле/папке
        self.file_info_label = QLabel()
        self.file_info_label.setObjectName("fileInfoLabel")
        self.file_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.file_info_label.setStyleSheet("""
            QLabel {
                background-color: #E8F5E8;
                border: 1px solid #4CAF50;
                border-radius: 5px;
                padding: 10px;
                color: #2E7D32;
                font-size: 12px;
            }
        """)
        self.file_info_label.setText("Информация о файле или папке появится здесь")
        self.file_info_label.setWordWrap(True)
        right_layout.addWidget(self.file_info_label)
        
        # Добавляем панели в сплиттер
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        
        # Устанавливаем равное распределение (50/50)
        splitter.setSizes([self.width() // 2, self.width() // 2])
        
        # Запрещаем изменение размеров
        splitter.setChildrenCollapsible(False)
        
        main_layout.addWidget(splitter)
    
    def add_file_to_list(self, file_path):
        """Добавляет файл в массив и обновляет отображение"""
        if file_path not in self.files_list:
            self.files_list.append(file_path)
            self.update_file_list_display()
    
    def update_file_list_display(self):
        """Обновляет отображение списка файлов"""
        self.file_list_widget.clear()
        for file_path in self.files_list:
            item = QListWidgetItem(os.path.basename(file_path))
            item.setData(Qt.ItemDataRole.UserRole, file_path)
            self.file_list_widget.addItem(item)
    
    def get_selected_file(self):
        """Возвращает выбранный файл из списка"""
        current_item = self.file_list_widget.currentItem()
        if current_item:
            return current_item.data(Qt.ItemDataRole.UserRole)
        return None
        
    def update_account_button(self):
        """Обновляет текст кнопки аккаунта в зависимости от статуса"""
        if self.account_manager.current_account:
            username = self.account_manager.current_account
            self.account_btn.setText(f"👤 {username}")
        else:
            self.account_btn.setText("👤 Аккаунт")
    
    def show_account_menu(self):
        """Показывает меню аккаунта (вход/регистрация или управление)"""
        if self.account_manager.current_account:
            self.show_account_management()
        else:
            self.show_login_dialog()
    
    def show_login_dialog(self):
        """Показывает диалог входа/регистрации"""
        dialog = LoginDialog(self.account_manager, self)
        if dialog.exec():
            self.update_account_button()
            QMessageBox.information(self, "Успех", "Авторизация прошла успешно")
    
    def show_account_management(self):
        """Показывает меню управления аккаунтом"""
        dialog = AccountManagementDialog(self.account_manager, self)
        result = dialog.exec()
        
        if result == 1:  # Выйти
            self.update_account_button()
            QMessageBox.information(self, "Выход", "Вы вышли из аккаунта")
    
    def show_account_info(self):
        """Показывает информацию об аккаунте (для обратной совместимости)"""
        self.show_account_menu()
        
    def take_photo(self):
        """Открывает диалог для создания фото с камеры"""
        try:
            camera_dialog = CameraDialog(self)
            camera_dialog.exec()
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Не удалось запустить камеру: {str(e)}")
        
    def show_help(self):
        """Показывает справка по использованию приложения"""
        help_text = """
        <html>
        <body style="color: black; font-family: Arial; font-size: 14px;">
            <h3 style="color: black; margin-bottom: 15px;">📖 Справка по использованию приложения</h3>
            
            <p style="margin-bottom: 10px;">
                <b style="color: black;">👤 Система аккаунтов:</b><br>
                • Создайте аккаунт для сохранения истории и настроек<br>
                • Войдите в существующий аккаунт<br>
                • Ваши данные сохраняются в безопасной базе данных
            </p>
            
            <p style="margin-bottom: 10px;">
                <b style="color: black;">🌐 Облачные ключи:</b><br>
                • Cloud Access Key - ключ доступа к облачному хранилищу<br>
                • Cloud Secret Key - секретный ключ для доступа<br>
                • Telegram ID - для уведомлений и отчетов<br>
                • Все ключи можно обновить в настройках аккаунта
            </p>
            
            <p style="margin-bottom: 10px;">
                <b style="color: black;">📁 Добавление файлов:</b><br>
                • Перетащите файлы или папки в область слева<br>
                • Или используйте кнопку "Выбрать файлы"<br>
                • Или используйте кнопку "Выбрать папку"<br>
                • Или используйте кнопку "Сделать фото" для создания фото с камеры
            </p>
            
            <p style="margin-bottom: 10px;">
                <b style="color: black;">🖼️ Поддерживаемые форматы:</b><br>
                • Изображения: JPG, JPEG, PNG, GIF, BMP<br>
                • Архивы: ZIP, RAR, 7Z, TAR, GZ
            </p>
            
            <p style="margin-bottom: 10px;">
                <b style="color: black;">👀 Просмотр:</b><br>
                • Выберите файл в списке для предпросмотра<br>
                • Для изображений отображается миниатюра<br>
                • Для папок показывается статистика
            </p>
            
            <p style="margin-bottom: 10px;">
                <b style="color: black;">⚙️ Управление:</b><br>
                • "Очистить список" - удаляет все файлы<br>
                • "Отправить файлы в облако" - запускает обработку<br>
                • "Помощь" - показывает эту справку
            </p>
            
            <p style="margin-bottom: 10px;">
                <b style="color: black;">📷 Сделать фото:</b><br>
                • Запускает камеру для создания фотографий<br>
                • Фото автоматически добавляются в список файлов<br>
                • Можно выбрать область для обрезки<br>
                • Автосохранение через заданное время<br>
                • Серийная съемка нескольких фото подряд
            </p>
        </body>
        </html>
        """
        
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("Помощь")
        msg_box.setText(help_text)
        msg_box.exec()
        
    def drag_enter_event(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
    
    def drop_event(self, event: QDropEvent):
        for url in event.mimeData().urls():
            file_path = url.toLocalFile()
            if os.path.isdir(file_path):
                # Если это папка, добавляем все поддерживаемые файлы из нее
                self.add_files_from_folder(file_path)
                # Показываем информацию о папке
                self.show_folder_info(file_path)
            elif self.is_supported_file(file_path):
                # Копируем файл в папку photo
                photo_file_path = self.copy_file_to_photo(file_path)
                if photo_file_path:
                    self.add_file_to_list(photo_file_path)
                    # Если это изображение, сразу показываем предпросмотр
                    if self.is_image_file(photo_file_path):
                        self.show_image_preview(photo_file_path)
                    else:
                        self.show_file_info(photo_file_path)
            else:
                QMessageBox.warning(self, "Ошибка", f"Неподдерживаемый формат: {os.path.basename(file_path)}")
    
    def copy_file_to_photo(self, original_path):
        """Копирует файл в папку photo и возвращает новый путь"""
        try:
            filename = os.path.basename(original_path)
            photo_path = os.path.join(self.photo_dir, filename)
            
            # Если файл с таким именем уже существует, добавляем суффикс
            counter = 1
            base_name, extension = os.path.splitext(filename)
            while os.path.exists(photo_path):
                photo_path = os.path.join(self.photo_dir, f"{base_name}_{counter}{extension}")
                counter += 1
            
            shutil.copy2(original_path, photo_path)
            return photo_path
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Не удалось скопировать файл: {str(e)}")
            return None
    
    def add_files_from_folder(self, folder_path):
        """Добавляет все поддерживаемые файлы из папки"""
        supported_files = []
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                file_path = os.path.join(root, file)
                if self.is_supported_file(file_path):
                    supported_files.append(file_path)
        
        if supported_files:
            for file_path in supported_files:
                photo_file_path = self.copy_file_to_photo(file_path)
                if photo_file_path:
                    self.add_file_to_list(photo_file_path)
            
            QMessageBox.information(
                self, 
                "Папка добавлена", 
                f"Добавлено {len(supported_files)} файлов из папки: {os.path.basename(folder_path)}"
            )
        else:
            QMessageBox.warning(
                self, 
                "Папка пуста", 
                f"В папке '{os.path.basename(folder_path)}' нет поддерживаемых файлов"
            )
    
    def show_folder_info(self, folder_path):
        """Показывает информацию о папке"""
        total_size = 0
        file_count = 0
        image_count = 0
        archive_count = 0
        
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                file_path = os.path.join(root, file)
                if self.is_supported_file(file_path):
                    file_count += 1
                    total_size += os.path.getsize(file_path)
                    if self.is_image_file(file_path):
                        image_count += 1
                    elif self.is_archive_file(file_path):
                        archive_count += 1
        
        folder_info = f"📁 Папка: {os.path.basename(folder_path)}\n"
        folder_info += f"📊 Всего файлов: {file_count}\n"
        folder_info += f"🖼️ Изображений: {image_count}\n"
        folder_info += f"📦 Архивов: {archive_count}\n"
        folder_info += f"💾 Общий размер: {self.format_file_size(total_size)}\n"
        folder_info += f"📁 Полный путь: {folder_path}"
        
        self.preview_label.clear()
        self.preview_label.setText(f"📁 Папка: {os.path.basename(folder_path)}\n\nВыбрана папка с {file_count} файлами")
        self.file_info_label.setText(folder_info)
    
    def select_folder(self):
        """Выбор папки с файлами"""
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "Выберите папку",
            "",
            QFileDialog.Option.ShowDirsOnly
        )
        
        if folder_path:
            self.add_files_from_folder(folder_path)
            self.show_folder_info(folder_path)
    
    def on_file_selected(self):
        """Обработчик выбора файла в списке"""
        file_path = self.get_selected_file()
        if file_path:
            if os.path.isdir(file_path):
                self.show_folder_info(file_path)
            elif self.is_image_file(file_path):
                self.show_image_preview(file_path)
            else:
                self.show_file_info(file_path)
    
    def show_image_preview(self, file_path):
        """Показывает предпросмотр изображения"""
        try:
            pixmap = QPixmap(file_path)
            if not pixmap.isNull():
                # Масштабируем изображение чтобы оно поместилось в область предпросмотра
                scaled_pixmap = pixmap.scaled(
                    self.preview_label.width() - 40, 
                    self.preview_label.height() - 40,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                )
                self.preview_label.setPixmap(scaled_pixmap)
                self.update_file_info(file_path, "Изображение")
            else:
                self.preview_label.setText("Не удалось загрузить изображение")
                self.update_file_info(file_path, "Изображение (ошибка загрузки)")
        except Exception as e:
            self.preview_label.setText(f"Ошибка загрузки: {str(e)}")
            self.update_file_info(file_path, "Ошибка")
    
    def show_file_info(self, file_path):
        """Показывает информацию о файле (для не-изображений)"""
        self.preview_label.clear()
        self.preview_label.setText("📄 Файл\n\nПредпросмотр доступен только для изображений")
        self.update_file_info(file_path, self.get_file_type(file_path))
    
    def update_file_info(self, file_path, file_type):
        """Обновляет информацию о файле"""
        file_name = os.path.basename(file_path)
        file_size = os.path.getsize(file_path)
        file_info = f"📄 Файл: {file_name}\n"
        file_info += f"📝 Тип: {file_type}\n"
        file_info += f"💾 Размер: {self.format_file_size(file_size)}\n"
        file_info += f"📁 Путь: {file_path}"
        
        self.file_info_label.setText(file_info)
    
    def format_file_size(self, size_bytes):
        """Форматирует размер файла в читаемый вид"""
        for unit in ['Б', 'КБ', 'МБ', 'ГБ']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.1f} ТБ"
    
    def is_image_file(self, file_path):
        """Проверяет, является ли файл изображением"""
        image_extensions = ('.jpg', '.jpeg', '.png', '.gif', '.bmp')
        return file_path.lower().endswith(image_extensions)
    
    def is_archive_file(self, file_path):
        """Проверяет, является ли файл архивом"""
        archive_extensions = ('.zip', '.rar', '.7z', '.tar', '.gz')
        return file_path.lower().endswith(archive_extensions)
    
    def get_file_type(self, file_path):
        """Определяет тип файла"""
        ext = os.path.splitext(file_path)[1].lower()
        if ext in ['.jpg', '.jpeg', '.png', '.gif', '.bmp']:
            return "Изображение"
        elif ext in ['.zip', '.rar', '.7z', '.tar', '.gz']:
            return "Архив"
        else:
            return "Другой тип"
    
    def select_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Выберите файлы",
            "",
            "Все поддерживаемые (*.jpg *.jpeg *.png *.gif *.bmp *.zip *.rar *.7z *.tar *.gz);;"
            "Изображения (*.jpg *.jpeg *.png *.gif *.bmp);;"
            "Архивы (*.zip *.rar *.7z *.tar *.gz);;"
            "Все файлы (*.*)"
        )
        
        for file_path in files:
            if self.is_supported_file(file_path):
                photo_file_path = self.copy_file_to_photo(file_path)
                if photo_file_path:
                    self.add_file_to_list(photo_file_path)
    
    def is_supported_file(self, file_path):
        supported_extensions = (
            '.jpg', '.jpeg', '.png', '.gif', '.bmp',
            '.zip', '.rar', '.7z', '.tar', '.gz'
        )
        return file_path.lower().endswith(supported_extensions)
    
    def clear_files(self):
        """Очищает список файлов и удаляет их из папки photo"""
        try:
            # Удаляем все файлы из папки photo
            if os.path.exists(self.photo_dir):
                shutil.rmtree(self.photo_dir)
                os.makedirs(self.photo_dir, exist_ok=True)
            
            # Очищаем массив и отображение
            self.files_list.clear()
            self.file_list_widget.clear()
            self.preview_label.clear()
            self.preview_label.setText("Здесь будет отображаться предпросмотр выбранного изображения или папки")
            self.file_info_label.setText("Информация о файле или папке появится здесь")
            
            QMessageBox.information(self, "Успех", "Список файлов очищен")
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Не удалось очистить файлы: {str(e)}")
    
    def process_files(self):
        if not self.files_list:
            QMessageBox.information(self, "Информация", "Нет файлов для обработки")
            return
        
        # Получаем данные аккаунта для облачной загрузки
        account_data = self.account_manager.get_account_data()
        
        if account_data:
            cloud_access = account_data.get('cloud_access_key')
            cloud_secret = account_data.get('cloud_secret_key')
            telegram_id = account_data.get('telegram_id')
            
            if cloud_access and cloud_secret:
                QMessageBox.information(
                    self, 
                    "Облачная загрузка", 
                    f"Файлы будут загружены в облако с ключом: {cloud_access}\n"
                    f"Telegram уведомление будет отправлено на: {telegram_id or 'Не указан'}"
                )
            else:
                QMessageBox.warning(
                    self,
                    "Внимание",
                    "Cloud ключи не настроены. Настройте их в меню аккаунта для облачной загрузки."
                )
        
        else:
            QMessageBox.warning(
                self,
                "Внимание",
                "Вы не вошли в аккаунт. Войдите в аккаунт для обработки фотографий."
            )
            return
        # Получаем массив файлов для обработки
        files_to_process = self.files_list.copy()
        
        QMessageBox.information(
            self, 
            "Обработка", 
            f"Будет обработано {len(files_to_process)} файлов:\n" + 
            "\n".join([os.path.basename(f) for f in files_to_process[:5]]) + 
            ("\n..." if len(files_to_process) > 5 else "")
        ) 
          
        success_count = 0
        error_count = 0
        processed_files = []
       
        for file_path in files_to_process:
            try:
                # Анализируем фото
                result = analyse_photo_human(file_path)

                import telebot
                from config import BOT_TOKEN
                
                bot = telebot.TeleBot(BOT_TOKEN)
                
                try:
                    bot.send_message(account_data.get('telegram_id'), result)
                except Exception as e:
                    QMessageBox.warning(
                        self,
                        "Внимание",
                        "Ошибка отправки данных в Телеграм."
                    )
                
                # Создаем новое имя файла на основе результата
                original_name = os.path.basename(file_path)
                name_without_ext, ext = os.path.splitext(original_name)
                
                # Более безопасная очистка имени файла
                import re
                clean_result = re.sub(r'[^\w\s-]', '', result).strip()
                clean_result = re.sub(r'[-\s]+', '_', clean_result)
                
                # Ограничиваем длину имени файла
                if len(clean_result) > 50:
                    clean_result = clean_result[:50]
                
                # Формируем новое имя файла
                new_filename = f"analyzed_{clean_result}_{name_without_ext}{ext}"
                new_file_path = os.path.join(self.photo_dir, new_filename)


                
                # Убедимся, что имя файла уникально
                counter = 1
                while os.path.exists(new_file_path):
                    new_filename = f"analyzed_{clean_result}_{name_without_ext}_{counter}{ext}"
                    new_file_path = os.path.join(self.photo_dir, new_filename)
                    counter += 1
                
                # Копируем файл с новым именем (сохраняем оригинал)
                shutil.copy2(file_path, new_file_path)
                
                # Добавляем новый файл в список
                self.add_file_to_list(new_file_path)
                
                processed_files.append((original_name, new_filename))
                success_count += 1
                print(f"Успешно обработан: {original_name} -> {new_filename}")
                
                import boto3
                from pathlib import Path
                 
                # Конфигурация для Yandex Cloud
                YC_ACCESS_KEY_ID = account_data.get('cloud_access_key')       # Ключ доступа сервисного аккаунта
                YC_SECRET_ACCESS_KEY = account_data.get('cloud_secret_key')   # Секретный ключ сервисного аккаунта
                YC_BUCKET_NAME = 'prod-test'           # Имя вашего бакета
                YC_REGION = 'ru-central1'                     # Регион вашего бакета (например, ru-central1)
                YC_S3_ENDPOINT = 'https://storage.yandexcloud.net'
                 
                # Локальная папка с фотографиями и целевой префикс в S3
                LOCAL_PHOTO_DIR = new_file_path  # Замените на ваш путь
                S3_TARGET_PREFIX = 'default/'          # "Папка" в бакете
                 
                # Создание сессии и клиента S3 для Yandex Cloud
                session = boto3.session.Session()
                s3_client = session.client(
                    's3',
                    endpoint_url=YC_S3_ENDPOINT,
                    aws_access_key_id=YC_ACCESS_KEY_ID,
                    aws_secret_access_key=YC_SECRET_ACCESS_KEY,
                    region_name=YC_REGION
                )
                 
                try:
                    # Загрузка файла
                    with open(new_file_path, 'rb') as file:
                        s3_client.upload_fileobj(
                            file,
                            YC_BUCKET_NAME,
                            s3_key,
                            ExtraArgs={'ContentType': content_type}
                        )
                    print(f'✅ Успешно загружено: {s3_key}')
                    QMessageBox.warning(
                        self,
                        "Успех",
                        "Фотография успешно загружена в облачное хранилище"
                    )

                except Exception as e:
                    print(f'❌ Ошибка загрузки {new_file_path}: {str(e)}')
                    QMessageBox.warning(
                        self,
                        "Ошибка",
                        "Ошибка во время загрузки фотографии в облачное хранилище"
                    )



            except Exception as e:
                error_count += 1
                print(f"Ошибка обработки {file_path}: {e}")
                import traceback
                traceback.print_exc()
         
        # Показываем результаты
        result_msg = f"Обработка завершена:\nУспешно: {success_count}\nОшибок: {error_count}"
         
        if processed_files:
            rename_info = "\n\nСозданные файлы:\n"
            for old_name, new_name in processed_files:
                rename_info += f"{old_name} → {new_name}\n"
            result_msg += rename_info
         
        QMessageBox.information(self, "Результат", result_msg)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DragDropWindow()
    window.show()
    sys.exit(app.exec())
