import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageFilter
import os
import numpy as np
from math import *

# ======================== ФУНКЦИИ ОБРАБОТКИ (ПЕРЕИМЕНОВАНЫ) ========================


def fx_gaussian_blur(image, r: float):
    """
    Размытие по Гауссу (Gaussian Blur) через NumPy.
    r — радиус размытия (0–10).
    """
    # Проверка и ограничение диапазона
    r = float(np.clip(r, 0.0, 10.0))
    if r < 0.5:
        return image  # без заметного размытия

    # Преобразуем изображение в float32 NumPy массив
    arr = np.array(image, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]  # grayscale → 3D

    h, w, c = arr.shape

    # === Шаг 1. Создаём одномерное ядро Гаусса ===
    sigma = r / 3.0  # стандартное отклонение
    radius = ceil(r)
    kernel = np.array([exp(-x**2 / (2 * sigma**2)) for x in range(-radius, radius + 1)], dtype=np.float32)
    kernel /= np.sum(kernel)  # нормализация, чтобы сумма = 1

    # === Шаг 2. Горизонтальный проход ===
    padded_h = np.pad(arr, ((0, 0), (radius, radius), (0, 0)), mode='edge')
    horiz = np.zeros_like(arr)
    for y in range(h):
        for x in range(w):
            horiz[y, x] = np.sum(padded_h[y, x:x + 2 * radius + 1] * kernel[:, None], axis=0)

    # === Шаг 3. Вертикальный проход ===
    padded_v = np.pad(horiz, ((radius, radius), (0, 0), (0, 0)), mode='edge')
    result = np.zeros_like(arr)
    for y in range(h):
        for x in range(w):
            result[y, x] = np.sum(padded_v[y:y + 2 * radius + 1, x] * kernel[:, None], axis=0)

    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))


def fx_adjust_contrast(image, factor: float):
    """Контрастность: растягиваем/сжимаем значения относительно среднего."""
    if factor == 1.0:
        return image
    arr = np.array(image, dtype=np.float32)
    mean = np.mean(arr)
    arr = (arr - mean) * factor + mean
    arr = np.clip(arr, 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def fx_adjust_brightness(image, factor: float):
    """Яркость: умножаем пиксели на коэффициент."""
    if factor == 1.0:
        return image
    arr = np.array(image, dtype=np.float32)
    arr *= factor
    arr = np.clip(arr, 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def fx_grayscale_mix(image, level: float):
    """Смешивание с оттенками серого: 0 — цвет, 1 — полностью серое."""
    if level == 0.0:
        return image
    arr = np.array(image, dtype=np.float32)
    if arr.ndim == 3:
        gray = np.dot(arr[..., :3], [0.299, 0.587, 0.114])
        gray3 = np.stack([gray, gray, gray], axis=-1)
        mixed = arr * (1 - level) + gray3 * level
        mixed = np.clip(mixed, 0, 255)
        return Image.fromarray(mixed.astype(np.uint8))
    return image


def fx_invert_colors(image):
    """Инверсия цветов."""
    arr = 255 - np.array(image, dtype=np.float32)
    return Image.fromarray(arr.astype(np.uint8))


def util_fit_image(image, max_size=(520, 520)):
    """Вписать изображение в указанный размер с сохранением пропорций."""
    image.thumbnail(max_size, Image.LANCZOS)
    return image


# ======================== КЛАСС ПРИЛОЖЕНИЯ ========================

class ImageFilterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Photo Lab — редактор фильтров")
        self.root.geometry("1100x750")
        self.root.minsize(900, 650)

        # состояние
        self.img_folder = "img"
        if os.path.exists(self.img_folder):
            self.image_files = [
                os.path.join(self.img_folder, f)
                for f in os.listdir(self.img_folder)
                if f.lower().endswith(('png', 'jpg', 'jpeg'))
            ]
        else:
            self.image_files = []
        self.current_img_index = 0
        self.original_image = None
        self.current_filtered_image = None

        # === сетка корня
        self.root.rowconfigure(0, weight=0)  # toolbar
        self.root.rowconfigure(1, weight=1)  # main
        self.root.columnconfigure(0, weight=1)

        # === верхний тулбар (кнопки)
        toolbar = tk.Frame(self.root, bd=0, padx=10, pady=8)
        toolbar.grid(row=0, column=0, sticky="ew")
        tk.Button(toolbar, text="Открыть изображение", command=self.load_image).pack(side="left", padx=(0, 8))
        tk.Button(toolbar, text="Сброс", command=self.reset_sliders).pack(side="left", padx=(0, 8))
        tk.Button(toolbar, text="Сохранить", command=self.save_filtered_image).pack(side="left")

        # === основной контейнер
        main = tk.Frame(self.root)
        main.grid(row=1, column=0, sticky="nsew")
        main.columnconfigure(0, weight=0)  # sidebar
        main.columnconfigure(1, weight=1)  # previews
        main.rowconfigure(0, weight=1)

        # === левая боковая панель (управление)
        sidebar = tk.Frame(main, width=320, bd=1, relief="groove", padx=12, pady=12)
        sidebar.grid(row=0, column=0, sticky="ns")
        sidebar.grid_propagate(False)
        for r in range(20):
            sidebar.rowconfigure(r, weight=0)
        sidebar.columnconfigure(0, weight=1)

        # переменные
        self.contrast_var = tk.DoubleVar(value=1.0)
        self.brightness_var = tk.DoubleVar(value=1.0)
        self.blur_var = tk.DoubleVar(value=0.0)
        self.gray_var = tk.DoubleVar(value=0.0)
        self.invert_var = tk.BooleanVar(value=False)

        # Группа: Тон и контраст
        section1 = tk.LabelFrame(sidebar, text="Тон и контраст")
        section1.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        section1.columnconfigure(0, weight=1)

        tk.Label(section1, text="Контрастность").grid(row=0, column=0, sticky="w")
        tk.Scale(section1, from_=0.0, to=3.0, resolution=0.1, orient="horizontal",
                 variable=self.contrast_var, command=self.apply_filters).grid(row=1, column=0, sticky="ew")

        tk.Label(section1, text="Яркость").grid(row=2, column=0, sticky="w", pady=(8, 0))
        tk.Scale(section1, from_=0.0, to=3.0, resolution=0.1, orient="horizontal",
                 variable=self.brightness_var, command=self.apply_filters).grid(row=3, column=0, sticky="ew")

        # Группа: Эффекты
        section2 = tk.LabelFrame(sidebar, text="Эффекты")
        section2.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        section2.columnconfigure(0, weight=1)

        tk.Label(section2, text="Серый (смешивание)").grid(row=0, column=0, sticky="w")
        tk.Scale(section2, from_=0.0, to=1.0, resolution=0.01, orient="horizontal",
                 variable=self.gray_var, command=self.apply_filters).grid(row=1, column=0, sticky="ew")

        tk.Label(section2, text="Блюр").grid(row=2, column=0, sticky="w", pady=(8, 0))
        tk.Scale(section2, from_=0.0, to=10.0, resolution=0.5, orient="horizontal",
                 variable=self.blur_var, command=self.apply_filters).grid(row=3, column=0, sticky="ew")

        tk.Checkbutton(section2, text="Инверсия цветов", variable=self.invert_var,
                       command=self.apply_filters).grid(row=4, column=0, sticky="w", pady=(8, 0))

        # === правая часть: предпросмотры (оригинал сверху, результат снизу)
        previews = tk.Frame(main)
        previews.grid(row=0, column=1, sticky="nsew", padx=12, pady=12)
        previews.columnconfigure(0, weight=1)
        previews.rowconfigure(0, weight=1)
        previews.rowconfigure(1, weight=1)

        # Оригинал
        orig_frame = tk.LabelFrame(previews, text="Оригинал")
        orig_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 10))
        orig_frame.rowconfigure(0, weight=1)
        orig_frame.columnconfigure(0, weight=1)
        self.original_label = tk.Label(orig_frame, bg="#ddd")
        self.original_label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        # Результат
        filt_frame = tk.LabelFrame(previews, text="С результатом фильтров")
        filt_frame.grid(row=1, column=0, sticky="nsew")
        filt_frame.rowconfigure(0, weight=1)
        filt_frame.columnconfigure(0, weight=1)
        self.filtered_label = tk.Label(filt_frame, bg="#ddd")
        self.filtered_label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        # Загрузка первого изображения (если есть в img/)
        if self.image_files:
            self.load_current_image()

    # ======================== МЕТОДЫ ========================

    def load_current_image(self):
        path = self.image_files[self.current_img_index]
        self.original_image = util_fit_image(Image.open(path))
        self.display_image(self.original_image, self.original_label)
        self.current_filtered_image = self.original_image.copy()
        self.display_image(self.current_filtered_image, self.filtered_label)

    def display_image(self, img, label_widget):
        img_tk = ImageTk.PhotoImage(img)
        label_widget.config(image=img_tk)
        label_widget.image = img_tk  # удерживаем ссылку

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Изображения", "*.png *.jpg *.jpeg")])
        if path:
            self.original_image = util_fit_image(Image.open(path))
            self.display_image(self.original_image, self.original_label)
            self.current_filtered_image = self.original_image.copy()
            self.apply_filters()

    def apply_filters(self, *args):
        if not self.original_image:
            return

        img = self.original_image.copy()

        # Яркость
        b = self.brightness_var.get()
        if b != 1.0:
            img = fx_adjust_brightness(img, b)

        # Контраст
        c = self.contrast_var.get()
        if c != 1.0:
            img = fx_adjust_contrast(img, c)

        # Серый (смешивание)
        g = self.gray_var.get()
        if g > 0:
            img = fx_grayscale_mix(img, g)

        # Блюр
        r = self.blur_var.get()
        if r > 0:
            img = fx_gaussian_blur(img, r)

        # Инверсия
        if self.invert_var.get():
            img = fx_invert_colors(img)

        self.current_filtered_image = img
        self.display_image(self.current_filtered_image, self.filtered_label)

    def reset_sliders(self):
        self.contrast_var.set(1.0)
        self.brightness_var.set(1.0)
        self.blur_var.set(0.0)
        self.gray_var.set(0.0)
        self.invert_var.set(False)
        if self.original_image:
            # показать исходник в результате
            self.display_image(self.original_image, self.filtered_label)

    def save_filtered_image(self):
        if not self.current_filtered_image:
            messagebox.showwarning("Ошибка", "Нет изображения для сохранения!")
            return

        c = round(self.contrast_var.get(), 1)
        b = round(self.brightness_var.get(), 1)
        bl = round(self.blur_var.get(), 1)
        g = round(self.gray_var.get(), 2)
        inv = "ON" if self.invert_var.get() else "OFF"

        base = f"filtered_c{c}_b{b}_blur{bl}_gray{g}_inv{inv}"
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("Все файлы", "*.*")],
            initialfile=base,
            title="Сохранить изображение"
        )
        if file_path:
            try:
                self.current_filtered_image.save(file_path)
                messagebox.showinfo("Успех", f"Изображение сохранено:\n{file_path}")
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось сохранить изображение:\n{e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageFilterApp(root)
    root.mainloop()
