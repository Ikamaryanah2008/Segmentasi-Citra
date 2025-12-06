import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk
from PIL import Image, ImageTk

# ---------- Variabel global ----------
original_img = None
current_result = None


# ---------- Utilitas tampil gambar ----------
def show_image_on_label(img, label, is_bgr=True, max_size=(420, 420)):
    if img is None:
        return

    if is_bgr:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = img

    pil_img = Image.fromarray(img_rgb)
    pil_img.thumbnail(max_size, Image.LANCZOS)

    photo = ImageTk.PhotoImage(pil_img)
    label.image = photo
    label.config(image=photo)


# ---------- Region Growing ----------
def region_growing(gray, seed, thresh=20):
    h, w = gray.shape
    mask = np.zeros_like(gray, np.uint8)
    visited = np.zeros_like(gray, bool)

    sy, sx = seed
    seed_val = int(gray[sy, sx])

    stack = [(sy, sx)]

    while stack:
        y, x = stack.pop()

        if y < 0 or y >= h or x < 0 or x >= w:
            continue
        if visited[y, x]:
            continue

        visited[y, x] = True

        if abs(int(gray[y, x]) - seed_val) <= thresh:
            mask[y, x] = 255

            for ny in range(y - 1, y + 2):
                for nx in range(x - 1, x + 2):
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                        stack.append((ny, nx))

    return mask


# ---------- Split & Merge ----------
def split_region(gray, x, y, w, h, min_size, var_thresh, regions):
    roi = gray[y:y+h, x:x+w]
    var = np.var(roi)

    if w <= min_size or h <= min_size or var <= var_thresh:
        regions.append((x, y, w, h, int(np.mean(roi))))
        return

    w2, h2 = w // 2, h // 2

    split_region(gray, x,       y,       w2,     h2,     min_size, var_thresh, regions)
    split_region(gray, x+w2,    y,       w-w2,   h2,     min_size, var_thresh, regions)
    split_region(gray, x,       y+h2,    w2,     h-h2,   min_size, var_thresh, regions)
    split_region(gray, x+w2,    y+h2,    w-w2,   h-h2,   min_size, var_thresh, regions)


def split_and_merge(gray, min_size=16, var_thresh=500):
    h, w = gray.shape
    regions = []
    split_region(gray, 0, 0, w, h, min_size, var_thresh, regions)

    result = np.zeros_like(gray, np.uint8)

    for x, y, ww, hh, val in regions:
        result[y:y+hh, x:x+ww] = val

    return result


# ---------- Load gambar ----------
def pilih_gambar():
    global original_img, current_result

    path = filedialog.askopenfilename(
        title="Pilih Gambar",
        filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp")]
    )

    if not path:
        return

    img = cv2.imread(path)
    if img is None:
        messagebox.showerror("Error", "Gagal membuka file gambar.")
        return

    original_img = img
    current_result = None

    show_image_on_label(original_img, lbl_original, is_bgr=True)
    lbl_result_text.config(text="Hasil: -")
    lbl_result.config(image='')

    # ------------ tampilkan info gambar baru --------------
    h, w, _ = original_img.shape
    lbl_info.config(text=f"Resolusi gambar: {w} x {h} px")


# ---------- Proses segmentasi ----------
def proses_metode():
    global original_img, current_result

    if original_img is None:
        messagebox.showwarning("Peringatan", "Silakan pilih gambar terlebih dahulu.")
        return

    metode = combo_metode.get()

    gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    # 1. Discontinuity - Canny
    if metode == "Discontinuity - Canny Edge":
        edges = cv2.Canny(gray, 100, 200)
        edges_color = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        current_result = edges_color
        lbl_result_text.config(text="Discontinuity - Canny Edge")
        show_image_on_label(current_result, lbl_result, is_bgr=True)

    # 2. Similarity - Threshold Otsu
    elif metode == "Similarity - Threshold (Otsu)":
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th_color = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
        current_result = th_color
        lbl_result_text.config(text="Similarity - Thresholding (Otsu)")
        show_image_on_label(current_result, lbl_result, is_bgr=True)

    # 3. Similarity - Region Growing
    elif metode == "Similarity - Region Growing":
        h, w = gray.shape
        seed = (h // 2, w // 2)

        mask = region_growing(gray, seed, thresh=25)

        hasil = original_img.copy()
        hasil[mask == 0] = 0

        current_result = hasil
        lbl_result_text.config(text="Similarity - Region Growing (warna objek)")
        show_image_on_label(current_result, lbl_result, is_bgr=True)

    # 4. Similarity - Split & Merge
    elif metode == "Similarity - Split & Merge":
        sm = split_and_merge(gray)
        sm_color = cv2.cvtColor(sm, cv2.COLOR_GRAY2BGR)
        current_result = sm_color
        lbl_result_text.config(text="Similarity - Split & Merge")
        show_image_on_label(current_result, lbl_result, is_bgr=True)

    # 5. Similarity - Clustering (K-Means)
    elif metode == "Similarity - Clustering (K-Means)":

        img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

        # Resize supaya cepat & aman
        h, w, _ = img_rgb.shape
        max_size = 320
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            img_rgb = cv2.resize(img_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        pixel_values = img_rgb.reshape((-1, 3)).astype(np.float32)

        K = 3
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                    25, 1.0)

        _, labels, centers = cv2.kmeans(pixel_values,
                                        K,
                                        None,
                                        criteria,
                                        3,
                                        cv2.KMEANS_RANDOM_CENTERS)

        centers = np.uint8(centers)
        segmented = centers[labels.flatten()]
        segmented_img = segmented.reshape(img_rgb.shape)

        current_result = segmented_img
        lbl_result_text.config(text="Similarity - Clustering (K-Means, K=3)")
        show_image_on_label(current_result, lbl_result, is_bgr=False)


# ---------- Reset ----------
def reset_gui():
    global original_img, current_result

    original_img = None
    current_result = None

    lbl_original.config(image='')
    lbl_result.config(image='')
    lbl_result_text.config(text="Hasil: -")
    lbl_info.config(text="Belum ada gambar dipilih")
    combo_metode.set("Discontinuity - Canny Edge")


# ---------- GUI ----------
root = tk.Tk()
root.title("Aplikasi Segmentasi Citra")
root.geometry("1050x640")
root.configure(bg="#f5f5fa")

style = ttk.Style()
style.theme_use("clam")

style.configure("TButton", padding=6, font=("Segoe UI", 10, "bold"), background="#e5e7fb")
style.map("TButton", background=[("active", "#d0d3ff")])
style.configure("TLabel", background="#f5f5fa", foreground="#1f2933", font=("Segoe UI", 10))

# Header
header_frame = tk.Frame(root, bg="#ffffff", bd=1, relief="solid")
header_frame.pack(fill=tk.X, padx=15, pady=(10, 5))

ttk.Label(header_frame,
          text="Metode Segmentasi Citra Digital",
          font=("Segoe UI Semibold", 14),
          background="#ffffff",
          foreground="#111827").pack(pady=(5, 0))

ttk.Label(header_frame,
          text="Discontinuity (Canny) & Similarity (Thresholding, Region Growing, Split & Merge, K-Means)",
          background="#ffffff",
          foreground="#4b5563",
          font=("Segoe UI", 9)).pack(pady=(0, 8))

# Panel kontrol
frame_top = tk.Frame(root, bg="#f5f5fa")
frame_top.pack(fill=tk.X, padx=15, pady=5)

control_card = tk.Frame(frame_top, bg="#ffffff", bd=1, relief="solid")
control_card.pack(fill=tk.X)

ttk.Button(control_card, text="Pilih Gambar", command=pilih_gambar).pack(side=tk.LEFT, padx=10, pady=8)

ttk.Label(control_card, text="Metode:", background="#ffffff").pack(side=tk.LEFT, padx=(5, 2))

combo_metode = ttk.Combobox(
    control_card,
    state="readonly",
    width=40,
    values=[
        "Discontinuity - Canny Edge",
        "Similarity - Threshold (Otsu)",
        "Similarity - Region Growing",
        "Similarity - Split & Merge",
        "Similarity - Clustering (K-Means)"
    ]
)
combo_metode.pack(side=tk.LEFT, padx=5)
combo_metode.set("Discontinuity - Canny Edge")

ttk.Button(control_card, text="Proses", command=proses_metode).pack(side=tk.LEFT, padx=5)
ttk.Button(control_card, text="Reset", command=reset_gui).pack(side=tk.LEFT, padx=5)

lbl_info = ttk.Label(control_card,
                     text="Belum ada gambar dipilih",
                     background="#ffffff",
                     foreground="#6b7280")
lbl_info.pack(side=tk.LEFT, padx=10)

# Panel gambar
frame_mid = tk.Frame(root, bg="#f5f5fa")
frame_mid.pack(fill=tk.BOTH, expand=True, padx=15, pady=(5, 15))

# Card kiri (citra asli)
card_left = tk.Frame(frame_mid, bg="#ffffff", bd=1, relief="solid")
card_left.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=(0, 7))

ttk.Label(card_left,
          text="Citra Asli",
          background="#ffffff",
          font=("Segoe UI Semibold", 11)).pack(pady=(6, 2))

lbl_original = tk.Label(card_left, bg="#f3f4ff")
lbl_original.pack(expand=True, fill=tk.BOTH, padx=8, pady=8)

# Card kanan (hasil)
card_right = tk.Frame(frame_mid, bg="#ffffff", bd=1, relief="solid")
card_right.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=(7, 0))

lbl_result_text = ttk.Label(card_right,
                            text="Hasil: -",
                            background="#ffffff",
                            font=("Segoe UI Semibold", 11))
lbl_result_text.pack(pady=(6, 2))

lbl_result = tk.Label(card_right, bg="#f3f4ff")
lbl_result.pack(expand=True, fill=tk.BOTH, padx=8, pady=8)

root.mainloop()
