import cv2
import numpy as np
import os

# ==============================
# Folder Dataset dan Hasil
# ==============================
input_folder = "dataset"

output_folders = {
    "grayscale": "hasil/grayscale",
    "biner": "hasil/biner",

    "histogram": "hasil/histogram",
    "contrast_stretching": "hasil/contrast_stretching",
    "brightness": "hasil/brightness",
    "sharpening": "hasil/sharpening",

    "mean_filter": "hasil/mean_filter",
    "median_filter": "hasil/median_filter",
    "gaussian_filter": "hasil/gaussian_filter",

    "sobel": "hasil/sobel",
    "canny": "hasil/canny",

    "threshold": "hasil/threshold",
    "kmeans": "hasil/kmeans"
}

# Membuat folder hasil jika belum ada
for folder in output_folders.values():
    os.makedirs(folder, exist_ok=True)

# ==============================
# Proses Semua Gambar
# ==============================
for filename in os.listdir(input_folder):

    if filename.lower().endswith((".jpg", ".jpeg", ".png")):

        image_path = os.path.join(input_folder, filename)

        img = cv2.imread(image_path)

        if img is None:
            print(f"Gagal membaca {filename}")
            continue

        print(f"Memproses: {filename}")

        # =====================================
        # 1. RGB ke Grayscale
        # =====================================
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        cv2.imwrite(
            os.path.join(output_folders["grayscale"], filename),
            gray
        )

        # =====================================
        # 2. RGB ke Biner
        # =====================================
        _, binary = cv2.threshold(
            gray,
            127,
            255,
            cv2.THRESH_BINARY
        )

        cv2.imwrite(
            os.path.join(output_folders["biner"], filename),
            binary
        )

        # =====================================
        # 3. Histogram Equalization
        # =====================================
        hist_eq = cv2.equalizeHist(gray)

        cv2.imwrite(
            os.path.join(output_folders["histogram"], filename),
            hist_eq
        )

        # =====================================
        # 4. Contrast Stretching
        # =====================================
        contrast = cv2.normalize(
            gray,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        cv2.imwrite(
            os.path.join(output_folders["contrast_stretching"], filename),
            contrast
        )

        # =====================================
        # 5. Brightness Adjustment
        # =====================================
        brightness = cv2.convertScaleAbs(
            img,
            alpha=1.0,
            beta=50
        )

        cv2.imwrite(
            os.path.join(output_folders["brightness"], filename),
            brightness
        )

        # =====================================
        # 6. Sharpening
        # =====================================
        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])

        sharpen = cv2.filter2D(
            img,
            -1,
            kernel
        )

        cv2.imwrite(
            os.path.join(output_folders["sharpening"], filename),
            sharpen
        )

        # =====================================
        # 7. Mean Filter
        # =====================================
        mean = cv2.blur(img, (5, 5))

        cv2.imwrite(
            os.path.join(output_folders["mean_filter"], filename),
            mean
        )

        # =====================================
        # 8. Median Filter
        # =====================================
        median = cv2.medianBlur(img, 5)

        cv2.imwrite(
            os.path.join(output_folders["median_filter"], filename),
            median
        )

        # =====================================
        # 9. Gaussian Filter
        # =====================================
        gaussian = cv2.GaussianBlur(
            img,
            (5, 5),
            0
        )

        cv2.imwrite(
            os.path.join(output_folders["gaussian_filter"], filename),
            gaussian
        )

        # =====================================
        # 10. Sobel Edge Detection
        # =====================================
        sobel_x = cv2.Sobel(
            gray,
            cv2.CV_64F,
            1,
            0,
            ksize=3
        )

        sobel_y = cv2.Sobel(
            gray,
            cv2.CV_64F,
            0,
            1,
            ksize=3
        )

        sobel = cv2.magnitude(
            sobel_x,
            sobel_y
        )

        sobel = cv2.convertScaleAbs(sobel)

        cv2.imwrite(
            os.path.join(output_folders["sobel"], filename),
            sobel
        )

        # =====================================
        # 11. Canny Edge Detection
        # =====================================
        canny = cv2.Canny(
            gray,
            100,
            200
        )

        cv2.imwrite(
            os.path.join(output_folders["canny"], filename),
            canny
        )

        # =====================================
        # 12. Thresholding
        # =====================================
        _, thresh = cv2.threshold(
            gray,
            120,
            255,
            cv2.THRESH_BINARY
        )

        cv2.imwrite(
            os.path.join(output_folders["threshold"], filename),
            thresh
        )

        # =====================================
        # 13. K-Means Segmentation
        # =====================================
        rgb = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        pixel_values = rgb.reshape((-1, 3))
        pixel_values = np.float32(pixel_values)

        criteria = (
            cv2.TERM_CRITERIA_EPS +
            cv2.TERM_CRITERIA_MAX_ITER,
            100,
            0.2
        )

        k = 3

        _, labels, centers = cv2.kmeans(
            pixel_values,
            k,
            None,
            criteria,
            10,
            cv2.KMEANS_RANDOM_CENTERS
        )

        centers = np.uint8(centers)

        segmented_data = centers[labels.flatten()]

        segmented_image = segmented_data.reshape(
            rgb.shape
        )

        segmented_bgr = cv2.cvtColor(
            segmented_image,
            cv2.COLOR_RGB2BGR
        )

        cv2.imwrite(
            os.path.join(output_folders["kmeans"], filename),
            segmented_bgr
        )

print("\n===================================")
print("SEMUA GAMBAR BERHASIL DIPROSES")
print("Hasil tersimpan di folder 'hasil'")
print("===================================")