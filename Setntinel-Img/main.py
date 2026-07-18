import cv2
import numpy as np
import torch
import kornia as K
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import rasterio
from rasterio.plot import reshape_as_image
import argparse
from pathlib import Path


def preprocess_image(image_path: str, target_size: tuple = (1080, 1080)):
    """Чтение сырых гео-данных через rasterio и подготовка тензора."""
    with rasterio.open(image_path) as src:
        img = reshape_as_image(src.read())
        
    if img.dtype == np.uint16:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
    if len(img.shape) >= 3:
        img_rgb = img[:, :, :3]
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    else:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        img_gray = img
        
    orig_h, orig_w = img_gray.shape[:2] 
    img_resized = cv2.resize(img_gray, target_size, interpolation=cv2.INTER_LINEAR)
    
    tensor = K.image_to_tensor(img_resized, keepdim=False).float() / 255.0
    
    return tensor, img_rgb, (orig_w, orig_h)

def draw_matches_plt(img1, img2, kpts1, kpts2, inliers):
    """Отрисовка совпадений через Matplotlib в цвете."""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1:w1+w2] = img2
    
    plt.figure(figsize=(20, 10))
    plt.imshow(canvas)
    plt.axis("off")

    pt1_x, pt1_y = kpts1[:, 0], kpts1[:, 1]
    pt2_x, pt2_y = kpts2[:, 0] + w1, kpts2[:, 1]
    plt.scatter(np.concatenate([pt1_x, pt2_x]),
                np.concatenate([pt1_y, pt2_y]),
                color="blue", s=15, alpha=0.6, zorder=5)
    
    lines_outliers = [[(pt1_x[i], pt1_y[i]), (pt2_x[i], pt2_y[i])] for i in range(len(inliers)) if not inliers[i]]
    lines_inliers = [[(pt1_x[i], pt1_y[i]), (pt2_x[i], pt2_y[i])] for i in range(len(inliers)) if inliers[i]]
    
    if lines_outliers:
        lc_out = LineCollection(lines_outliers, colors="crimson", alpha=0.3, linewidths=0.5, zorder=3)
        plt.gca().add_collection(lc_out)
        
    if lines_inliers:
        lc_in = LineCollection(lines_inliers, colors="lime", alpha=0.7, linewidths=1.0, zorder=4)
        plt.gca().add_collection(lc_in)
        
    plt.title(f"LoFTR Matching: {np.sum(inliers)} Inliers / {len(inliers)} Total Matches", fontsize=16)
    plt.tight_layout()
    plt.show()

def match_images(img1_path: str, img2_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Запуск инференса на устройстве: {device}")
    
    target_size = (1080, 1080)
    
    t1, img1_orig, orig_size1 = preprocess_image(img1_path, target_size)
    t2, img2_orig, orig_size2 = preprocess_image(img2_path, target_size)
    
    t1, t2 = t1.to(device), t2.to(device)
    
    loftr = K.feature.LoFTR(pretrained="outdoor").to(device)
    loftr.eval()
    
    with torch.inference_mode():
        correspondences = loftr({"image0": t1, "image1": t2})
        
    mkpts1 = correspondences["keypoints0"].cpu().numpy()
    mkpts2 = correspondences["keypoints1"].cpu().numpy()
    
    if len(mkpts1) < 4:
        print(f"[WARN] Недостаточно совпадений: {len(mkpts1)}. Требуется хотя бы 4.")
        return
    
    mkpts1[:, 0] *= orig_size1[0] / target_size[0]
    mkpts1[:, 1] *= orig_size1[1] / target_size[1]
    mkpts2[:, 0] *= orig_size2[0] / target_size[0]
    mkpts2[:, 1] *= orig_size2[1] / target_size[1]
    
    _, inliers = cv2.findHomography(mkpts1, mkpts2, cv2.USAC_MAGSAC, 5.0)
    
    if inliers is None:
        print("[ERROR] Не удалось вычислить матрицу гомографии.")
        return
        
    inliers_bool = inliers.ravel().astype(bool)
    
    total = len(inliers_bool)
    correct = int(np.sum(inliers_bool))
    print("\n--- Статистика совпадений ---")
    print(f"Всего гипотез: {total}")
    print(f"Верных (Inliers): {correct}")
    print(f"Неверных (Outliers): {total - correct}")
    print(f"Процент верных гипотез: {(correct / total) * 100:.2f}%\n")
    
    draw_matches_plt(img1_orig, img2_orig, mkpts1, mkpts2, inliers_bool)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sentinel-2 Image Matching with LoFTR")
    parser.add_argument("--img1", type=str, help="Путь к первому снимку")
    parser.add_argument("--img2", type=str, help="Путь ко второму снимку")
    args = parser.parse_args()

    path1 = args.img1 or input("Введите путь к первому снимку: ").strip()
    path2 = args.img2 or input("Введите путь ко второму снимку: ").strip()

    path1 = path1.strip("\"'")
    path2 = path2.strip("\"'")

    if Path(path1).exists() and Path(path2).exists():
        match_images(path1, path2)
    else:
        print("[ERROR] Один или оба файла не найдены. Проверьте правильность путей.")