import cv2
import numpy as np
import matplotlib.pyplot as plt
img = cv2.imread('test_image.jpg', 0)
if img is None:
    raise ValueError("请检查图像路径是否正确！")
sigma = 1.4
img_gauss = cv2.GaussianBlur(img, (5, 5), sigmaX=sigma)
I_x = cv2.Sobel(img_gauss, cv2.CV_64F, dx=1, dy=0, ksize=3)
I_y = cv2.Sobel(img_gauss, cv2.CV_64F, dx=0, dy=1, ksize=3)
grad_mag = np.sqrt(I_x**2 + I_y**2)
grad_mag = cv2.normalize(grad_mag, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
grad_dir = np.arctan2(I_y, I_x) * (180 / np.pi)
grad_dir[grad_dir < 0] += 180

def non_max_suppression(mag, dir):
    h, w = mag.shape
    nms_result = np.zeros_like(mag)
    for i in range(1, h-1):
        for j in range(1, w-1):
            angle = dir[i, j]
            if (0 <= angle < 22.5) or (157.5 <= angle <= 180):
                neighbors = (mag[i, j-1], mag[i, j+1])
            elif 22.5 <= angle < 67.5:
                neighbors = (mag[i-1, j-1], mag[i+1, j+1])
            elif 67.5 <= angle < 112.5:
                neighbors = (mag[i-1, j], mag[i+1, j])
            else:
                neighbors = (mag[i-1, j+1], mag[i+1, j-1])
            if mag[i, j] >= max(neighbors):
                nms_result[i, j] = mag[i, j]
    return nms_result

img_nms = non_max_suppression(grad_mag, grad_dir)

def double_threshold(nms_img, low_thresh, high_thresh):
    h, w = nms_img.shape
    edge_result = np.zeros_like(nms_img)
    strong_edges = (nms_img >= high_thresh)
    weak_edges = (nms_img >= low_thresh) & (nms_img < high_thresh)
    edge_result[strong_edges] = 255
    for i in range(1, h-1):
        for j in range(1, w-1):
            if weak_edges[i, j]:
                if np.any(edge_result[i-1:i+2, j-1:j+2] == 255):
                    edge_result[i, j] = 255
    return edge_result

low_thresh = 20
high_thresh = 60
img_canny = double_threshold(img_nms, low_thresh, high_thresh)

plt.figure(figsize=(15, 10))
plt.subplot(231), plt.imshow(img, cmap='gray'), plt.title('原始图像'), plt.axis('off')
plt.subplot(232), plt.imshow(img_gauss, cmap='gray'), plt.title('高斯滤波后'), plt.axis('off')
plt.subplot(233), plt.imshow(grad_mag, cmap='gray'), plt.title('梯度幅度图'), plt.axis('off')
plt.subplot(234), plt.imshow(img_nms, cmap='gray'), plt.title('非极大值抑制后'), plt.axis('off')
plt.subplot(235), plt.imshow(img_canny, cmap='gray'), plt.title('Canny边缘结果'), plt.axis('off')
plt.tight_layout()
plt.show()