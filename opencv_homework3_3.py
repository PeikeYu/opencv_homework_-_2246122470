import cv2
import numpy as np
import matplotlib.pyplot as plt
img = cv2.imread('test_image.jpg', 0)
if img is None:
    raise ValueError("图像路径错误，请检查！")
img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
sigma1 = 0.5
img_gauss = cv2.GaussianBlur(img, (3, 3), sigmaX=sigma1)
Ix = cv2.Sobel(img_gauss, cv2.CV_64F, dx=1, dy=0, ksize=3)
Iy = cv2.Sobel(img_gauss, cv2.CV_64F, dx=0, dy=1, ksize=3)
Ix2 = Ix ** 2
Iy2 = Iy ** 2
Ixy = Ix * Iy
sigma2 = 1.5
Ix2_gauss = cv2.GaussianBlur(Ix2, (5, 5), sigmaX=sigma2)
Iy2_gauss = cv2.GaussianBlur(Iy2, (5, 5), sigmaX=sigma2)
Ixy_gauss = cv2.GaussianBlur(Ixy, (5, 5), sigmaX=sigma2)
alpha = 0.04
det_M = Ix2_gauss * Iy2_gauss - Ixy_gauss ** 2
trace_M = Ix2_gauss + Iy2_gauss
R = det_M - alpha * (trace_M ** 2)
T = 0.01 * R.max()
candidate_corners = (R > T)
def non_max_suppression(response, window_size=3):
    h, w = response.shape
    nms_result = np.zeros_like(response)
    pad = window_size // 2
    padded_R = cv2.copyMakeBorder(response, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    for i in range(h):
        for j in range(w):
            window_max = np.max(padded_R[i:i+window_size, j:j+window_size])
            if response[i, j] == window_max and response[i, j] > T:
                nms_result[i, j] = 255
    return nms_result
nms_corners = non_max_suppression(R)
corners_y, corners_x = np.where(nms_corners == 255)
for x, y in zip(corners_x, corners_y):
    cv2.circle(img_rgb, (x, y), 2, (0, 0, 255), -1)
def harris_with_window(window_size):
    Ix2_g = cv2.GaussianBlur(Ix2, (window_size, window_size), sigmaX=sigma2)
    Iy2_g = cv2.GaussianBlur(Iy2, (window_size, window_size), sigmaX=sigma2)
    Ixy_g = cv2.GaussianBlur(Ixy, (window_size, window_size), sigmaX=sigma2)
    det = Ix2_g * Iy2_g - Ixy_g**2
    trace = Ix2_g + Iy2_g
    R_win = det - alpha * trace**2
    nms_win = non_max_suppression(R_win, window_size)
    img_win = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    y, x = np.where(nms_win == 255)
    for xi, yi in zip(x, y):
        cv2.circle(img_win, (xi, yi), 2, (0, 0, 255), -1)
    return img_win
img_win3 = harris_with_window(3)
img_win5 = harris_with_window(5)
img_win7 = harris_with_window(7)
plt.figure(figsize=(18, 12))
plt.subplot(231), plt.imshow(img, cmap='gray'), plt.title('原始图像'), plt.axis('off')
plt.subplot(232), plt.imshow(img_gauss, cmap='gray'), plt.title('高斯滤波后'), plt.axis('off')
plt.subplot(233), plt.imshow(R, cmap='gray'), plt.title('响应函数R'), plt.axis('off')
plt.subplot(234), plt.imshow(nms_corners, cmap='gray'), plt.title('NMS后候选角点'), plt.axis('off')
plt.subplot(235), plt.imshow(cv2.cvtColor(img_rgb, cv2.COLOR_BGR2RGB)), plt.title('最终角点检测结果'), plt.axis('off')
plt.subplot(236), plt.imshow(cv2.cvtColor(img_win7, cv2.COLOR_BGR2RGB)), plt.title('窗口大小7的结果'), plt.axis('off')
plt.figure(figsize=(15, 5))
plt.subplot(131), plt.imshow(cv2.cvtColor(img_win3, cv2.COLOR_BGR2RGB)), plt.title('窗口大小3'), plt.axis('off')
plt.subplot(132), plt.imshow(cv2.cvtColor(img_win5, cv2.COLOR_BGR2RGB)), plt.title('窗口大小5'), plt.axis('off')
plt.subplot(133), plt.imshow(cv2.cvtColor(img_win7, cv2.COLOR_BGR2RGB)), plt.title('窗口大小7'), plt.axis('off')
plt.tight_layout()
plt.show()