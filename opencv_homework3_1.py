import cv2
import numpy as np
import matplotlib.pyplot as plt
img = cv2.imread('test_image.jpg', 0)
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
def convolve(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    pad = kh // 2
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    result = np.zeros_like(image, dtype=np.float32)
    for i in range(h):
        for j in range(w):
            result[i, j] = np.sum(padded[i:i+kh, j:j+kw] * kernel)
    return result
grad_x = convolve(img, sobel_x)
grad_y = convolve(img, sobel_y)
grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
grad_magnitude = cv2.normalize(grad_magnitude, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
plt.figure(figsize=(12, 6))
plt.subplot(131), plt.imshow(img, cmap='gray'), plt.title('原始图像'), plt.axis('off')
plt.subplot(132), plt.imshow(grad_x, cmap='gray'), plt.title('Sobel X方向梯度'), plt.axis('off')
plt.subplot(133), plt.imshow(grad_magnitude, cmap='gray'), plt.title('Sobel梯度幅度'), plt.axis('off')
plt.tight_layout()
plt.show()