import cv2
import numpy as np
import matplotlib.pyplot as plt
img = cv2.imread('test_image.jpg', 0)
if img is None:
    raise ValueError("图像路径错误，请检查！")
hist_original = np.histogram(img.flatten(), bins=256, range=[0,256])[0]
cdf = hist_original.cumsum()
cdf_normalized = ((cdf - cdf.min()) / (cdf.max() - cdf.min())) * 255
cdf_normalized = cdf_normalized.astype(np.uint8)
img_equalized = cdf_normalized[img]
hist_equalized = np.histogram(img_equalized.flatten(), bins=256, range=[0,256])[0]
plt.figure(figsize=(12, 8))
plt.subplot(221), plt.imshow(img, cmap='gray'), plt.title('原始图像'), plt.axis('off')
plt.subplot(222), plt.bar(range(256), hist_original, width=1), plt.title('原始直方图'), plt.xlim([0,256])
plt.subplot(223), plt.imshow(img_equalized, cmap='gray'), plt.title('均衡化后图像'), plt.axis('off')
plt.subplot(224), plt.bar(range(256), hist_equalized, width=1), plt.title('均衡化后直方图'), plt.xlim([0,256])
plt.tight_layout()
plt.show()