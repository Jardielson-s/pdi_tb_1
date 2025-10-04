import cv2
import matplotlib.pyplot as plt

img_original = cv2.imread("polen.png", cv2.IMREAD_GRAYSCALE)

img_equalizada = cv2.equalizeHist(img_original)

hist_original = cv2.calcHist([img_original], [0], None, [256], [0, 256])
hist_equalizada = cv2.calcHist([img_equalizada], [0], None, [256], [0, 256])

plt.figure(figsize=(12, 5))


plt.subplot(1, 3, 3)
plt.plot(hist_original, label="Original", color="blue")
plt.plot(hist_equalizada, label="Equalizada", color="red")
plt.title("Histograma Comparativo")
plt.xlabel("Intensidade (0–255)")
plt.ylabel("Frequência")
plt.legend()
plt.grid(True)
plt.savefig("polen_comparativo_equalizacao.png", dpi=300)
plt.close()
