import cv2
import matplotlib.pyplot as plt

imagem = cv2.imread("polen.png", cv2.IMREAD_GRAYSCALE)

imagem_equalizada = cv2.equalizeHist(imagem)

hist_original = cv2.calcHist([imagem], [0], None, [256], [0, 256])
hist_equalizada = cv2.calcHist([imagem_equalizada], [0], None, [256], [0, 256])

plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 2)
plt.imshow(imagem_equalizada, cmap="gray")
plt.title("Imagem Equalizada")
plt.savefig("polen_eq.png")
plt.close()

plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 2)
plt.plot(hist_equalizada)
plt.title("Histograma da Imagem Equalizada")
plt.xlabel("Intensidade de pixel")
plt.ylabel("Número de pixels")
plt.savefig("polen_his_eq.png")
plt.close()
