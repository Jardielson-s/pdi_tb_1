import cv2
import numpy as np
import matplotlib.pyplot as plt


def calcular_cdf(histograma):
    cdf = histograma.cumsum()
    cdf_normalizado = cdf / cdf[-1]
    return cdf_normalizado


def especificacao_histograma(imagem, cdf_ref, cdf_imagem):
    img_eq = np.interp(
        imagem.flatten(), np.linspace(0, 255, 256), cdf_ref * 255
    ).reshape(imagem.shape)
    return np.uint8(img_eq)


imagem_original = cv2.imread("lena_gray.bmp", cv2.IMREAD_GRAYSCALE)
imagem_referencia = cv2.imread("polen.png", cv2.IMREAD_GRAYSCALE)

hist_original = cv2.calcHist([imagem_original], [0], None, [256], [0, 256])
hist_referencia = cv2.calcHist([imagem_referencia], [0], None, [256], [0, 256])

cdf_original = calcular_cdf(hist_original)
cdf_referencia = calcular_cdf(hist_referencia)

imagem_resultante = especificacao_histograma(
    imagem_original, cdf_referencia, cdf_original
)


plt.figure(figsize=(12, 6))


plt.subplot(2, 3, 3)
plt.imshow(imagem_resultante, cmap="gray")
plt.title("Imagem Resultante")
plt.savefig("lena_result.png")


plt.subplot(2, 3, 5)
plt.plot(hist_referencia)
plt.title("Histograma - Imagem de Referência")
plt.xlabel("Intensidade de pixel")
plt.ylabel("Número de pixels")

hist_resultante = cv2.calcHist([imagem_resultante], [0], None, [256], [0, 256])
plt.subplot(2, 3, 6)
plt.plot(hist_resultante)
plt.title("Histograma - Imagem Resultante")
plt.xlabel("Intensidade de pixel")
plt.ylabel("Número de pixels")
plt.savefig("lena_hist_result.png")
