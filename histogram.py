import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

imagem = Image.open("polen.png").convert("L")
imagem_np = np.array(imagem)


plt.figure(figsize=(6, 6))
plt.imshow(imagem_np, cmap="gray")
plt.axis("off")
plt.title("Imagem Original")
plt.savefig("polen_imagem_original.png")
plt.close()

plt.figure(figsize=(6, 6))
plt.hist(imagem_np.flatten(), bins=256, range=(0, 255), color="gray", alpha=0.7)
plt.title("Histograma de Intensidades")
plt.xlabel("Intensidade de pixel")
plt.ylabel("Número de pixels")
plt.savefig("polen_histograma.png")
plt.close()
