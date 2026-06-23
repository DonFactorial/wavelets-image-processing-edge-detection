import matplotlib.pyplot as plt
import numpy as np
import pywt

n=2**7
data = np.zeros((n,n))
data[:,n//2+1:] = 1
img_dwt_haar = pywt.dwt2(data, wavelet="haar")
img_dwt_db10 = pywt.dwt2(data, wavelet="db20")
fig, axs = plt.subplots(1, 3, figsize=(8, 4))
axs[0].imshow(data, cmap="gray")
axs[0].set_title("Data")
axs[1].imshow(img_dwt_haar[1][1], cmap="gray")
axs[1].set_title("Haar Vertical Detail")
axs[2].imshow(img_dwt_db10[1][1], cmap="gray")
axs[2].set_title("db20 Vertical Detail")
for i in range(3):
    axs[i].axis("off")
plt.tight_layout()
plt.show()