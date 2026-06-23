import numpy as np
import matplotlib.pyplot as plt
import pywt
import skimage as ski

def to_float01(img):
    img = img.astype(np.float64, copy=False)
    mn, mx = float(img.min()), float(img.max())
    if mx > mn:
        img = (img - mn) / (mx - mn)
    else:
        img = np.zeros_like(img, dtype=np.float64)
    return img

wvlt = "haar"
threshold = 0.3
img = pywt.data.camera()
img = to_float01(img)
lvl = pywt.dwtn_max_level(img.shape, wavelet=wvlt)
img_dwt = pywt.wavedec2(img, wavelet=wvlt, level=lvl)
img_dwt_lvls = np.zeros((img.shape[0], img.shape[1], 3))
fig, axs = plt.subplots(1, 3, figsize=(6.5, 3))
for i in range(3):
    img_dwt_sum = np.sqrt(img_dwt[lvl-2*i][0]**2 + img_dwt[lvl-2*i][1]**2 + img_dwt[lvl-2*i][2]**2)
    img_dwt_lvls[:,:,i] = ski.transform.resize(np.where(img_dwt_sum>threshold, 1, 0), img.shape)
    axs[i].imshow(img_dwt_lvls[:,:,i], cmap="gray")
    axs[i].axis("off")
    axs[i].set_title(f"{wvlt} wavelet, level ${lvl-2*i}$")
    
plt.tight_layout()
plt.show()