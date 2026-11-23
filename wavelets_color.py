import numpy as np
import matplotlib.pyplot as plt
import skimage as ski
import pywt
import pathlib

def to_float01(img):
    img = img.astype(np.float64, copy=False)
    mn, mx = float(img.min()), float(img.max())
    if mx > mn:
        img = (img - mn) / (mx - mn)
    else:
        img = np.zeros_like(img, dtype=np.float64)
    return img

path = pathlib.Path(__file__).parent.resolve()

test_img = np.zeros( (100,100,3) )
test_img[:,:25,0] = 0.235294
test_img[:,25:50,1] = 0.069891
test_img[:,50:75,2] = 0.693481
test_img_grey = ski.color.rgb2gray(test_img)

fig, axs = plt.subplots(1, 2, figsize=(10,6))
axs[0].imshow(test_img)
axs[0].axis("off")
axs[0].set_title("Four Vertical Bars in Color", fontsize=18)
axs[1].imshow(test_img_grey, cmap="gray")
axs[1].axis("off")
axs[1].set_title("Four Vertical Bars in Greyscale", fontsize=18)
fig.tight_layout()
fig.savefig("FourVerticalBars.png")
# plt.show()

threshold_color = 0.1
img = ski.io.imread(path / "capscube.jpeg")
img_color = to_float01(img)
img_color_dwt = pywt.dwt2(img_color, wavelet="haar", axes=(0,1))
Cij = to_float01(np.sqrt(img_color_dwt[1][0]**2 + img_color_dwt[1][1]**2 + img_color_dwt[1][2]**2))
edges_color = np.any(Cij > threshold_color, axis=2)*1 # Multiply by 1 to convert booleans to 0 or 1

threshold_grey = 0.1
img_grey = ski.color.rgb2gray(img)
img_grey = to_float01(img_grey)
img_grey_dwt = pywt.dwt2(img_grey, wavelet="haar")
Cij = to_float01(np.sqrt(img_grey_dwt[1][0]**2 + img_grey_dwt[1][1]**2 + img_grey_dwt[1][2]**2))
edges_grey = np.where(Cij>threshold_grey, 1, 0)

print(f"Greyscale and color edges agree on {np.sum(np.where(edges_grey == edges_color, 1, 0))/edges_color.size*100:.2f}% of pixels")

fig, axs = plt.subplots(1, 3, figsize=(9,3))
axs[0].imshow(img)
axs[0].axis("off")
axs[0].set_title("Original Image")
axs[1].imshow(edges_grey, cmap="gray")
axs[1].axis("off")
axs[1].set_title(f"Haar wavelet (grey), $T={threshold_grey}$")
axs[2].imshow(edges_color, cmap="gray")
axs[2].axis("off")
axs[2].set_title(f"Haar wavelet (color), $T={threshold_color}$")
fig.tight_layout()
fig.savefig("CapsAndCubeColor.png")
# plt.show()