import rawpy
import numpy as np
from skimage import io, color
import matplotlib.pyplot as plt


with rawpy.imread("/Users/kailewis/Algorithms/926A3359.CR3") as raw:
    rgb = raw.postprocess() #Stack overflow
gray = color.rgb2gray(rgb) #Stack overflow

rgb = rgb.astype(np.float32) / 255.0


fft_image = np.fft.fft2(gray)
fft_shifted = np.fft.fftshift(fft_image) # Logic gotten from matlab vieo on fft's

def compress_fft(img, percent_fft): 
    """Compress an image's FFT by keeping only a percentage of its coefficients."""
    height, width = img.shape
    mask = np.zeros((height, width)) # Stack overflow - idea of mask for multiplying matrix
    
    center_height = height//2
    center_width = width//2
    
    keep_width = int(width * percent_fft)
    keep_height = int(height * percent_fft)
    
    mask[center_height - keep_height//2 : center_height + keep_height//2, center_width - keep_width//2: center_width + keep_width//2] = 1
    
    return img * mask

def reconstruct_ftt(img, percent_fft): 
    """Reconstruct an image from a percentage of its FFT coefficients."""
    fft = np.fft.fftshift(np.fft.fft2(img))
    compressed = compress_fft(fft, percent_fft)
    
    recon = np.abs(np.fft.ifft2(np.fft.ifftshift(compressed))) #Github project on image compression
    return recon

levels = [1.0, 0.75, 0.5, 0.25, 0.1, 0.05, 0.01, 0.0]

plt.figure(figsize=(15, 4)) # Asked chatgpt how to fit all the images onto the same line

for i, p in enumerate(levels):
    recon = reconstruct_ftt(gray, p)
    plt.subplot(1, len(levels), i + 1) # Asked chatgpt about this line, because I was unsure how to present images using matplotlib.
    plt.imshow(recon, cmap="gray") # Asked chatgpt about this line, because I was unsure how to present images using matplotlib. 
    plt.title(f"{int(p * 100)}% FFT")
    plt.axis("off")

plt.tight_layout()
plt.show()