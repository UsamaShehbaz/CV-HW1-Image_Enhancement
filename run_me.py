import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import os

# ----------------------
# CONFIGURATION
# ----------------------
IMAGE_FOLDER = "images/"
IMAGE_FILES = {
    'shadows': 'img1_shadows.jpg',
    'low_contrast': 'img2_lowcontrast.jpg',
    'reference': 'img3_reference.jpg'
}

# Create output folder for results
os.makedirs("results", exist_ok=True)

# ----------------------
# IMAGE ENHANCEMENT FUNCTIONS
# ----------------------
def enhance_histogram_eq(img):
    """Standard Histogram Equalization"""
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

def enhance_clahe(img, clip=2.0, grid=(8,8)):
    """CLAHE — better, more natural enhancement"""
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
    ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

# ----------------------
# METRIC CALCULATION
# ----------------------
def calculate_metrics(original, enhanced):
    """Calculate PSNR and SSIM"""
    # Convert to grayscale for SSIM
    orig_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    enh_gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    
    psnr_val = psnr(original, enhanced)
    ssim_val = ssim(orig_gray, enh_gray, win_size=7)
    
    return round(psnr_val, 2), round(ssim_val, 4)

# ----------------------
# MAIN PROCESSING
# ----------------------
results_data = []

print("=" * 50)
print("🖼️  IMAGE ENHANCEMENT ASSIGNMENT — RUNNING...")
print("=" * 50)

for name, filename in IMAGE_FILES.items():
    path = os.path.join(IMAGE_FOLDER, filename)
    
    if not os.path.exists(path):
        print(f"⚠️  NOT FOUND: {filename} — skipping")
        continue
    
    # Load image (BGR format from OpenCV)
    img = cv2.imread(path)
    if img is None:
        print(f"❌ Cannot read: {filename}")
        continue
    
    print(f"\n📸 Processing: {name} ({filename})")
    
    # Apply both enhancement methods
    img_histeq = enhance_histogram_eq(img)
    img_clahe = enhance_clahe(img)
    
    # Calculate metrics
    psnr_his, ssim_his = calculate_metrics(img, img_histeq)
    psnr_clahe, ssim_clahe = calculate_metrics(img, img_clahe)
    
    # Store results
    results_data.append({
        'Image': name,
        'Method': 'Histogram Equalization',
        'PSNR_dB': psnr_his,
        'SSIM': ssim_his
    })
    results_data.append({
        'Image': name,
        'Method': 'CLAHE',
        'PSNR_dB': psnr_clahe,
        'SSIM': ssim_clahe
    })
    
    print(f"   Histogram Eq → PSNR: {psnr_his} dB, SSIM: {ssim_his}")
    print(f"   CLAHE         → PSNR: {psnr_clahe} dB, SSIM: {ssim_clahe}")
    
    # Save comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Convert BGR → RGB for matplotlib display
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    his_rgb = cv2.cvtColor(img_histeq, cv2.COLOR_BGR2RGB)
    clahe_rgb = cv2.cvtColor(img_clahe, cv2.COLOR_BGR2RGB)
    
    axes[0].imshow(img_rgb)
    axes[0].set_title('Original Image\n(Input)', fontsize=12)
    axes[0].axis('off')
    
    axes[1].imshow(his_rgb)
    axes[1].set_title(f'Histogram Equalization\nPSNR: {psnr_his} dB | SSIM: {ssim_his}', fontsize=12)
    axes[1].axis('off')
    
    axes[2].imshow(clahe_rgb)
    axes[2].set_title(f'CLAHE\nPSNR: {psnr_clahe} dB | SSIM: {ssim_clahe}', fontsize=12)
    axes[2].axis('off')
    
    plt.tight_layout()
    fig_path = os.path.join("results", f"{name}_comparison.png")
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Saved comparison: {fig_path}")

# ----------------------
# SAVE CSV RESULTS
# ----------------------
df = pd.DataFrame(results_data)
csv_path = os.path.join("results", "metrics_results.csv")
df.to_csv(csv_path, index=False)

print("\n" + "=" * 50)
print("✅ PROCESSING COMPLETE!")
print("=" * 50)
print(f"\n📊 Results saved to: {csv_path}")
print("\n📈 Summary Table:")
print(df.to_string(index=False))
print("\n📂 Check the 'results' folder for your comparison images! 🖼️")