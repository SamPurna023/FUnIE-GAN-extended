# FUnIE-GAN (Extended Version)

This repository is an **extended version** of the original [FUnIE-GAN](https://github.com/xahidbuffon/FUnIE-GAN) paper implementation (*Fast Underwater Image Enhancement for Improved Visual Perception, RA-L 2020*).  

While the original repo focuses purely on GAN-based underwater image enhancement, this version integrates **traditional Digital Image Processing (DIP) techniques** as preprocessing steps, allowing direct comparison between classical methods and modern GAN-based approaches.  

---

![comp-fig](/data/underwater_comp.png)

### What’s New in This Extended Version
- Added **Histogram Equalization (HE)** preprocessing
- Added **CLAHE (Contrast Limited Adaptive Histogram Equalization)**
- For each input image, the pipeline generates:
  - **Raw → GAN**
  - **Histogram Equalized → GAN**
  - **CLAHE → GAN**
- Organized output directories:
  - `GAN/` → Enhanced images (raw/he/clahe → GAN)  
  - `histogram/` → Preprocessed images (both HE and CLAHE)    
  - `compare/` → Side-by-side GAN outputs for easy evaluation  
- Clean, modular test script that auto-creates folders and saves results.  


/data/output/
├── GAN/ # GAN-enhanced images
│ ├── name_gan.png
│ ├── name_he_gan.png
│ ├── name_clahe_gan.png
│
├── histogram/ # Histogram and cla Equalized images
│ └── name_he.png
│ └── name_clahe.png
│
├── compare/ # Stacked GAN outputs
└── name_compare.png

| Raw image | Enhanced GAN images  | 
|:--------------------|:--------------------|
| ![org-fig](data/test/A/img11.png) | ![enh-fig](data/output/compare/img11_compare.png)     |


### Dataset
The test images used in this extended version were obtained from the [UIEB dataset on Kaggle](https://www.kaggle.com/datasets/larjeck/uieb-dataset-raw/data).



### PyTorch testing: preprocessing and outputs
- The PyTorch test script (`/PyTorch/test.py`) can optionally preprocess each input image using traditional enhancement before passing it to the GAN:
  - Histogram Equalization (global, on luminance)
  - CLAHE (local contrast, on LAB-L)

- Per input, the script generates three GAN results:
  - Original → GAN
  - Histogram Equalized → GAN
  - CLAHE → GAN

- Outputs (auto-created) are written under `/data/output/`:
  - `/data/output/GAN/`: `{name}_gan.png`, `{name}_he_gan.png`, `{name}_clahe_gan.png`
  - `/data/output/histogram/`: `{name}_he.png`, `{name}_clahe.png` (preprocessed images before GAN)
  - `/data/output/compare/`: `{name}_compare.png` (side-by-side: GAN(original) | GAN(HE) | GAN(CLAHE))

- Extra dependencies used by the test script:
  - `opencv-python-headless` (or `opencv-python`)
  - `scikit-image` (optional; OpenCV is sufficient for HE/CLAHE)


---

### Installation

Clone the repo:  
```bash
git clone https://github.com/SamPurna023/FUnIE-GAN-extended.git
cd FUnIE-GAN-extended/PyTorch

pip install -r requirements.txt

- Example usage (run from `/PyTorch`):
  ```bash
  cd PyTorch
  python test.py --data_dir "../data/test/A/" --model_name "funiegan" --model_path "models/funie_generator.pth"
  ```



