"""
 > Script for testing .pth models  
    * set model_name ('funiegan'/'ugan') and  model path
    * set data_dir (input) and sample_dir (output) 
"""
# py libs
import os
import time
import argparse
import numpy as np
from PIL import Image
from glob import glob
from ntpath import basename
from os.path import join, exists
# pytorch libs
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torchvision.utils import save_image
import torchvision.transforms as transforms
import cv2

## options
parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", type=str, default="data/test/A/")
parser.add_argument("--sample_dir", type=str, default="data/output/")
parser.add_argument("--model_name", type=str, default="funiegan") # or "ugan"
parser.add_argument("--model_path", type=str, default="models/funie_generator.pth")
opt = parser.parse_args()

## checks
assert exists(opt.model_path), "model not found"
os.makedirs(opt.sample_dir, exist_ok=True)
is_cuda = torch.cuda.is_available()
Tensor = torch.cuda.FloatTensor if is_cuda else torch.FloatTensor 

## model arch
if opt.model_name.lower()=='funiegan':
    from nets import funiegan
    model = funiegan.GeneratorFunieGAN()
elif opt.model_name.lower()=='ugan':
    from nets.ugan import UGAN_Nets
    model = UGAN_Nets(base_model='pix2pix').netG
else: 
    # other models
    pass

## load weights
model.load_state_dict(torch.load(opt.model_path, map_location=torch.device('cpu')))
if is_cuda: model.cuda()
model.eval()
print ("Loaded model from %s" % (opt.model_path))

## data pipeline
img_width, img_height, channels = 256, 256, 3
transforms_ = [transforms.Resize((img_height, img_width), Image.BICUBIC),
               transforms.ToTensor(),
               transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),]
transform = transforms.Compose(transforms_)

# output directories (fixed as requested)
project_dir = os.path.dirname(__file__)
out_root = os.path.normpath(os.path.join(project_dir, "..", "data", "output"))
gan_dir = os.path.join(out_root, "GAN")
hist_dir = os.path.join(out_root, "histogram")
compare_dir = os.path.join(out_root, "compare")
os.makedirs(gan_dir, exist_ok=True)
os.makedirs(hist_dir, exist_ok=True)
os.makedirs(compare_dir, exist_ok=True)


# -----------------------------
# Preprocessing utilities
# -----------------------------
def _pil_to_cv2(image_pil):
    """Convert a PIL RGB image to an OpenCV BGR ndarray."""
    image_rgb = np.array(image_pil)
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)


def _cv2_to_pil(image_bgr):
    """Convert an OpenCV BGR ndarray to a PIL RGB image."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(image_rgb)


def apply_histogram_equalization(image_pil):
    """Apply global histogram equalization on luminance channel (Y) in YCrCb space."""
    bgr = _pil_to_cv2(image_pil)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_eq = cv2.equalizeHist(y)
    ycrcb_eq = cv2.merge((y_eq, cr, cb))
    bgr_eq = cv2.cvtColor(ycrcb_eq, cv2.COLOR_YCrCb2BGR)
    return _cv2_to_pil(bgr_eq)


def apply_clahe(image_pil, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Apply CLAHE on L channel in LAB color space for local contrast enhancement."""
    bgr = _pil_to_cv2(image_pil)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    bgr_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    return _cv2_to_pil(bgr_clahe)


## testing loop
times = []
test_files = sorted(glob(join(opt.data_dir, "*.*")))
for path in test_files:
    pil_img = Image.open(path).convert('RGB')

    # Create preprocessed variants
    pil_he = apply_histogram_equalization(pil_img)
    pil_clahe = apply_clahe(pil_img)

    # Transform to tensors expected by the model
    inp_orig = transform(pil_img)
    inp_he = transform(pil_he)
    inp_clahe = transform(pil_clahe)

    inp_orig = Variable(inp_orig).type(Tensor).unsqueeze(0)
    inp_he = Variable(inp_he).type(Tensor).unsqueeze(0)
    inp_clahe = Variable(inp_clahe).type(Tensor).unsqueeze(0)

    # Inference per variant
    s = time.time()
    gen_orig = model(inp_orig)
    gen_he = model(inp_he)
    gen_clahe = model(inp_clahe)
    times.append(time.time()-s)

    # Save individual outputs
    base = os.path.splitext(basename(path))[0]
    # GAN results
    save_image(gen_orig.data, os.path.join(gan_dir, f"{base}_gan.png"), normalize=True)
    save_image(gen_he.data, os.path.join(gan_dir, f"{base}_he_gan.png"), normalize=True)
    save_image(gen_clahe.data, os.path.join(gan_dir, f"{base}_clahe_gan.png"), normalize=True)
    # Preprocessed (histogram/clahe) images before GAN
    pil_he.save(os.path.join(hist_dir, f"{base}_he.png"))
    pil_clahe.save(os.path.join(hist_dir, f"{base}_clahe.png"))

    # Save a side-by-side comparison for easy visual inspection (orig/he/clahe)
    comp = torch.cat((gen_orig.data, gen_he.data, gen_clahe.data), -1)
    save_image(comp, os.path.join(compare_dir, f"{base}_compare.png"), normalize=True)

    print ("Tested: %s" % path)

## run-time    
if (len(times) > 1):
    print ("\nTotal samples: %d" % len(test_files)) 
    # accumulate frame processing times (without bootstrap)
    Ttime, Mtime = np.sum(times[1:]), np.mean(times[1:]) 
    print ("Time taken: %d sec at %0.3f fps" %(Ttime, 1./Mtime))
    print("Saved generated images in in %s\n" %(opt.sample_dir))



