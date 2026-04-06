################################################################
#################### image_matching (2.1.2) ####################
################################################################


import os
os.add_dll_directory(f'{os.getcwd()}\\openslide\\openslide-win64-20171122\\bin')
import cv2
import PIL 
import openslide
from loguru import logger
from tifffile import tifffile

def slide_to_scaled_pil_image(slide, target_h=1500):
    large_w, large_h = slide.dimensions
    new_w=round(target_h * large_w / large_h)
    new_h = target_h
    SCALE_FACTOR=large_h/target_h
    level = slide.get_best_level_for_downsample(SCALE_FACTOR)
    whole_slide_image = slide.read_region((0, 0), level, slide.level_dimensions[level])
    whole_slide_image = whole_slide_image.convert("RGB")
    img = whole_slide_image.resize((new_w, new_h), PIL.Image.Resampling.LANCZOS)
    return img, large_w, large_h, new_w, new_h

def tiff_slide_to_scaled_pil_image(slide, target_h=1500):
    l_h, l_w, c = slide.shape
    new_w=round(target_h * l_w / l_h)
    new_h = target_h
    img=cv2.resize(slide, dsize=(new_w, new_h), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_image=PIL.Image.fromarray(img)
    return pil_image, l_w, l_h, new_w, new_h

def get_annot_image(path,target_h=1500):
    file_type=path.split('.')[-1].lower()
    if "tif" not in file_type:
        slide = openslide.OpenSlide(path)
        return slide_to_scaled_pil_image(slide, target_h=target_h)
    else:
        slide = tifffile.imread(path)
        return tiff_slide_to_scaled_pil_image(slide, target_h=target_h)