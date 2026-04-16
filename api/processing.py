import os
import numpy as np
import tifffile as tiff
import base64
import shutil
import consts_and_errors as cae
from loguru import logger
from consts_and_errors import Status

def text2b64(text):
    return base64.b64encode(bytes(text, 'utf-8')).decode("utf-8")

def b642text(text):
    txt=bytes(str(text), encoding="utf-8")
    txt=base64.decodebytes(txt).decode("utf-8")
    return txt

def error_print(e):
    trace = []
    tb = e.__traceback__
    while tb is not None:
        trace.append({
            "filename": tb.tb_frame.f_code.co_filename,
            "name": tb.tb_frame.f_code.co_name,
            "lineno": tb.tb_lineno
        })
        tb = tb.tb_next
    logger.error(str({'type': type(e).__name__,'message': str(e)}))
    print(str({'type': type(e).__name__,'message': str(e)}))
    for tr in trace:
        print(tr)
        logger.error(tr)


def get_next_batch_id_index(batches_stat):
    for i,row in batches_stat.iterrows():
        if row['status'] in [Status.New,Status.Retry]:
            return i
    return None

def get_batch_status(df,bid):
    i=get_batch_index(df,bid)
    if i is None:
        return None
    return df.iloc[i].status

def get_batch_index(df,bid):
    for i,row in df.iterrows():
        if row['batch_id']==bid:
            return i
    return None

def clear_batches(df,dic):
    clear_stat=[Status.Finished,Status.Failed]
    c=0
    for i,row in df.iterrows():
        if row['status'] in clear_stat:
            dic.pop(row['batch_id'])
            c+=1
    for st in clear_stat:
        df.drop(df[df.status==st].index,inplace=True)
    return c
    
def clear_cache():
    shutil.rmtree(cae.TEMP_IMAG_PATH, ignore_errors=True)

# Docker path mapping: converts Windows paths to Linux mount paths
# Set via environment variable: PATH_MAP=C:\Users\Sreenesh.Reddy\Desktop\SourceCode\input=/data/input
_path_maps = []
_path_map_env = os.environ.get('PATH_MAP', '')
if _path_map_env:
    for mapping in _path_map_env.split(';'):
        if '=' in mapping:
            win_path, linux_path = mapping.split('=', 1)
            _path_maps.append((win_path.replace('/', '\\'), linux_path))
            logger.info(f"Path mapping: {win_path} -> {linux_path}")

def convert_path(path):
    """Convert Windows paths to Docker mount paths if running in Linux container."""
    if os.name == 'nt' or not _path_maps:
        return path
    for win_prefix, linux_prefix in _path_maps:
        if path.startswith(win_prefix) or path.replace('/', '\\').startswith(win_prefix):
            converted = path.replace('\\', '/')
            for wp, lp in _path_maps:
                wp_forward = wp.replace('\\', '/')
                if converted.startswith(wp_forward):
                    converted = converted.replace(wp_forward, lp, 1)
                    break
            return converted
    return path.replace('\\', '/')
    
# Function to load and display TIFF file information
def load_tiff(file_path):
    if not os.path.exists(file_path):
        logger.error(f"The file {file_path} does not exist.")
    
    with tiff.TiffFile(file_path) as tif:
        levels = len(tif.pages)
        print(f"TIFF file loaded: {file_path}")
        print(f"Number of levels (pages): {levels}")
        l=display_level_info(tif)  # Moved inside the 'with' block
        return l

# Function to display information about each level
def display_level_info(tif):
    max_y_res=7000
    y_res=0
    level=-1
    for i, page in enumerate(tif.pages):
        resolution = page.tags.get('XResolution', None), page.tags.get('YResolution', None)
        # shape = page.asarray().shape
        logger.info(f"Level {i}: Resolution: {resolution}, Shape: {page.shape}")
        if page.shape[1] < max_y_res and y_res < page.shape[1]:
            level=i
            y_res=page.shape[1]
    logger.info(f"Level {level} has the largest Y resolution: {y_res} under {max_y_res}")        
    return level

# Function to save a specific level as a new TIFF file
def save_level_as_tiff(file_path, level, output_path):
    with tiff.TiffFile(file_path) as tif:  # Open the file again for saving
        page = tif.pages[level]  # Directly access the page
        image = page.asarray()
        #rotate image 90 deg CCW
        image = np.rot90(image,k=1) #image.transpose((1, 0, 2))
        tiff.imwrite(output_path, image,tile=(256,256))
        logger.info(f"Level {level} saved as {output_path}")
        
def extract_roche_tif(tif_path):
    if ".tif" not in tif_path:
        logger.error(f"File {tif_path} is not a valid TIFF file.")
        return None
    # Load the TIFF file and get the level with the largest Y resolution
    l=load_tiff(tif_path)
    # Save the selected level as a new TIFF file
    output_path = tif_path.replace('.tif', '_level_{}.tiff'.format(l))
    save_level_as_tiff(tif_path, l, output_path)
    return output_path