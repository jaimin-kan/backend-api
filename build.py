#LOGS
import sys
sys.setrecursionlimit(sys.getrecursionlimit() * 5)
from loguru import logger
logger.remove(None)
logger.add("logs/{time:YYYY-MM-DD}.log",level = 'DEBUG', format = "{time:YYYY-MM-DD HH:mm:ss} | {level:<8} |{line:<3}|{file:<25} | {message}",rotation="10 MB")
loguru_format = "<cyan>{time:YYYY-MM-DD HH:mm:ss}</cyan>|<level>{level:<8}|{file:<25}|{line:<3}></level>{message}"
logger.add(sys.stdout,level = 'DEBUG', format = loguru_format)
logger.level("INFO", color="<green>")
###

import os
import yaml
import shutil
import errno, stat
from import_dependencies import get_packages,break_version, handleRemoveReadonly,load_function_from_module, clean_folder,stamp_version
logger.info(f"This is the name of the script:{sys.argv[0]}")
logger.info(f"Number of arguments:{len(sys.argv)}")
logger.info(f"The arguments are:{str(sys.argv)}")
args=str(sys.argv)

config_path="api/config.yaml"
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)
logger.info(f"Config loaded from: {config_path}")
templates=[["templates/",s['folder']] for s in config['template']['settings'].values()]
logger.info(f"Template folders found: {templates}")

NAME="sgh_api"
VERSION="2.0.0.3"
BUILD_DIR="bin"
SOURCE_DIR="api"

MAIN_FILE="run_api.py"
DEPENDENSICES_RPATH="../../dependensices"
MAIN_BUILDS_RPATH="../../builds"

MODULES_DEPENDENCIES=[
    ["openslide","latest"],
    ["vips","latest"],
    # ["src","latest"],
    ["image_matching","latest"],
    ["cross_detection","latest"],
    ["json2marks","latest"],
    ["slide_matching","latest"],
    # ["annotations","latest"],
    # ["aiforia","latest"],
]

POST_BUILD_MODULES_DEPENDENCIES=[
    ["openslide","latest"],
    ["vips","latest"],
    ["src","latest"],
]

RELEVENT_SOURCE_FILES=[
    "run_api.py",
    "config_manager.py",
    "config.yaml",
    "processing.py",
    "send_to_match.py",
    "consts_and_errors.py",
    "logo.png",
]

RELEVENT_LOCAL_FILES=templates+[
    ["api/","config.yaml"]
]

POST_BUILD_RELEVENT_LOCAL_FILES=templates+[
    ["api/","config.yaml"],
    ["../../research&docs/docs/","SGH API.docx"],
]
POST_BUILD_RELEVENT_LOCAL_FOLDERS=[
    # [f"{BUILD_DIR}/image_matching/model","model"]
]

#test files
TESTS_PATH="tests/current_test"
TESTS=[
    "run_files.py",
]

#get packages for local run
get_packages([TESTS_PATH],MODULES_DEPENDENCIES,DEPENDENSICES_RPATH)

##prepare build
clean_folder(BUILD_DIR)
get_packages([BUILD_DIR],MODULES_DEPENDENCIES,DEPENDENSICES_RPATH)    
#*copy files
for file in RELEVENT_SOURCE_FILES:
        shutil.copy(SOURCE_DIR+"/"+file, BUILD_DIR)

for dir,file in RELEVENT_LOCAL_FILES:
        src=dir+"/"+file
        if os.path.isfile(src):
            shutil.copy(src, BUILD_DIR)
        else:
            shutil.copytree(src, f"{BUILD_DIR}/{file}")
        logger.info(file)

stamp_version(BUILD_DIR, NAME,VERSION)

####################
#build
if "-b" in args:
    logger.info("start build")
    
    logger.info("setting up version")
    #set version
    fin = open("file_version_info.txt", "rt", encoding="utf8")
    data = fin.read()
    data = data.replace('(1, 0, 0, 4)', f"({','.join(VERSION.split('.'))})")
    data = data.replace('1.0.0.4', VERSION)
    fin.close()
    ##open the input file in write mode
    fin = open(f"{BUILD_DIR}/file_version_info.txt", "wt", encoding="utf8")
    fin.write(data)
    fin.close()

    logger.info("building")
    output_dir="dist"
    clean_folder(output_dir)
    #set up hidden imports
    hiddenimports_=""
    additional_hiddenimports=["xsdata_pydantic_basemodel.hooks","imutils"]
    
    #tifffile support
    import imagecodecs
    hiddenimports_imagecodecs = ["imagecodecs." + x for x in imagecodecs._extensions()] +\
                    ["imagecodecs._shared"] 
    ignored_imagecodecs=["imagecodecs._jpegxs","imagecodecs._jetraw","imagecodecs._heif"]
    
    for i in hiddenimports_imagecodecs+additional_hiddenimports:
        # print(i)
        if i in ignored_imagecodecs:
            continue
        hiddenimports_+="--hidden-import "+i+" "

    cmd=f"""pyinstaller -F {hiddenimports_} --collect-submodules xsdata_pydantic_basemodel --collect-all rasterio --copy-metadata scyjava --icon={BUILD_DIR}\\logo.png --version-file={BUILD_DIR}\\file_version_info.txt -n {NAME} {BUILD_DIR}\\{MAIN_FILE}"""
    logger.info(f"running command: {cmd}")
    os.system(cmd)
    get_packages([output_dir],POST_BUILD_MODULES_DEPENDENCIES,DEPENDENSICES_RPATH)
    for dir,file in POST_BUILD_RELEVENT_LOCAL_FILES:
        if os.path.isfile(dir+"/"+file):
            shutil.copy(dir+"/"+file, output_dir)
        else:
            shutil.copytree(dir+"/"+file, f"{output_dir}/{file}", dirs_exist_ok=True)

    for dir,file in POST_BUILD_RELEVENT_LOCAL_FOLDERS:
        shutil.copytree(dir, f"{output_dir}/{file}", dirs_exist_ok=True)
    logger.info("build done")

    #deploy
    if "-d" in args:
        logger.info("start deploy")
        r_dest=f"{MAIN_BUILDS_RPATH}/{NAME}/{VERSION}/"
        save_zip=f"{MAIN_BUILDS_RPATH}/{NAME}/{NAME}_{VERSION}"
        
        clean_folder(r_dest)
        
        #copy folder
        logger.info(f"{output_dir}->{r_dest}")
        shutil.copytree(output_dir, r_dest, dirs_exist_ok=True)

        #zip folder
        logger.info(f"zipping {r_dest}")
        shutil.make_archive(save_zip, 'zip', r_dest)
        
        # Compress to 7z format
        logger.info(f"compressing to 7z: {save_zip}.zip -> {save_zip}.7z")
        os.system(f"7z a -p123456 -mx=9 {save_zip}.7z {save_zip}.zip")
        
        # Delete original zip file if 7z was created successfully
        if os.path.exists(f"{save_zip}.7z") and os.path.getsize(f"{save_zip}.7z") > 0:
            logger.info(f"deleting original zip: {save_zip}.zip")
            os.remove(f"{save_zip}.zip")
        else:
            logger.warning(f"7z compression failed or created empty file, keeping original zip")
        
        logger.info("deploy done")

#run
if "-r" in args:
    logger.info("start run")
    os.chdir(BUILD_DIR)
    # shutil.copytree("image_matching/model", "model", dirs_exist_ok=True)
    
    os.system(f"python {MAIN_FILE}")



#make a uniqe sound
import winsound
frequency = 1000  # Set Frequency To 1000 Hertz
duration = 2000  # Set Duration To 2000 ms == 2 second
winsound.Beep(frequency, duration)
