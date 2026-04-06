from loguru import logger
from enum import Enum
import json2marks.qgeo_annotations as qgeo

TARGET_IMG_H=6000
SCAN_TYPES_TO_PROCESS=["H&E","unstained"]

ANNOTAION_IMG_PATH_FIELED="annotation_img"
JSON_PATH_FIELED="json"
LAYERS_FIELED="layers"
TARGETS_IMG_PATH_ARRAY_FIELED="target_imgs"

class Action(Enum):
    Nothing = "nothing"
    Enlarge = "enlarge"
    Delete="delete"


UPPER_THRESHOLD=4225.00#umXum
LOWER_THRESHOLD=1000.00#umXum
SCALE=0.263116#um/px
ACTION=Action.Nothing
TARGET_SAMPLES=1
HE_SAMPLES=1
JSON_T=qgeo.QAnnotationType.his

TEMP_IMAG_PATH="tmp/"
RES_PATH="res/"
# DPI=(5080,5080)
DPI=(1441.1400001,1441.1400001)

class Status(Enum):
    New = "new"
    InProgress="in_progress"
    Cancel = "cancel"
    Canceled = "canceled"
    Finished = "finished"
    Failed = "failed"
    Retry = "retry"



class Setting:
    def __init__(self, action=ACTION,json_t=JSON_T,u_threshold=UPPER_THRESHOLD,l_threshold=LOWER_THRESHOLD,scale=SCALE,he_samples=HE_SAMPLES,target_samples=TARGET_SAMPLES):
        self.action = action
        self.json_t = json_t
        self.u_threshold = u_threshold
        self.l_threshold = max(0,l_threshold)
        self.scale = max(scale,1e-12)
        self.he_samples=he_samples
        self.target_samples=target_samples
        self.u_threshold_px=u_threshold/(scale**2)
        self.l_threshold_px=l_threshold/(scale**2)
        self.roche=False
    def __str__(self):
        return f"\naction:{self.action}\njson_t:{self.json_t}\nupper threshold:{self.u_threshold}umXum\nlower threshold:{self.l_threshold}umXum\nscale:{self.scale}um/px\nHE samples:{self.he_samples}\ntarget samples:{self.target_samples}\nroche:{self.roche}"




#Exceptions
class Error(Exception):
    def __init__(self, message="Some Error"):
        self.message = message
        logger.error(message)
        if self.detailed_msg is not None:
            logger.error(self.detailed_msg)
        super(Error, self).__init__(self.message)

    def __str__(self):
        if self.detailed_msg is not None:
            return self.detailed_msg
        return self.message

class FileNotFound(Error):
    def __init__(self, file, message="File was not found!"):
        self.detailed_msg = f"File was not found at {file}"
        super(FileNotFound, self).__init__(message)

class NotLayers(Error):
    def __init__(self, bid,id, message="There are no layer names in task!"):
        self.detailed_msg = f"No layers in task id:{id} in batch:{bid}"
        super(NotLayers, self).__init__(message)

class LayerNotFoundInJSON(Error):
    def __init__(self, layer, file, message="Not all layers where found in JSON file!"):
        self.detailed_msg = f"Layer:{layer} not found in {file}"
        super(LayerNotFoundInJSON, self).__init__(message)

class SizeMissmatch(Error):
    def __init__(self, message="Size missmatch!"):
        self.detailed_msg = "Size missmatch!"
        super(SizeMissmatch, self).__init__(message)

class NoFiducialsFound(Error):
    def __init__(self, file, message="No fiducials found!"):
        self.detailed_msg = f"No fiducials were found in {file}"
        super(NoFiducialsFound, self).__init__(message)
