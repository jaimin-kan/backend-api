#LOGS
import sys
import logging
logging.getLogger("pyvips").setLevel(logging.ERROR)
from loguru import logger
logger.remove(None)
logger.add("logs/{time:YYYY-MM-DD}.log",level = 'DEBUG', format = "{time:YYYY-MM-DD HH:mm:ss} | {level:<8} |{line:<3}|{file:<25} | {message}",rotation="10 MB")
loguru_format = "<blue>{time:YYYY-MM-DD HH:mm:ss}</blue>|<level>{level:<8}|{file:<25}|{line:<3}></level>{message}"
logger.add(sys.stdout,level = 'DEBUG', format = loguru_format)
logger.level("INFO", color="<green>")
logger.info("@Encora Apr-2026 Decompiled Version")
###
import json
import time
import warnings
import pandas as pd
from waitress import serve
from flask import Flask, request,Response
from loguru import logger


import processing as pc
# import send_to_match as stm
from consts_and_errors import Status
from send_to_match import match
from config_manager import config_manager

from threading import Thread,Lock

#disabling tqdm
from tqdm import tqdm
from functools import partialmethod
tqdm.__init__ = partialmethod(tqdm.__init__, disable=True)



api = Flask(__name__)
run_worker=True

worker_lock=Lock()
queue_lock=Lock()


batches_stat=pd.DataFrame(columns=["batch_id","status"])
batches_queue={}

@api.route('/alive', methods=['GET'])
def is_alive():
    logger.info(f"{request.remote_addr}|Life check!")
    return Response("I'm alive!", 200)

@api.route('/status', methods=['GET'])
def get_status():
    logger.info(f"{request.remote_addr}|Status")
    with queue_lock:
        batch_json=batches_stat.to_json(orient="records")
    # logger.info(f"{request.remote_addr}|{batch_json}")
    return Response(pc.text2b64(batch_json), 200)

@api.route('/clear', methods=['GET'])
def get_clear():
    logger.info(f"{request.remote_addr}|Clear")
    with queue_lock:
        cleared=pc.clear_batches(batches_stat,batches_queue)
    logger.info(f"{request.remote_addr}|Cleared {cleared} batches.")
    return Response(f"cleared {cleared} batches.", 200)

@api.route('/get', methods=['GET'])
def get_get():
    with queue_lock:
        try:
            logger.info(f"{request.remote_addr}|Get")
            bid=request.args.get('batch_id')
            if bid not in batches_queue:
                logger.warning(f"{request.remote_addr}|Batch id {bid} is not in queue!")
                return Response(f"Batch id {bid} is not in queue!", 400)
            logger.info(f"{request.remote_addr}|Getting {bid} batch")
        except Exception as e:
            logger.error(f"{request.remote_addr}|{e}")
            pc.error_print(e)
            return Response("Unable to get the batch_id value!", 400)
        status=pc.get_batch_status(batches_stat,bid)
        if status!=Status.Finished:
            return Response(f"Status of batch id {bid} is {status}!", 400)
        df=batches_queue[bid]
        batch_json=df.to_json(orient="records")
        # logger.info(f"{request.remote_addr}|{batch_json}")
        return Response(pc.text2b64(batch_json), 200)

@api.route('/cancel', methods=['GET'])
def get_cancel():
    with queue_lock:
        try:
            logger.info(f"{request.remote_addr}|Cancel")
            bid=request.args.get('batch_id')
            if bid not in batches_queue:
                logger.warning(f"{request.remote_addr}|Batch id {bid} is not in queue!")
                return Response(f"Batch id {bid} is not in queue!", 400)
            logger.info(f"{request.remote_addr}|Getting {bid} batch")
        except Exception as e:
            logger.error(f"{request.remote_addr}|{e}")
            pc.error_print(e)
            return Response("Unable to get the batch_id value!", 400)
        with worker_lock:
            status=pc.get_batch_status(batches_stat,bid)
            if status not in [Status.InProgress,Status.New,Status.Retry]:
                return Response(f"Status of batch id {bid} is {status}!", 400)
            i=pc.get_batch_index(batches_stat,bid)
            batches_stat.loc[batches_stat.index[i], "status"]=Status.Cancel
        logger.info(f"{request.remote_addr}|{bid} will be canceled")
        return Response(f"{bid} will be canceled in a few moments", 200)

@api.route('/match', methods=['POST'])
def post_match():
    with queue_lock:
        logger.info(f"{request.remote_addr}|Match")
        content=None
        start = time.time()
        try:
            data=request.get_data().decode("utf-8")
            content = pc.b642text(data)
            logger.debug(f"{request.remote_addr}|{content}")
            jcontent=json.loads(content)
        except Exception as e:
            logger.error(f"{request.remote_addr}|{e}")
            pc.error_print(e)
            return Response("Unable to read raw data make sure it is a json in base64", 400)
        if not content:
            return Response("Unable to read raw data make sure it is a json in base64", 400)
        
        try:
            b_id=jcontent["batch_id"]
            if b_id in batches_queue:
                return Response(f"batch id {b_id} already in queue!", 400)
            # Convert Windows paths to Docker mount paths if needed
            for item in jcontent["batch"]:
                for key in ["annotation_img", "json"]:
                    if key in item and item[key]:
                        item[key] = pc.convert_path(item[key])
                if "target_imgs" in item and item["target_imgs"]:
                    item["target_imgs"] = [pc.convert_path(p) for p in item["target_imgs"]]
            df=pd.DataFrame(jcontent["batch"])
            batches_queue[b_id]=df
            batches_stat.loc[batches_stat.shape[0]] = [b_id, Status.New ]
            logger.info(f"{request.remote_addr}|got {df.shape[0]} rows!")
            end = time.time()
            p_time=max(end-start,1e-4)
            logger.info(f"{request.remote_addr}|Total time for Processing {df.shape[0]} posts in {p_time:.2f} seconds., Average of {df.shape[0]/p_time:.2f} posts a second.")
            return Response(f"Got {df.shape[0]} rows, on it...",200)
        except Exception as e:
            logger.error(f"{request.remote_addr}|{e}")
            pc.error_print(e)
            return Response(str(e), 400)
    
def queue_run_worker():
    global batches_stat, batches_queue
    logger.info('Starting queue worker..')
    try:
        play=True
        while play:
            #update worker run
            with worker_lock:
                play=run_worker
            
            logger.info('Checking Queue..')
            df=None
            b_id=None
            with queue_lock:
                b_index=pc.get_next_batch_id_index(batches_stat)
                if b_index is not None:
                    b_id=batches_stat.iloc[b_index]["batch_id"]
                    logger.info(f'Starting to work on batch id:{b_id}')
                    batches_stat.loc[batches_stat.index[b_index], "status"]=Status.InProgress
                    df=batches_queue[b_id].copy()
            if b_index is None:
                logger.info('Nothing to do..')
                time.sleep(5)
                continue
            
            # TODO: implement deep process
            batch_stat=Status.Failed
            try:
                df,batch_stat=match(df,b_id)
                with queue_lock:
                    batches_queue[b_id]=df
            except Exception as e:
                logger.error(f"{e}")
                pc.error_print(e)
            ##
            with queue_lock:
                batches_stat.loc[batches_stat.index[b_index], "status"]=batch_stat
            logger.info(f'{batch_stat} batch id:{b_id}')

    except Exception as e:
        logger.error(f"{e}")
        pc.error_print(e)

def start_api():
    logger.info('Cleaning cache...')
    pc.clear_cache()
    
    logger.info('Starting API...')
    host, port = config_manager.get_api_settings()
    server_thread = Thread(name='api_thread',target=serve,args=(api,),kwargs={'host':host,'port': port})

    server_thread.daemon=True
    server_thread.start()
    logger.info('API Started!')

@api.route('/config/template', methods=['GET'])
def get_template_config():
    logger.info(f"{request.remote_addr}|Get template config")
    try:
        current_setting = config_manager.get_template_setting()
        available_templates = config_manager.get_available_templates()
        response_data = {
            "current_template": current_setting,
            "available_templates": available_templates
        }
        return Response(pc.text2b64(json.dumps(response_data)), 200)
    except Exception as e:
        logger.error(f"{request.remote_addr}|{e}")
        pc.error_print(e)
        return Response(str(e), 500)

@api.route('/config/reload', methods=['POST'])
def reload_config():
    logger.info(f"{request.remote_addr}|Reload config")
    try:
        config_loaded = config_manager.load_config('config.yaml')
        if config_loaded:
            return Response("Config reloaded successfully", 200)
        else:
            return Response("Failed to reload config", 500)
    except Exception as e:
        logger.error(f"{request.remote_addr}|{e}")
        pc.error_print(e)
        return Response(str(e), 500)

@api.route('/config/status', methods=['GET'])
def get_config_status():
    logger.info(f"{request.remote_addr}|Get config status")
    try:
        status = config_manager.get_config_status()
        return Response(pc.text2b64(json.dumps(status)), 200)
    except Exception as e:
        logger.error(f"{request.remote_addr}|{e}")
        pc.error_print(e)
        return Response(str(e), 500)

@api.route('/config/hotreload', methods=['POST'])
def toggle_hot_reload():
    logger.info(f"{request.remote_addr}|Toggle hot reload")
    try:
        action = request.args.get('action', 'enable')
        if action == 'enable':
            success = config_manager.enable_hot_reload()
            message = "Hot reload enabled" if success else "Failed to enable hot reload"
        elif action == 'disable':
            config_manager.disable_hot_reload()
            message = "Hot reload disabled"
            success = True
        else:
            return Response("Invalid action. Use 'enable' or 'disable'", 400)
        
        return Response(message, 200 if success else 500)
    except Exception as e:
        logger.error(f"{request.remote_addr}|{e}")
        pc.error_print(e)
        return Response(str(e), 500)

if __name__ == '__main__':
    logger.info('Cleaning cache...')
    pc.clear_cache()
    
    logger.info('Loading config...')
    # Enable hot reload by default - set to False to disable
    config_loaded = config_manager.load_config('config.yaml', enable_hot_reload=True)
    if not config_loaded:
        logger.warning('Failed to load config, using default settings')
    
    logger.info('Config loaded!')
    try:
        start_api()
        worker1_thread = Thread(name='worker_thread',target=queue_run_worker)
        worker1_thread.start()
        while worker1_thread.is_alive():
            worker1_thread.join(1)
    except KeyboardInterrupt:
        logger.info("Ctrl+C pressed...")
        with worker_lock:
            run=False
        sys.exit(1)
    except Exception as e:
        logger.error(f"{e}")
        pc.error_print(e)
        # Cleanup config manager
        config_manager.disable_hot_reload()