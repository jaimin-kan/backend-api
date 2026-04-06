import sys
import time
import threading
from threading import Thread
from flask import Flask, request,Response
from waitress import serve
lock=threading.Lock()



api = Flask(__name__)
run=True


my_queue=[1,2,3]

@api.route('/add', methods=['GET'])
def add():
    my_queue.append(request.args.get('item'))
    return Response("Added!", 200)

def worker(id):
    with lock:
        play=run
    while play:
        print(f"{id}-working-{my_queue}")
        with lock:
            play=run
        # time.sleep(1)

if __name__ == '__main__':
    server_thread = Thread(target=serve,args=(api,),kwargs={'host':"0.0.0.0",'port': 5001})
    server_thread.daemon=True
    
    worker1_thread = Thread(target=worker,args=(1,))
    worker2_thread = Thread(target=worker,args=(2,))
    
    try:
        server_thread.start()
        worker1_thread.start()
        worker2_thread.start()
        while worker1_thread.is_alive() or worker2_thread.is_alive():
            worker1_thread.join(1)
            worker2_thread.join(1)

    except KeyboardInterrupt:
        print("Ctrl+C pressed...")
        with lock:
            run=False
        sys.exit(1)