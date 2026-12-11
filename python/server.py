#!/usr/bin/env python3
from datetime import datetime, timedelta
import base64
import cgi
import json
import logging
import math
import os
import sys
import time
import threading
from http.server import (HTTPServer, SimpleHTTPRequestHandler,
                         ThreadingHTTPServer)
from io import BytesIO
from socketserver import ThreadingMixIn

import matplotlib
import matplotlib.pyplot as plt
import cv2
import numpy as np
import requests


logname='logs/gsfv_log'
os.makedirs(logname.split('/')[0],exist_ok=True)

def setLogger(name,quiet=False):
    logger      = logging.getLogger(name)
    handlers    = [logging.FileHandler(name+'.txt')]
    if not quiet : 
        handlers.append(logging.StreamHandler())
    format      = logging.Formatter('%(asctime)s - %(message)s')
    for h in handlers: 
        h.setFormatter(format)
        logger.addHandler(h)
    logger.setLevel(logging.INFO)
    logger.info(" Старт")
    return logger

gstat_file='stat_graph.png'

matplotlib.rcParams.update({'font.size': 6})

class Stat():
    @staticmethod
    def  update(time_offset=0):
        last_time   = datetime.now()
        if time_offset: 
            last_time=last_time-timedelta(minutes=time_offset)
        Stat.day    = last_time.strftime("%d %h")
        Stat.hour   = Stat.day+last_time.strftime(", %Hh")
    def __init__(self):
        self.total=0
        self.hours=[]
        self.days=[]
    def __call__(self):
        self.total+=1
        if self.hours and self.hours[-1][0]==Stat.hour: 
            self.hours[-1][1]+=1
        else:                          
            self.hours.append([Stat.hour,1])
            if len(self.hours)>24: self.hours.pop(0)
        if self.days and self.days[-1][0]==Stat.day: 
            self.days[-1][1]+=1
        else:                          
            self.days.append([Stat.day,1])
            if len(self.days)>30: self.days.pop(0)

stats={}
common_stat=Stat()

def get_stat_graph(addr):
    stat=common_stat if addr=='gstat' else stats.get(addr,Stat())
    fig, (ax1,ax2) = plt.subplots(nrows=2)
    fig.suptitle(str(datetime.now()))
    hdates  = [date for date,num in stat.hours]
    htraffic= [num  for date,num in stat.hours]
    ddates  = [date for date,num in stat.days]
    dtraffic= [num  for date,num in stat.days]

    ax1.plot(hdates, htraffic)
    ax1.set_title('Статистика запросов за 24 часа')
    ax2.plot(ddates, dtraffic)
    ax2.set_title('Статистика запросов за 30 дней')

    for ax in ax1, ax2:
        ax.grid(True)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    plt.subplots_adjust(hspace=1,bottom=0.15)
    plt.savefig(gstat_file,dpi=150)


def get_stat():
    Stat.update()
    users_today,requests_today=[0]*2
    for s in stats.values():
        if s.days and s.days[-1][0]==Stat.day: 
            users_today+=1
            requests_today+=s.days[-1][1]

    stat={'requests':{ 
        'users_total'    : len(stats),
        'users_today'    : users_today,
        'requests_total' : common_stat.total,
        'requests_today' : requests_today,
        },
        'users':{}
    }        
    for user,s in stats.items():
        stat['users'][user]={'total':s.total,'today':s.days[-1][1] if s.days[-1][0]==Stat.day else 0}
    return stat

def update_stats(addr,time_offset=0):
    if not addr in stats: stats[addr]=Stat()
    Stat.update(time_offset)
    common_stat()
    stats[addr]()

def gen_stats():
    import random
    clients=[ f'{random.randint(50,400)}.{random.randint(50,400)}.{random.randint(1,99)}.{random.randint(1,99)}' for i in range(16)]
    random_numbers = [[random.randint(0, 43200),random.randint(0, len(clients)-1)] for _ in range(43200)]
    random_numbers.sort(reverse=True)
    for t in random_numbers:
        update_stats(clients[t[1]],t[0])

class PythonServer(SimpleHTTPRequestHandler):
    lock = threading.Lock()
    def end_headers(self):
        no_cache_list=['/'+gstat_file,'/gstat.html']
        if any(s in self.path for s in no_cache_list):
            self.send_header("Cache-Control", "no-store")
        SimpleHTTPRequestHandler.end_headers(self)
    def reply(self,data,type='application/json'):
        if 'json' in type and not isinstance(data,str): data = json.dumps(data)
        data=data.encode('utf-8', 'surrogateescape')    
        self.send_response(200)
        self.send_header("Content-type", f"{type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header("Last-Modified",self.date_time_string(time.time()))
        SimpleHTTPRequestHandler.end_headers(self)
        self.wfile.write(data)

    def set_headers(self):
        self.send_response_only(200)
        self.send_header('Server', self.version_string())
        self.send_header('Date', self.date_time_string())

        self.send_header('content-type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        SimpleHTTPRequestHandler.end_headers(self)    
    def do_GET(self):
        try:
            if self.path.startswith('/gstat'):
                global gstat_file
                gstat_file='stat_graph.png'
                try    :os.remove(gstat_file)
                except: ...
                ThreadingHTTPServer.gstat_addr = self.path.split('/')[-1]
                self.path='/gstat.html'
            if self.path=='/':
                self.path='/README.html'
            if self.path=='/log':
                self.path='/'+logname+'.txt'
            if os.path.splitext(self.path)[-1].lower() in ['.py','.onnx','.pt','.pth']:
                return
            if self.path=='/stat' or self.path=='/statistics':
                stat=get_stat()
                self.reply(stat)    
            else:
                SimpleHTTPRequestHandler.do_GET(self) 
        except Exception as e: 
            logger.info(f'Exception: {e}')
            self.send_response(500)    
    def do_POST(self):
        try:
            t  = time.time()
            id = int((t-math.floor(t))*100000)
            x_real_ip    = self.headers.get('X-Real-IP')
            if not  x_real_ip: x_real_ip=self.client_address[0]
            logger.info(f'post, {x_real_ip}, {id}, time: {t}')
            content_type = self.headers.get('content-type')
            ctype, pdict = cgi.parse_header(content_type)
            pdict['boundary'] = bytes(pdict['boundary'], "utf-8")
            content_len = int(self.headers.get('Content-length'))
            pdict['CONTENT-LENGTH'] = content_len        
            if ctype == 'multipart/form-data':
                fields = cgi.parse_multipart(self.rfile, pdict)
                unsupported=''
                unknown    =''
                threshold,threshold2 = 0.4,0.3
                P=[]
                for name in fields:
                    for s in fields.get(name):
                        logger.info(name)
                        if isinstance(s,str):
                            if s.startswith('http'):
                                s=requests.get(s).content
                            elif s.startswith('data:image/'):    
                                ss=s.split(',',1)[1]
                                s = base64.b64decode(ss)
                        if name=='photo1': 
                            with BytesIO(s) as stream:
                                img1 = cv2.imdecode(np.fromstring(stream.read(), np.uint8),cv2.IMREAD_COLOR)
                        elif name=='photo2': 
                            with BytesIO(s) as stream:
                                img2 = cv2.imdecode(np.fromstring(stream.read(), np.uint8),cv2.IMREAD_COLOR)
                        elif name=='threshold': 
                            threshold=float(s)
                        elif name=='threshold2': 
                            threshold2=float(s)
                        elif name in ['norm','nn','detector','db','analyse','multi']: 
                                unsupported+=name
                        else :  unknown+=name
                if 'img1' in locals() and 'img2' in locals():    
                    self.lock.acquire()
                    try:
                        P=verify(img1,img2,threshold,threshold2)
                    finally:
                        self.lock.release()            
                    if unknown!='' : 
                        P['unknown options']=f' ! Неизвестная опция {unknown} '
                        logger.info(f'! unknown: [{unknown}]')
                    if unsupported!='' : 
                        P['unsupported warnings']=f' ! Опции [{unsupported}] не поддерживаются в приложении для промышленного сервера. Пожалуйста, удалите.'
                        logger.info(f'! unsupported: [{unsupported}]')
                    self.set_headers()
                    report=json.dumps(P)
                    self.wfile.write(bytes(report,encoding = "utf8"))
                    update_stats(x_real_ip)
                    logger.info(report[:32])
                else: 
                    self.send_response(206)    
                logger.info(f'request {id} done, elapsed time: {time.time() - t}')
        except Exception as e: 
            logger.info(f'Exception: {e}')
            self.send_response(500)    

class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    gstat_addr=None
    def service_actions(self):
        if ThreadingHTTPServer.gstat_addr:
            try      :  get_stat_graph(ThreadingHTTPServer.gstat_addr)            
            except   :  ...
            finally  :  ThreadingHTTPServer.gstat_addr=None
        pass

def start_server(port,quiet=False):
    global logger
    logger= setLogger(logname,quiet)
    server = ThreadingHTTPServer(('', port), PythonServer)
    logger.info(f"Server started, port {port}, curdir {os.getcwd()}")
    try   : server.serve_forever()
    except: sys.exit(0)    


if __name__ == "__main__":
    port=8080
    engine='onnx'
    for arg in sys.argv[1:]:
        if arg=='onnx'      : engine='onnx'
        elif arg=='openvino': engine='openvino'
        elif arg.isdigit():
            port=int(arg)
        else: print('Bad argument: ',arg)
    if engine=='onnx':
        from backbone.verification_onnx import verify_onnx
        verify=verify_onnx
    else:
        from backbone.verification import verify_ov
        verify=verify_ov

    start_server(port,False)
