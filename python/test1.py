#!/usr/bin/env python3
import json
import requests

server = 'http://localhost:8080'

if __name__ == '__main__':
    response = requests.post(server, files={ 'photo1': open('images/img.png', 'rb'), 'photo2': open('images/a3.jpg', 'rb'),'threshold':'0.5','threshold2':'0.3' })
    print(response.text)
