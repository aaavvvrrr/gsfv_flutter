#!/usr/bin/env python3
import os
import time

# current_path = os.environ.get('PATH')
# os.environ['PATH'] = r'c:\ProgramData\Anaconda3a\Lib\site-packages\openvino\libs' + os.pathsep + current_path
# print(os.environ['PATH'])

import cv2
import numpy as np
import requests
from openvino.runtime import Core
from backbone.verification_onnx import check_pose

model_name = 'PartialFC'
detector_name = 'SCRFD'
models_folder='models'
device="CPU"
#model_ext='.xml'
model_ext='.onnx'

threshold  = 0.271
normFactor = 0.729

arcface_src = np.expand_dims(np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32), axis=0)

def distance2bbox(points, distance):
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)

def distance2kps(points, distance):
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, 0] + distance[:, i]
        py = points[:, 1] + distance[:, i+1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)

class SCRFD:
    def __init__(self, ie,model_file=None):
        self.model_file = model_file
        self.taskname   = 'detection'
        self.Model      = ie.read_model(model=model_file)
        self.Model      = ie.compile_model(model=self.Model, device_name=device)
        self.center_cache = {}
        self.nms_thresh = 0.4

    
    def forward(self, img, threshold):
        input_mean = 127.5
        input_std = 128.0
        scores_list = []
        bboxes_list = []
        kpss_list = []
        input_size = tuple(img.shape[0:2][::-1])
        blob = cv2.dnn.blobFromImage(img, 1.0/input_std, input_size, (input_mean, input_mean, input_mean), swapRB=True)
        net_outs = self.Model(blob)
        input_height = blob.shape[2]
        input_width = blob.shape[3]
        fmc = 3
        for idx, stride in enumerate([8, 16, 32]):
            scores = net_outs[self.Model.output(idx)]
            bbox_preds = net_outs[self.Model.output(idx + fmc)]
            bbox_preds = bbox_preds * stride
            kps_preds = net_outs[self.Model.output(idx + fmc * 2)] * stride

            height = input_height // stride
            width = input_width // stride
            key = (height, width, stride)
            if key in self.center_cache:
                anchor_centers = self.center_cache[key]
            else:
                anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
                anchor_centers = (anchor_centers * stride).reshape( (-1, 2) )
                anchor_centers = np.stack([anchor_centers]*2, axis=1).reshape( (-1,2) )
                if len(self.center_cache)<100:
                    self.center_cache[key] = anchor_centers

            pos_inds = np.where(scores>=threshold)[0]
            bboxes = distance2bbox(anchor_centers, bbox_preds)
            pos_scores = scores[pos_inds]
            pos_bboxes = bboxes[pos_inds]
            scores_list.append(pos_scores)
            bboxes_list.append(pos_bboxes)
            kpss = distance2kps(anchor_centers, kps_preds)
            #kpss = kps_preds
            kpss = kpss.reshape( (kpss.shape[0], -1, 2) )
            pos_kpss = kpss[pos_inds]
            kpss_list.append(pos_kpss)
        return scores_list, bboxes_list, kpss_list

    def detect(self,det_img,det_scale,detect_threshold):
        scores_list, bboxes_list, kpss_list = self.forward(det_img, detect_threshold)
        scores = np.vstack(scores_list)
        scores_ravel = scores.ravel()
        order = scores_ravel.argsort()[::-1]
        bboxes = np.vstack(bboxes_list) / det_scale
        kpss = np.vstack(kpss_list) / det_scale
        pre_det = np.hstack((bboxes, scores)).astype(np.float32, copy=False)
        pre_det = pre_det[order, :]
        keep = self.nms(pre_det)
        det = pre_det[keep, :]
        kpss = kpss[order,:,:]
        kpss = kpss[keep,:,:]
        area = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
        values = area
        bindex = np.argsort(values)[::-1]  # some extra weight on the centering
        det = det[bindex, :]
        if kpss is not None:
            kpss = kpss[bindex, :]
        return det, kpss

    def nms(self, dets):
        thresh = self.nms_thresh
        x1 = dets[:, 0]
        y1 = dets[:, 1]
        x2 = dets[:, 2]
        y2 = dets[:, 3]
        scores = dets[:, 4]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= thresh)[0]
            order = order[inds + 1]

        return keep

def similarityTransform(src, dst):
    num = src.shape[0]
    dim = src.shape[1]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    A = dst_demean.T @ src_demean / num
    d = np.ones((dim,), dtype=np.double)
    if np.linalg.det(A) < 0: d[dim - 1] = -1
    T = np.eye(dim + 1, dtype=np.double)
    U, S, V = np.linalg.svd(A)
    rank = np.linalg.matrix_rank(A)
    if rank == 0:
        return np.nan * T
    elif rank == dim - 1:
        if np.linalg.det(U) * np.linalg.det(V) > 0:
            T[:dim, :dim] = U @ V
        else:
            s = d[dim - 1]
            d[dim - 1] = -1
            T[:dim, :dim] = U @ np.diag(d) @ V
            d[dim - 1] = s
    else:
        T[:dim, :dim] = U @ np.diag(d) @ V
    scale = 1.0 / src_demean.var(axis=0).sum() * (S @ d)
    T[:dim, dim] = dst_mean - scale * (T[:dim, :dim] @ src_mean.T)
    T[:dim, :dim] *= scale
    return T

def estimate_norm(lmk, image_size=112):
    assert lmk.shape == (5, 2)
    lmk_tran = np.insert(lmk, 2, values=np.ones(5), axis=1)
    min_M = []
    min_index = []
    min_error = float('inf')
    if image_size == 112:
        src = arcface_src
    else:
        src = float(image_size) / 112 * arcface_src
    for i in np.arange(src.shape[0]):
        params=similarityTransform(lmk, src[i])
        M = params[0:2, :]
        results = np.dot(M, lmk_tran.T)
        results = results.T
        error = np.sum(np.sqrt(np.sum((results - src[i])**2, axis=1)))
        #         print(error)
        if error < min_error:
            min_error = error
            min_M = M
            min_index = i
    return min_M, min_index


def norm_crop(img, landmark, image_size=112):
    M, _ = estimate_norm(landmark, image_size)
    return cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0),M

def download_file(path,file,url='https://web3d.gradoservice.ru/files/'):
    os.makedirs(path,exist_ok=True)
    path=os.path.join(path,file)
    url=os.path.join(url,file)
    if os.path.isfile(path): return path
    r = requests.get(url, stream=True)
    if r.status_code != 200: 
        raise RuntimeError("Failed downloading url %s" % url)
    total_length = r.headers.get('content-length')
    with open(path, 'wb') as f:
        if total_length is None:  # no content length header
            for chunk in r.iter_content(chunk_size=1024):
                if chunk: f.write(chunk)
        else:
            print(f'Загрузка модели {file}')
            for i,chunk in enumerate(r.iter_content(chunk_size=1024)):
                f.write(chunk)
                print((' [/]',' [-]',' [\]',' [|]')[i//1024 & 3],end='\r')
    return path


def similarity(F):
    q = [ np.linalg.norm(f) for f in F]
    for i in range(len(F)):
         F[i]= F[i] / q[i]
    return np.sum(F[0] * F[1])-threshold

class FaceValidation(object):
    def __init__(self):
        model_file= download_file(models_folder,model_name+model_ext)
        det_file  = download_file(models_folder,detector_name+model_ext)
        ie                  = Core()
        self.Model          = ie.read_model(model=model_file)
        self.Model          = ie.compile_model(model=self.Model, device_name=device)
        #print(self.Model.input(0))  #output_layer = self.Model.output("boxes")
        self.detectorSCRFD = SCRFD(ie,det_file)

fz=FaceValidation()


def resizeImage(img, input_size):
        input_size = [(i+127) & 0xffff80 for i in input_size]
        im_ratio = float(img.shape[0]) / img.shape[1]
        model_ratio = float(input_size[1]) / input_size[0]
        if im_ratio>model_ratio:
            new_height = input_size[1]
            new_width = int(new_height / im_ratio)
        else:
            new_width = input_size[0]
            new_height = int(new_width * im_ratio)
        det_scale = float(new_height) / img.shape[0]
        resized_img = cv2.resize(img, (new_width, new_height))
        det_img = np.zeros( (input_size[1], input_size[0], 3), dtype=np.uint8 )
        det_img[:new_height, :new_width, :] = resized_img
        return det_img,det_scale

# def calculate_triangle_area(points):
#     x = points[:, 0]
#     y = points[:, 1]
#     A = abs( x[0]*(y[1] - y[2]) + x[1]*(y[2] - y[0]) + x[2]*(y[0] - y[1]) ) / 2.0
#     return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

def crop_image(image,index=0,detect_threshold=0.4):
    scale= min(1,640/max(image.shape))
    size = (int(image.shape[1]*scale),int(image.shape[0]*scale))
    det_img,det_scale=resizeImage(image, size)
    boxes, landmarks = fz.detectorSCRFD.detect(det_img,det_scale,detect_threshold)
    if boxes.shape[0]<1: return [],[],{},[]
    index=index % boxes.shape[0]
    face,M = norm_crop(image, landmark=landmarks[index], image_size=112)
    pose = check_pose(M,landmarks[index],face,image,boxes.shape[0])
    return face,boxes.tolist(),pose,landmarks.tolist()


def verify_ov(img1,img2,detect_threshold,detect_threshold2):
    t1     = time.time()
    img1c,b1,pose1,landmarks1 = crop_image(img1,detect_threshold=detect_threshold)
    if not b1: 
        img1c,b1,pose1,landmarks1 = crop_image(img1,detect_threshold=detect_threshold2)
        if not b1: 
            return {'error':'Лицо на photo1 не обнаружено'}    
    img2c,b2,pose2,landmarks2 = crop_image(img2,detect_threshold=detect_threshold)  
    if not b2: 
        img2c,b2,pose2,landmarks2 = crop_image(img2,detect_threshold=detect_threshold2)  
        if not b2: return {'error':'Лицо на photo2 не обнаружено'}    
    t2     = time.time()
    mean,std=127.5,127.5
    blob   = cv2.dnn.blobFromImages([img1c,img2c], scalefactor=1.0/std, size=(112,112), mean=(mean,mean,mean), swapRB=True)
    F = fz.Model(blob)[fz.Model.output(0)]
    t3     = time.time()
    sim    = similarity(F)/normFactor
    v      = {'similarity':sim}
    i      = f'<br> [PartialFC,SCRFD,OpenVINO] Detection: {t2-t1:.5g}s, Verification: {t3-t2:.5g}s Summary: {t3-t1:.5g}s'
    i     += f'<br> Лицо 1 : {pose1}'
    i     += f'<br> Лицо 2 : {pose2}'
    return {'verify':v,'boxes1':b1,'boxes2':b2,'info':i, 'pose1':pose1,'pose2':pose2,'landmarks1':landmarks1,'landmarks2':landmarks2  }
