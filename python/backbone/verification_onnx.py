#!/usr/bin/env python3
import multiprocessing
import math
import os
import time

import cv2
import numpy as np
import onnxruntime as ort
import requests

providers=['CUDAExecutionProvider','CPUExecutionProvider']
model_name = 'PartialFC'
# detector_name = 'SCRFD'
detector_name='yolov8n-face'
models_folder='models'

threshold  = 0.271
normFactor = 0.729

arcface_src = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)

def nms(dets,thresh,scores=None):
    # thresh = self.nms_thresh
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    if scores is None:
        x2 = dets[:, 2]
        y2 = dets[:, 3]
        scores = dets[:, 4]
    else:
        x2 = dets[:, 2]+x1
        y2 = dets[:, 3]+y1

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

def distance2kps(points, distance):
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, 0] + distance[:, i]
        py = points[:, 1] + distance[:, i+1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)

def distance2bbox(points, distance, max_shape=None):
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    if max_shape is not None:
        x1 = np.clip(x1, 0, max_shape[1])
        y1 = np.clip(y1, 0, max_shape[0])
        x2 = np.clip(x2, 0, max_shape[1])
        y2 = np.clip(y2, 0, max_shape[0])
    return np.stack([x1, y1, x2, y2], axis=-1)


class YOLOv8_face:
    def __init__(self,model_file ='models/yolov8n-face.onnx', conf_thres=0.4, iou_thres=0.5,device='AUTO',engine='onnx'):
        self.conf_threshold = conf_thres
        self.iou_threshold = iou_thres
        # Initialize model
        self.engine=engine
        providers=['CUDAExecutionProvider','CPUExecutionProvider']
        if device=='CPU': providers=providers[1:]
        self.session = ort.InferenceSession(model_file, providers=providers)
        outputs = self.session.get_outputs()
        self.output_names = [o.name for o in outputs]
        self.input_name   = self.session.get_inputs()[0].name
        self.reg_max        = 16
        self.project = np.arange(self.reg_max)
        self.strides = (8, 16, 32)
        self.center_cache={}
        self.input_std=255

    def get_anchors(self, width,height, grid_cell_offset=0.5):
        key = width+height*1024
        if not key in self.center_cache: 
            feats_hw = [(math.ceil(height / self.strides[i]), math.ceil(width / self.strides[i])) for i in range(len(self.strides))]
            """Generate anchors from features."""
            anchor_points = {}
            for i, stride in enumerate(self.strides):
                h,w = feats_hw[i]
                x = np.arange(0, w) + grid_cell_offset  # shift x
                y = np.arange(0, h) + grid_cell_offset  # shift y
                sx, sy = np.meshgrid(x, y)
                anchor_points[stride] = np.stack((sx, sy), axis=-1).reshape(-1, 2)
            self.center_cache[key]=anchor_points
        return self.center_cache[key]

    def softmax(self, x, axis=1):
        x_exp = np.exp(x)
        x_sum = np.sum(x_exp, axis=axis, keepdims=True)
        s = x_exp / x_sum
        return s
    
    def __call__(self, input_img,det_scale,origin,threshold=None):
        self.input_width =input_img.shape[1]
        self.input_height=input_img.shape[0]
        self.anchors=self.get_anchors(self.input_width,self.input_height, grid_cell_offset=0.5)
        blob = cv2.dnn.blobFromImage(input_img, 1.0/self.input_std,swapRB=True)
        if self.engine == 'onnx':
            onnx_outs = self.session.run(self.output_names, {self.input_name : blob})
            outputs=[onnx_outs[1],onnx_outs[2],onnx_outs[0]]
        else:    
            ov_outs = self.Model(blob)
            outputs=[ov_outs[self.Model.output(1)],ov_outs[self.Model.output(2)],ov_outs[self.Model.output(0)]]

        # Perform inference on the image
        det_bboxes, det_conf, landmarks = self.post_process(outputs,threshold or self.conf_threshold)
        if det_bboxes is not None:
            boxes = np.hstack((det_bboxes, det_conf.reshape(-1,1)))
            boxes[:,:2] -= origin
            boxes[:,:4] /= det_scale
            boxes[:,2:4]+= boxes[:,:2]
            landmarks = landmarks.reshape((-1, 5, 3))[:,:,:2]
            landmarks -=origin
            landmarks /=det_scale
            return boxes, landmarks
        return np.array([]),np.array([])

    def post_process(self, preds,threshold):
        bboxes, scores, landmarks = [], [], []
        for i, pred in enumerate(preds):
            stride = int(self.input_height/pred.shape[2])
            pred = pred.transpose((0, 2, 3, 1))
            
            box = pred[..., :self.reg_max * 4]
            cls = 1 / (1 + np.exp(-pred[..., self.reg_max * 4:-15])).reshape((-1,1))
            kpts = pred[..., -15:].reshape((-1,15)) ### x1,y1,score1, ..., x5,y5,score5

            tmp = box.reshape(-1, 4, self.reg_max)
            bbox_pred = self.softmax(tmp, axis=-1)
            bbox_pred = np.dot(bbox_pred, self.project).reshape((-1,4))

            bbox = distance2bbox(self.anchors[stride], bbox_pred, max_shape=(self.input_height, self.input_width)) * stride
            kpts[:, 0::3] = (kpts[:, 0::3] * 2.0 + (self.anchors[stride][:, 0].reshape((-1,1)) - 0.5)) * stride
            kpts[:, 1::3] = (kpts[:, 1::3] * 2.0 + (self.anchors[stride][:, 1].reshape((-1,1)) - 0.5)) * stride
            kpts[:, 2::3] = 1 / (1+np.exp(-kpts[:, 2::3]))

            bboxes.append(bbox)
            scores.append(cls)
            landmarks.append(kpts)

        bboxes = np.concatenate(bboxes, axis=0)
        scores = np.concatenate(scores, axis=0)
        landmarks = np.concatenate(landmarks, axis=0)
    
        bboxes_wh = bboxes.copy()
        bboxes_wh[:, 2:4] = bboxes[:, 2:4] - bboxes[:, 0:2]  ####xywh
        # classIds = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)  ####max_class_confidence
        
        mask = confidences>threshold
        bboxes_wh = bboxes_wh[mask]  ###合理使用广播法则
        if len(bboxes_wh) > 0:
            confidences = confidences[mask]
            # classIds = classIds[mask]
            landmarks = landmarks[mask]
            
            indices = cv2.dnn.NMSBoxes(bboxes_wh.tolist(), confidences.tolist(), threshold,
                                    self.iou_threshold).flatten()
            # indices2 = nms(bboxes_wh,self.iou_threshold, confidences)
            if len(indices) > 0:
                mlvl_bboxes = bboxes_wh[indices]
                confidences = confidences[indices]
                # classIds = classIds[indices]
                landmarks = landmarks[indices]
                return mlvl_bboxes, confidences, landmarks
        
        return None,None,None


class SCRFD:
    def __init__(self, model_file=None, session=None,providers=['CPUExecutionProvider']):
        ort.set_default_logger_severity(3)
        self.model_file = model_file
        self.session = session
        self.taskname = 'detection'
        self.batched = False
        if self.session is None:
            self.session = ort.InferenceSession(self.model_file, providers=providers)
        self.center_cache = {}
        self.nms_thresh = 0.4
        self._init_vars()

    def _init_vars(self):
        input_cfg = self.session.get_inputs()[0]
        input_name = input_cfg.name
        outputs = self.session.get_outputs()
        if len(outputs[0].shape) == 3:
            self.batched = True
        output_names = []
        for o in outputs:
            output_names.append(o.name)
        self.input_name = input_name
        self.output_names = output_names
        self.input_mean = 127.5
        self.input_std = 128.0
        self.use_kps = False
        self._anchor_ratio = 1.0
        self._num_anchors = 1
        if len(outputs)==6:
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
        elif len(outputs)==9:
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
            self.use_kps = True
        elif len(outputs)==10:
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self._num_anchors = 1
        elif len(outputs)==15:
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self._num_anchors = 1
            self.use_kps = True

    
    def forward(self, img, threshold):
        scores_list = []
        bboxes_list = []
        kpss_list = []
        input_size = tuple(img.shape[0:2][::-1])
        blob = cv2.dnn.blobFromImage(img, 1.0/self.input_std, input_size, (self.input_mean, self.input_mean, self.input_mean), swapRB=True)
        net_outs = self.session.run(self.output_names, {self.input_name : blob})

        input_height = blob.shape[2]
        input_width = blob.shape[3]
        fmc = self.fmc
        for idx, stride in enumerate(self._feat_stride_fpn):
            if self.batched:# If model support batch dim, take first output
                scores = net_outs[idx][0]
                bbox_preds = net_outs[idx + fmc][0]
                bbox_preds = bbox_preds * stride
                if self.use_kps:
                    kps_preds = net_outs[idx + fmc * 2][0] * stride
            else: # If model doesn't support batching take output as is
                scores = net_outs[idx]
                bbox_preds = net_outs[idx + fmc]
                bbox_preds = bbox_preds * stride
                if self.use_kps:
                    kps_preds = net_outs[idx + fmc * 2] * stride
            height = input_height // stride
            width = input_width // stride
            key = (height, width, stride)
            if key in self.center_cache:
                anchor_centers = self.center_cache[key]
            else:
                anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
                anchor_centers = (anchor_centers * stride).reshape( (-1, 2) )
                if self._num_anchors>1:
                    anchor_centers = np.stack([anchor_centers]*self._num_anchors, axis=1).reshape( (-1,2) )
                if len(self.center_cache)<100:
                    self.center_cache[key] = anchor_centers

            pos_inds = np.where(scores>=threshold)[0]
            bboxes = distance2bbox(anchor_centers, bbox_preds)
            pos_scores = scores[pos_inds]
            pos_bboxes = bboxes[pos_inds]
            scores_list.append(pos_scores)
            bboxes_list.append(pos_bboxes)
            if self.use_kps:
                kpss = distance2kps(anchor_centers, kps_preds)
                #kpss = kps_preds
                kpss = kpss.reshape( (kpss.shape[0], -1, 2) )
                pos_kpss = kpss[pos_inds]
                kpss_list.append(pos_kpss)
        return scores_list, bboxes_list, kpss_list


    def __call__(self, det_img,det_scale,origin,detect_threshold=None):
        scores_list, bboxes_list, kpss_list = self.forward(det_img, detect_threshold)
        scores = np.vstack(scores_list)
        scores_ravel = scores.ravel()
        order = scores_ravel.argsort()[::-1]
        bboxes = np.vstack(bboxes_list) / det_scale
        if self.use_kps:
            kpss = np.vstack(kpss_list) / det_scale
        pre_det = np.hstack((bboxes, scores)).astype(np.float32, copy=False)
        pre_det = pre_det[order, :]
        keep = nms(pre_det,self.nms_thresh)
        det = pre_det[keep, :]
        if self.use_kps:
            kpss = kpss[order,:,:]
            kpss = kpss[keep,:,:]
        else:
            kpss = None
        area = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
        values = area
        bindex = np.argsort(values)[::-1]  # some extra weight on the centering
        det = det[bindex, :]
        if kpss is not None:
            kpss = kpss[bindex, :]
        return det, kpss

# def svd(m):
#     y1, x1 = (m[1, 0] + m[0, 1]), (m[0, 0] - m[1, 1])
#     y2, x2 = (m[1, 0] - m[0, 1]), (m[0, 0] + m[1, 1])

#     h1 = np.hypot(y1, x1)
#     h2 = np.hypot(y2, x2)
    
#     t1 = x1 / h1
#     t2 = x2 / h2

#     cc = np.sqrt((1 + t1) * (1 + t2))
#     ss = np.sqrt((1 - t1) * (1 - t2))
#     cs = np.sqrt((1 + t1) * (1 - t2))
#     sc = np.sqrt((1 - t1) * (1 + t2))

#     c1, s1 = (cc - ss) / 2, (sc + cs) / 2,
#     u1 = np.asarray([[c1, -s1], [s1, c1]])

#     d = np.asarray([(h1 + h2) / 2, abs((h1 - h2) / 2)])

#     if h1 != h2:
#         dm = np.diag(1 / d)
#     else:
#         dm = np.diag([1 / d[0], 0])
#     m1=dm.dot(u1.T)
#     u2=m1.dot(m)

#     return u1, d, u2

def similarityTransform(src, dst):
    num = 5
    dim = 2
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    A = dst_demean.T @ src_demean / num
    d = np.ones((dim,), dtype=np.double)
    det = np.linalg.det(A)
    T = np.eye(dim + 1, dtype=np.double)
    if det==0: return T

    if det < 0: 
        d[dim - 1] = -1
    
    #U, S, V = svd(A)
    U, S, V = np.linalg.svd(A)
    T[:dim, :dim] = U @ np.diag(d) @ V
    scale = (S @ d) / src_demean.var(axis=0).sum()
    T[:dim, dim] = dst_mean - scale * (T[:dim, :dim] @ src_mean.T)
    T[:dim, :dim] *= scale
    return T

def estimate_norm(lmk, image_size=112):
    assert lmk.shape == (5, 2)
    if image_size == 112:
        src = arcface_src
    else:
        src = float(image_size) / 112 * arcface_src
    params=similarityTransform(lmk, src)
    return params[0:2, :]


def norm_crop(img, landmark, image_size=112):
    M = estimate_norm(landmark, image_size)
    I = cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0)
    return I,M


def similarity(F):
    q = [ np.linalg.norm(f) for f in F]
    for i in range(len(F)):
         F[i]= F[i] / q[i]
    return np.sum(F[0] * F[1])-threshold

class FaceValidation(object):
    def __init__(self):
        ort.set_default_logger_severity(3)
        o = ort.SessionOptions()
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        o.intra_op_num_threads = multiprocessing.cpu_count()
        model_file= os.path.join(models_folder,model_name+'.onnx')
        det_file  = os.path.join(models_folder,detector_name+'.onnx')
        self.Model =  ort.InferenceSession(model_file, sess_options=o,providers=providers)
        if 'YOLO' in detector_name.upper():
            self.detector = YOLOv8_face(det_file)
        else:
            self.detector = SCRFD(det_file,providers=providers)

fz=FaceValidation()

def get_feature(img):
    mean,std=127.5,127.5
    blob   = cv2.dnn.blobFromImages(img, scalefactor=1.0/std, size=(112,112), mean=(mean,mean,mean), swapRB=True)
    F = fz.Model.run( None,{'input.1': blob} )[0]
    return F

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
        x0=(input_size[0]-new_width)//2
        y0=(input_size[1]-new_height)//2

        det_img[y0:y0+new_height, x0:x0+new_width, :] = resized_img
        return det_img,det_scale,np.array((x0,y0))



def crop_image(image,index=0,detect_threshold=0.4):
    scale= min(1,640/max(image.shape))
    size =  [640,640] if 'YOLO' in detector_name.upper() else (int(image.shape[1]*scale),int(image.shape[0]*scale))
    det_img,det_scale,origin=resizeImage(image, size)
    boxes, landmarks = fz.detector(det_img,det_scale,origin,detect_threshold)
    if boxes.shape[0]<1: return [],[],{},[]
    index=index % boxes.shape[0]
    face,M = norm_crop(image, landmark=landmarks[index], image_size=112)
    pose = check_pose(M,landmarks[index],face,image,boxes.shape[0])
    return face,boxes.tolist(),pose,landmarks.tolist()

def check_pose(M,landmarks,face,image,nfaces):
    c = (landmarks[0]+landmarks[1])*0.5 # переносица
    b = (landmarks[3]+landmarks[4])*0.5 # центр рта
    h = landmarks[1]-landmarks[0] # правый глаз - левый глаз
    v = landmarks[2]-c # нос минус переносица
    q = landmarks[2]-b # нос минус центр рта
    hlen = max(1e-16,np.linalg.norm(h))
    vlen = max(1e-16,np.linalg.norm(v)) # расстояние от носа до переносицы
    qlen = max(1e-16,np.linalg.norm(q)) # расстояние от центра рта до носа
    hn   = h/hlen
    vn   = v/vlen
    L    = np.maximum(1e-16,np.linalg.norm(M,axis=0))
    N    = 1./L
    angle = math.acos(min(hn[0],vn[1])) # угол наклона лица 0: хорошо
    pose={}
    pose['scale']       = min(N[0],N[1]) # масштаб лица.   1 : хорошо
    pose['distortions'] = abs(float(np.cross(hn,vn))) # искажение лица(перпендикулярность линий глаз-глаз и переносица-нос). 1 : нет искажений
    pose['part']        = N[0]*N[1]*face.shape[0]*face.shape[1]/(image.shape[0]*image.shape[1]) # часть фото, которое занимает лицо, чем больше тем лучше
    pose['slope']       = angle*180/3.14159 # наклон лица 0: хорошо
    pose['num_faces']   = nfaces
    pose['proportions'] = float(hlen/vlen) # пропорции лица: отношение расстояний [левый глаз-правый глаз]/[переносица-нос] Варьируется у разных людей от 1.3 до 2х
    pose['pitch']       = float(qlen/vlen) # пропорции лица по вертикали: отношение расстояний [переносица-рот]/[переносица-нос]
    pose['errors']      = []
    if pose['num_faces']>1      : pose['errors']+=["Обнаружено несколько лиц"]
    if pose['scale']<0.8        : pose['errors']+=["Лицо имеет низкое разрешение"]
    if pose['distortions']<0.9  : pose['errors']+=["Лицо имеет перспективные искажения: линии [левый глаз-правый глаз] и [переносица-нос] не перпендикулярны"]
    if pose['part']<0.2         : pose['errors']+=["Лицо занимает незначительную часть снимка"]
    if pose['slope']>30         : pose['errors']+=["Линии лица [левый глаз-правый глаз],[переносица-нос] имеют существенный наклон"]
    if pose['proportions']>3    : pose['errors']+=["Большой наклон лица вверх"]
    if pose['proportions']<1    : pose['errors']+=["Большой поворот лица вбок"]
    return pose

def verify_onnx(img1,img2,detect_threshold,detect_threshold2):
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
    F      = get_feature([img1c,img2c])
    t3     = time.time()
    sim    = similarity(F)/normFactor
    v      = {'similarity':sim}
    i      = f'<br> [PartialFC,SCRFD,ONNX] Detection: {t2-t1:.5g}s, Verification: {t3-t2:.5g}s Summary: {t3-t1:.5g}s'
    i     += f'<br> Лицо 1 : {pose1}'
    i     += f'<br> Лицо 2 : {pose2}'
    return {'verify':v,'boxes1':b1,'boxes2':b2,'info':i, 'pose1':pose1,'pose2':pose2,'landmarks1':landmarks1,'landmarks2':landmarks2  }
