import 'dart:async';
import 'dart:typed_data';
import 'dart:math';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:image/image.dart' as img;
import 'package:onnxruntime/onnxruntime.dart';
// import 'package:vector_math/vector_math.dart';
// import 'package:equations/equations.dart';

const int aspoofResolution=80;
const int faceResolution=112;
const int inferResolution=640;
const int inferResolution2=inferResolution*inferResolution;
const arcfaceSrc = <List<double>> [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];

// Convert the Python code to Dart language
List<int> nms(List<List<double>> dets, List<double> scores, double threshold, double iouThreshold) {
  List<double> x1 = dets.map((det) => det[0]).toList();
  List<double> y1 = dets.map((det) => det[1]).toList();
  List<double> x2 = dets.map((det) => det[0]+det[2]).toList();
  List<double> y2 = dets.map((det) => det[1]+det[3]).toList();

  List<double> areas = List.generate(dets.length, (index) => (x2[index] - x1[index] + 1) * (y2[index] - y1[index] + 1));
  List<int> order = List.generate(scores.length, (index) => index);
  order.sort((a, b) => scores[b].compareTo(scores[a]));

  List<int> keep = [];
  while (order.isNotEmpty) {
    int i = order[0];
    if (scores[i]<threshold&&keep.isNotEmpty) {
      break;
    }
    if (keep.isEmpty) debugPrint('scores: ${scores[i]}');
    keep.add(i);
    List<int> rest = order.sublist(1);


    List<double> areasI = rest.map((j) => areas[j]).toList();
    List<double> xx1 = [...rest.map((j) => max(x1[i],x1[j]))];
    List<double> yy1 = [...rest.map((j) => max(y1[i],y1[j]))];
    List<double> xx2 = [...rest.map((j) => min(x2[i],x2[j]))];
    List<double> yy2 = [...rest.map((j) => min(y2[i],y2[j]))];
    List<double> w = List.generate(xx2.length, (index) => max(0,xx2[index]-xx1[index]+1));
    List<double> h = List.generate(yy2.length, (index) => max(0,yy2[index]-yy1[index]+1));
    List<double> inter = List.generate(xx2.length, (index) => w[index] * h[index]);
    List<double> ovr = List.generate(areasI.length, (index) => inter[index]/(areas[i] + areasI[index]-inter[index]));

    order = [];
    for (int j = 0; j < ovr.length; j++) {
      if (ovr[j] <= iouThreshold) {
        order.add(rest[j]);
      }
    }
  }

  return keep;
}


List<double> dot(List<double> S,List<double> project) {
  List<double> R=[];
  for (int i=0;i<S.length;) {
    double sum=0;
    for (int j=0;j<project.length;j++,i++) {
        sum+=project[j]*S[i];
    }
    R.add(sum);
  }
  return R;
}

void softmax(List<double> S,int regMax) {
  for (int i=0;i<S.length;i+=regMax) {
    double sum=0;
    for (int j=0;j<regMax;j++) {
      double v=exp(S[i+j]);
      S[i+j]=v;
      sum+=v;
    }
  for (int j=0;j<regMax;j++) {
      S[i+j]/=sum;
    }
  }
}

//-----------------------------------------------------------------------
  Future<Float32List> imageToFloatTensor(ui.Image image,{double mean=0,double std=255,int resolution=inferResolution}) async {
    int         size = resolution*resolution;
    Float32List fbuf = Float32List(size*3);
    final sbuf       = Uint8List.view((await image.toByteData(format: ui.ImageByteFormat.rawRgba))!.buffer);
    int x0   = 0; 
    int y0   = 0; 
    final double K = 1.0/std;
    for (int i=y0;i<image.height;i++) {
      for (int j=x0;j<image.width;j++) {
        fbuf[i*resolution+j+size*0]=(sbuf[(i*image.width+j)*4+0]-mean)*K;
        fbuf[i*resolution+j+size*1]=(sbuf[(i*image.width+j)*4+1]-mean)*K;
        fbuf[i*resolution+j+size*2]=(sbuf[(i*image.width+j)*4+2]-mean)*K;
      }
    }
    return fbuf;
  }

List<List<double>> distance2bbox(List<List<double>> points, List<List<double>> distance, double maxWidth,double maxHeight,int stride) {
  List<double> x1 = [];
  List<double> y1 = [];
  List<double> x2 = [];
  List<double> y2 = [];

  for (int i = 0; i < points.length; i++) {
    x1.add((points[i][0] - distance[i][0]).clamp(0, maxWidth));
    y1.add((points[i][1] - distance[i][1]).clamp(0, maxHeight));
    x2.add((points[i][0] + distance[i][2]).clamp(0, maxWidth));
    y2.add((points[i][1] + distance[i][3]).clamp(0, maxHeight));
  }

  List<List<double>> result = [];
  for (int i = 0; i < points.length; i++) {
    result.add([x1[i]*stride, y1[i]*stride, x2[i]*stride, y2[i]*stride]);
  }

  return result;
}
//===============================================================================
class YOLOv8Face {
  final double confThreshold = 0.4;
  final double iouThreshold = 0.5;
  final int regMax = 16;
  final List<int> strides = [8, 16, 32];
  final int inputStd = 255;
  late OrtSession  session;
  late String inputName;
  late List<double> project;
  late Map<int,List<List<double>>> anchors;
  YOLOv8Face({ required this.session, }) {
      inputName  =session.inputNames[0];
      project = List<double>.generate(regMax, (i) => i.toDouble());    
      anchors = getAnchors(inferResolution,inferResolution,0.5);

  }

  Map<int,List<List<double>>> getAnchors(int width, int height, double gridCellOffset) {
    var featsHw = [
      for (var i = 0; i < strides.length; i++)
        [
          (height / strides[i]).ceil(),
          (width / strides[i]).ceil(),
        ]
    ];
    Map<int, List<List<double>>> anchorPoints = {};
    for (var i = 0; i < strides.length; i++) {
      int h = featsHw[i][0];
      int w = featsHw[i][1];
      List<double> x = [for (var j = 0; j < w; j++) j + gridCellOffset];
      List<double> y = [for (var j = 0; j < h; j++) j + gridCellOffset];
      List<double> sx = [for (var j = 0; j < h; j++) for (var k = 0; k < w; k++) x[k]];
      List<double> sy = [for (var j = 0; j < h; j++) for (var k = 0; k < w; k++) y[j]];
      anchorPoints[strides[i]] = [
        for (var j = 0; j < sx.length; j++) [sx[j], sy[j]]
      ];
    }   
    return anchorPoints;
  }

   //----------------------------------------------------------------------------
  Future<(List<List<double>>,List<List<double>>)> detect(ui.Image inputImg, double? threshold)  async {
      final runOptions = OrtRunOptions();
      final rgbFloats = await imageToFloatTensor(inputImg);
      final inputOrt = OrtValueTensor.createTensorWithDataList(rgbFloats, [1, 3, inferResolution, inferResolution]);
      final inputs = {inputName:inputOrt};
      final onnxOuts = session.run(runOptions, inputs);
      inputOrt.release();
      runOptions.release();
    // *************************
    var outputs = [(onnxOuts[1]?.value as List)[0], (onnxOuts[2]?.value as List)[0], (onnxOuts[0]?.value as List)[0]];
    return postProcess(outputs, threshold ?? confThreshold);
  }

  (List<List<double>>,List<List<double>>) postProcess(List<dynamic> preds, double threshold) {
    List<List<double>> bboxes = [];
    List<double> scores = [];
    List<List<double>>  landmarks = [];
    for (var i = 0; i < preds.length; i++) {
      var predF = preds[i];
      var stride = inferResolution ~/ predF[0][0].length;
      // pred = predF.transpose((0, 2, 3, 1))
      List<List<double>> bboxPred=[];
      List<double> cls=[];
      List<List<double>> kpts=[];
      for (int b=0;b<predF[0].length;b++) {
        for (int c=0;c<predF[0][0].length;c++) {
          List<double> A=[];
          for (int a=0;a<predF.length;a++) {
            double v=predF[a][b][c];
            A.add(v);
          }
          List<double> S = A.sublist(0,regMax * 4); // (64)
          softmax(S,regMax);
          List<double> D = dot(S,project);
          bboxPred.add(D); // (1600, 4)
          cls.add(1/(1+exp(-A[regMax * 4]))); // (1600, 1)
          kpts.add(A.sublist(regMax * 4+1,regMax * 4+16)); //(1600, 15)
        }
      }
      List<List<double>>? anchorsS = anchors[stride]; // (1600,2)
      List<List<double>> bbox = distance2bbox(anchorsS!, bboxPred, inferResolution.toDouble(), inferResolution.toDouble(),stride); // (1600, 4)
      for (int i=0;i<kpts.length;i++) {
        for (int j=0;j<kpts[i].length;j+=3) {
          kpts[i][j+0]=(kpts[i][j+0]*2+(anchorsS[i][0]-0.5)) * stride;
          kpts[i][j+1]=(kpts[i][j+1]*2+(anchorsS[i][1]-0.5)) * stride;
          kpts[i][j+2]=1/(1+exp(-kpts[i][j+2]));
        }
      }
      bboxes.addAll(bbox); // (8400, 4)
      scores.addAll(cls); // (8400, 1)
      landmarks.addAll(kpts); // (8400, 15)
    }
    // bboxes_wh[:, 2:4] = bboxes[:, 2:4] - bboxes[:, 0:2]  ####xywh
    List<List<double>>    bboxesWH = [];
    List<double>       confidences = []; 
    List<List<double>>  landmarksF = [];
    for (int i=0;i<bboxes.length;i++) {
      if (scores[i]>threshold/2) {
        bboxesWH.add(<double>[bboxes[i][0],bboxes[i][1],bboxes[i][2]-bboxes[i][0],bboxes[i][3]-bboxes[i][1]]);
        confidences.add(scores[i]);
        landmarksF.add(landmarks[i]);
      }
    }
    List<int> indices = nms(bboxesWH, confidences,threshold,iouThreshold);
    if (indices.isNotEmpty) {
        bboxesWH    = indices.map((index) => bboxesWH[index]).toList();
        // confidences = indices.map((index) => confidences[index]).toList();
        landmarksF  = indices.map((index) => landmarksF[index]).toList();
        return (bboxesWH,landmarksF);
    }
    return ([],[]);
  }
}


//-------------------------------------------------
List<double> cMean(List<List<double>> s){
  const int dim = 2;
  List<double> mean = List.filled(dim, 0.0);
  for (int i = 0; i < dim; i++) {
    for (int j = 0; j < s.length; j++) {
      mean[i] += s[j][i];
    }
    mean[i] /= s.length;
  }
  return mean;
}

List<double> cVariance(List<List<double>> s) {
  const int dim = 2;
  List<double> mean = cMean(s);
  List<double> sq = List.filled(dim, 0.0);
  for (int i = 0; i < dim; i++) {
    for (int j = 0; j < s.length; j++) {
      sq[i] += pow(s[j][i]-mean[i],2);
    }
    sq[i] /= s.length;
  }
  return sq;
}

List<List<double>> sub(List<List<double>> s,List<double> mean){
  const int dim = 2;
  List<List<double>> d = List.generate(s.length, (index) => List.filled(dim, 0.0));
  for (int j = 0; j < s.length; j++) {
    for (int i = 0; i < dim; i++) {
      d[j][i] = s[j][i] - mean[i];
    }
  }
  return d;
}

dynamic similarityTransform(List<List<double>> src, List<List<double>> dst) {
  const int num = 5, dim = 2;
  List<double> srcMean = cMean(src); // src_mean = src.mean(axis=0)
  List<double> dstMean = cMean(dst); // dst_mean = dst.mean(axis=0)
  List<List<double>> srcDemean = sub(src,srcMean); // src_demean = src - src_mean
  List<List<double>> dstDemean = sub(dst,dstMean); // dst_demean = dst - dst_mean
  List<List<double>> A = [[0.0,0.0],[0.0,0.0]]; // A = dst_demean.T @ src_demean / num
  for (var i = 0; i < dim; i++) {
    for (var j = 0; j < dim; j++) {
      for (var k = 0; k < num; k++) {
        A[i][j] += dstDemean[k][i] * srcDemean[k][j];
      }
      A[i][j] /= num;
    }
  }
  List<double> d = List.filled(dim, 1.0); //d = np.ones((dim,), dtype=np.double)
  double detA =  A[0][0]*A[1][1] - A[0][1]*A[1][0]; // det = np.linalg.det(A);
  List<List<double>>  T = [[1,0,0],[0,1,0],[0,0,1]]; // T = np.eye(dim + 1, dtype=np.double)
  if (detA==0.0) {
    return T;
  }
  if (detA < 0) {
    d[dim - 1] = -1;
  }
  
  var svdResult = svd(A);
  List<List<double>> U = svdResult[0];
  List<double>       S = svdResult[1];
  List<List<double>> V = svdResult[2];
  
  // T[:dim, :dim] = U @ np.diag(d) @ V
  List<List<double>> m1 = multiply2(U, diag2(d));
  List<List<double>> m2 = multiply2(m1, V);
  for (var i = 0; i < dim; i++) {
    for (var j = 0; j < dim; j++) {
      T[i][j] = m2[i][j];
    }
  }
  List<double> v = cVariance(srcDemean);
  double scale = (S[0]*d[0]+S[1]*d[1]) / (v[0]+v[1]) ; // scale = (S @ d) / src_demean.var(axis=0).sum()
  // T[:dim, dim] = dst_mean - scale * (T[:dim, :dim] @ src_mean.T)
  for (var i = 0; i < dim; i++) {
    T[i][dim] = dstMean[i] - scale * (T[i][0]*srcMean[0]+T[i][1]*srcMean[1]);
  }
  // T[:dim, :dim] *= scale  
  for (var i = 0; i < dim; i++) {
    for (var j = 0; j < dim; j++) {
      T[i][j] *= scale;
    }
  }
  return T;
}

List<dynamic> svd(List<List<double>> m) {
  double y1 = m[1][0] + m[0][1];
  double x1 = m[0][0] - m[1][1];
  double y2 = m[1][0] - m[0][1];
  double x2 = m[0][0] + m[1][1];

  double h1 = sqrt(pow(y1, 2) + pow(x1, 2));
  double h2 = sqrt(pow(y2, 2) + pow(x2, 2));

  double t1 = x1 / h1;
  double t2 = x2 / h2;

  double cc = sqrt((1 + t1) * (1 + t2));
  double ss = sqrt((1 - t1) * (1 - t2));
  double cs = sqrt((1 + t1) * (1 - t2));
  double sc = sqrt((1 - t1) * (1 + t2));

  double c1 = (cc - ss) / 2;
  double s1 = (sc + cs) / 2;
  List<List<double>> u1 = [[c1, -s1], [s1, c1]];

  List<double> d = [(h1 + h2) / 2, (h1 - h2).abs() / 2];

  List<List<double>> dm;
  if (h1 != h2) {
    dm = diag2(d.map((x) => 1 / x).toList());
  } else {
    dm = diag2([1 / d[0], 0]);
  }
  List<List<double>> tu1=transpose2(u1);
  List<List<double>> m1=multiply2(dm, tu1);
  List<List<double>> u2=multiply2(m1, m);
  return [u1, d, u2];
}

List<List<double>> multiply2(List<List<double>> a, List<List<double>> b) {
  List<List<double>> c = [[0,0],[0,0]];
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 2; j++) {
        c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
    }
  }
  return c;
}

List<List<double>> diag2(List<double> values) {
  return [[values[0],0],[0,values[1]]];
}

List<List<double>> transpose2(List<List<double>> m) {
  return [[m[0][0],m[1][0]],[m[0][1],m[1][1]]];
}

List<List<double>> estimateNorm(List<double> landmarks) { // length==15
  List<List<double>> landmarks52 = [];
  for (int i = 0; i < landmarks.length; i += 3) {
    landmarks52.add(landmarks.sublist(i, i + 2));
  }
  List<List<double>> M=similarityTransform(landmarks52,arcfaceSrc);
  return M;
}

Future<ui.Image> cropImage(ui.Image originalImage,List<double> bbox,double scale) async {
    var cx=bbox[0]+bbox[2]/2;
    var cy=bbox[1]+bbox[3]/2;
    var w =bbox[2]*scale;
    var h =bbox[3]*scale;

    var size=min(min(max(w,h),originalImage.width),originalImage.height).toDouble();
    bbox[0]=max(0,cx-size/2);
    bbox[1]=max(0,cy-size/2);
    bbox[2]=min(originalImage.width.toDouble() ,bbox[0]+size);
    bbox[3]=min(originalImage.height.toDouble(),bbox[1]+size);
    bbox[0]=max(0,bbox[2]-size);
    bbox[1]=max(0,bbox[3]-size);
    bbox[2]-=bbox[0];
    bbox[3]-=bbox[1];

    
  
    final ui.PictureRecorder recorder = ui.PictureRecorder();
    final Canvas canvas = Canvas(recorder);
    final Rect cropRect = Rect.fromLTWH(bbox[0], bbox[1], bbox[2],bbox[3]);
    canvas.drawImageRect(originalImage,cropRect,Rect.fromLTWH(0, 0, aspoofResolution.toDouble(),aspoofResolution.toDouble()),Paint(), );
    final picture = recorder.endRecording();
    final ui.Image img  = await picture.toImage(aspoofResolution,aspoofResolution);
    return img;
}


Future<ui.Image> loadAndWarpImage(ui.Image originalImage,List<List<double>> matrix) async {
    // Создание нового изображения с такими же размерами
    final ui.PictureRecorder recorder = ui.PictureRecorder();
    final Canvas canvas = Canvas(recorder);
    // Применить афинное преобразование
    final data= Float64List.fromList([
        matrix[0][0],matrix[1][0],0,0,
        matrix[0][1],matrix[1][1],0,0,
        0,0,1,0,
        matrix[0][2],matrix[1][2],0,1
    ]);
    canvas.transform(data);
    // Нарисовать исходное изображение на canvas
    final paint = Paint();
    const rect = Offset(0,0);
    canvas.drawImage(originalImage, rect, paint);
    // Завершить запись
    final picture = recorder.endRecording();
    final ui.Image img  = await picture.toImage(faceResolution, faceResolution);
    return img;
}


Future <List<double>> getFeature(OrtSession sessionF,ui.Image inputImg) async {
  String inputName  =sessionF.inputNames[0];
  final runOptions = OrtRunOptions();
  final rgbFloats = await imageToFloatTensor(inputImg,mean: 127.5,std: 127.5,resolution: faceResolution);
  final inputOrt = OrtValueTensor.createTensorWithDataList(rgbFloats, [1, 3, faceResolution, faceResolution]);
  final inputs = {inputName:inputOrt};
  final onnxOuts = sessionF.run(runOptions, inputs);
  inputOrt.release();
  runOptions.release();
  List<double> outputs = (onnxOuts[0]?.value as List)[0];
  return outputs;
}

Future <List<double>> aSpoof(OrtSession sessionS,ui.Image inputImg) async {
  String inputName  =sessionS.inputNames[0];
  final runOptions = OrtRunOptions();
  final rgbFloats = await imageToFloatTensor(inputImg,mean: 0,std: 1,resolution: aspoofResolution);
  final inputOrt = OrtValueTensor.createTensorWithDataList(rgbFloats, [1, 3, aspoofResolution, aspoofResolution]);
  final inputs = {inputName:inputOrt};
  final onnxOuts = sessionS.run(runOptions, inputs);
  inputOrt.release();
  runOptions.release();
  List<double> outputs = (onnxOuts[0]?.value as List)[0];
  return outputs;
}

const double threshold  = 0.271;
const double normFactor = 0.729;


List<double> normFeature(List<double> f) {
  double q = sqrt(f.map((e) => e * e).reduce((a, b) => a + b));
  List<double> fn = f.map((e) => e / q).toList();
  return fn;
}

double similarity(List<double> f1n, List<double> f2n) {
  List<double> ff = List.generate(f1n.length,(i) => f1n[i]*f2n[i] );
  return (ff.reduce((a, b) => a + b) - threshold) / normFactor;
}


Map<String, dynamic> checkPose(List<List<double>> matrix, List<double> landmarks,area) { // landmarks.shape==(5,2)
  List<double> c  = [(landmarks[0*3+0] + landmarks[1*3+0]) * 0.5, (landmarks[0*3+1] + landmarks[1*3+1]) * 0.5]; // переносица
  List<double> b  = [(landmarks[3*3+0] + landmarks[4*3+0]) * 0.5, (landmarks[3*3+1] + landmarks[4*3+1]) * 0.5]; // центр рта
  List<double> h  = [landmarks[1*3+0] - landmarks[0*3+0], landmarks[1*3+1] - landmarks[0*3+1]]; // правый глаз - левый глаз
  List<double> v  = [landmarks[2*3+0] - c[0], landmarks[2*3+1] - c[1]]; // нос минус переносица
  List<double> q  = [landmarks[2*3+0] - b[0], landmarks[2*3+1] - b[1]]; // нос минус центр рта
  double    hlen  = max(1e-16,sqrt(h[0] * h[0] + h[1] * h[1]));  // расстояние между глазами
  double    vlen  = max(1e-16,sqrt(v[0] * v[0] + v[1] * v[1])); // расстояние от носа до переносицы
  double    qlen  = max(1e-16,sqrt(q[0] * q[0] + q[1] * q[1])); // расстояние от центра рта до носа
  List<double> hn = [h[0] / hlen, h[1] / hlen];
  List<double> vn = [v[0] / vlen, v[1] / vlen];
  double        L = max(matrix[0][0] * matrix[0][0] + matrix[0][1] * matrix[0][1],matrix[1][0] * matrix[1][0] + matrix[1][1] * matrix[1][1] );

  var angle = acos(min(hn[0],vn[1])); // угол наклона лица 0: хорошо
  var pose = <String, dynamic>{};
  pose['scale'] = L; // масштаб лица.   <1 : хорошо
  pose['distortions'] = (hn[0] * vn[1] - hn[1] * vn[0]).abs(); // искажение лица(перпендикулярность линий глаз-глаз и переносица-нос). 1 : нет искажений
  pose['slope'] = angle * 180 / 3.14159; // наклон лица 0: хорошо
  pose['proportions'] = hlen / vlen; // пропорции лица: отношение расстояний [левый глаз-правый глаз]/[переносица-нос] Варьируется у разных людей от 1.3 до 2х
  pose['pitch'] = qlen / vlen; // пропорции лица по вертикали: отношение расстояний [нос-рот]/[переносица-нос]
  String errors = '';
  if (area<0.2)                       { errors="Требуется более крупный план для распознавания реального фото."; }
  if (pose['scale'] > 1)              { errors="Низкое разрешение. Требуется крупный план."; }
  else if (pose['distortions'] < 0.95) { errors="Перспективные искажения. Держите голову прямо."; }
  else if (pose['proportions'] < 1)   { errors="Наклон головы вбок. Держите голову прямо."; }
  else if (pose['proportions'] > 3)   { errors="Наклон головы вверх. Держите голову прямо."; }
  else if (pose['pitch'] < 0.1)       { errors="Наклон головы вниз. Держите голову прямо."; }
  else if (pose['slope'] > 10)        { errors="Наклон головы. Держите камеру прямо."; }
  pose['errors'] = errors;
  return pose;
}
