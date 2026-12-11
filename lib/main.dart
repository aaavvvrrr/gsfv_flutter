import 'dart:async';
// import 'dart:typed_data';
import 'dart:io';
import 'dart:math';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:onnxruntime/onnxruntime.dart';
import 'package:camera/camera.dart';
import 'package:flutter/services.dart';

import 'processing.dart';
// import 'package:image_cropper/image_cropper.dart';
// const modelFiles='assets/models/mfn.onnx';
const modelFiles='assets/models/PartialFC.onnx';
const detectorFile='assets/models/yolov8n-face.onnx';

const aspoof1File='assets/models/2.7_80x80_MiniFASNetV2.onnx';
const aspoof2File='assets/models/4_0_0_80x80_MiniFASNetV1SE.onnx';

const defaultThreshold = 0.915;

List<List<dynamic>> faces=[];

// List<String> files=['image_F1.jpg','image_F2.jpg','image_T1.jpg'];
int counter=0;

//-----------------------------------------------------------------------
Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final cameras = await availableCameras();
  final cFront = cameras.firstWhere((camera) => camera.lensDirection == CameraLensDirection.front, orElse: () => cameras.first);
  final cRare  = cameras.firstWhere((camera) => camera.lensDirection == CameraLensDirection.back, orElse: () => cameras.last);
  // Инициализация среды
  OrtEnv.instance.init();
  runApp(
    MaterialApp(
      theme: ThemeData(colorScheme: ColorScheme.fromSeed(seedColor: Colors.indigo), useMaterial3: true ),
      home: TakePictureScreen( camera2: cRare,camera1: cFront ),
    ),
  );
}
//-----------------------------------------------------------------------
class TakePictureScreen extends StatefulWidget {
  const TakePictureScreen({super.key,required this.camera1,required this.camera2, });
  final CameraDescription camera1;
  final CameraDescription camera2;
  @override
  TakePictureScreenState createState() => TakePictureScreenState();
}
//-----------------------------------------------------------------------
class TakePictureScreenState extends State<TakePictureScreen> {
  late CameraController _controller;
  late Future<void> _initializeControllerFuture;
  int acam=0,modelType=1;
  OrtSession? sessionD;
  OrtSession? sessionF;
  OrtSession? sessionS1;
  OrtSession? sessionS2;

    @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
          title: const Text('Сделайте фото'),
          centerTitle: true,
          toolbarHeight: 64,
          actions: <Widget>[
            IconButton(
              icon: Icon(acam==0? Icons.cameraswitch_outlined:Icons.camera_front_outlined,size: 40,),
              onPressed: () {
                acam^=1; 
                _initCameraController(acam==0 ? widget.camera1:widget.camera2).then((_) {
                  if (mounted) setState(() {});
                });
              }
            ),
          ],
        ),      
      
      body: FutureBuilder<void>(
        future: _initializeControllerFuture,
        builder: (context, snapshot) {
          if (snapshot.connectionState == ConnectionState.done) {
            return Center(child: CameraPreview(_controller));
          } else {  
            return const Center(child: CircularProgressIndicator());
          }
        },
      ),
      floatingActionButton: FloatingActionButton(
        onPressed: () async {
          try {
            await _initializeControllerFuture;
            final xfile  = await _controller.takePicture();
            final resolution = _controller.value.previewSize;
            final portrait = [0,2].contains(_controller.value.deviceOrientation.index);
            debugPrint('resolution: $resolution portrait: $portrait');
            if (!context.mounted) return;
            infer(xfile.path,portrait);
          } catch (e) {
            // If an error occurs, log the error to the console.
            debugPrint(e.toString());
          }
        },
        child: const Icon(Icons.camera_alt,size: 40,),
      ),
    );
  }

  Future<void> _initCameraController(CameraDescription cameraDescription) async {
    _controller = CameraController(cameraDescription,ResolutionPreset.medium,);
    _initializeControllerFuture = _controller.initialize();
    setState(() {});
  }

  // Создание сеанса
  void createORTsession() async {
    final sessionOptions = OrtSessionOptions();
    final rawFileD   = await rootBundle.load(detectorFile);
    final rawFileF   = await rootBundle.load(modelFiles);
    final rawFileS1 = await rootBundle.load(aspoof1File);
    final rawFileS2 = await rootBundle.load(aspoof2File);
    final bytesD = rawFileD.buffer.asUint8List();
    final bytesF = rawFileF.buffer.asUint8List();
    final bytesS1 = rawFileS1.buffer.asUint8List();
    final bytesS2 = rawFileS2.buffer.asUint8List();
    sessionD  = OrtSession.fromBuffer(bytesD, sessionOptions);
    sessionF  = OrtSession.fromBuffer(bytesF, sessionOptions);
    sessionS1 = OrtSession.fromBuffer(bytesS1, sessionOptions);
    sessionS2 = OrtSession.fromBuffer(bytesS2, sessionOptions);
    // sessionD?.inputNames.forEach((element) { debugPrint(' Detectior ORTSession input: $element'); });
    // sessionD?.outputNames.forEach((element) { debugPrint(' Detectior ORTSession output: $element'); });
    sessionOptions.release();
  }
  

  @override
  void initState() {
    super.initState();
    _initCameraController(acam==0 ? widget.camera1:widget.camera2).then((void v) {});
    createORTsession();
  }

  @override
  void dispose() {
    _controller.dispose();
    OrtEnv.instance.release();
    super.dispose();
  }

  //-----------------------------------------------------------------------
  void infer(String path,bool portrait) async {
    // final ByteData bbytes = await rootBundle.load('assets/${files[counter%files.length]}'); // You can also try red.png, redgreen.png, redgreenblueblack.png for easy debug
    // final Uint8List ibytes=bbytes.buffer.asUint8List();
    // counter++;

    final Uint8List ibytes = await File(path).readAsBytes();
    final codec = await ui.instantiateImageCodec(ibytes,targetWidth: portrait? null:inferResolution,targetHeight: portrait? inferResolution:null);
    final frame = await codec.getNextFrame();
    final ui.Image image = frame.image;
    var stopwatch = Stopwatch()..start();
    if (sessionD!=null&&sessionF!=null) {
      YOLOv8Face model = YOLOv8Face(session:sessionD!);
      model.detect(image,0.5).then(((List<List<double>>,List<List<double>>) boxesLandmarks) async {
        var (boxes,landmarks)    =boxesLandmarks;

        Duration elapsed1 = stopwatch.elapsed;
        ui.Image? img,img_2_7,img_4_0;
        String info='Лица не обнаружены.';
        List<double>? feature;
        bool     spoof=false;
        String errors='';

        if (landmarks.isNotEmpty) {
          var area = boxes[0][2]*boxes[0][3]/(image.width*image.height);
          List<List<double>> matrix = estimateNorm(landmarks[0]);
          img = await loadAndWarpImage(image,matrix);
          img_2_7 = await cropImage(image,boxes[0],2.7);
          img_4_0 = await cropImage(image,boxes[0],4.0);
          List<double> spoof1  = await aSpoof(sessionS1!,img_2_7);
          List<double> spoof2  = await aSpoof(sessionS2!,img_4_0);
          feature = await getFeature(sessionF!,img);
          feature = normFeature(feature);
          if (landmarks.length>1) {
            errors="Найдено несколько лиц на фото";
          }
          else {
            errors = checkPose(matrix,landmarks[0],area)['errors'];
          }
          // var best=0;
          // for (var i=0;i<3;i++) {
          //   spoof1[i]=spoof1[i]+spoof2[i];
          //   if (spoof1[i]>spoof1[best]){
          //     best=i;
          //   }
          // }
          var realValue=(spoof1[1]+spoof2[1])/2;
          var spoof=(spoof1[1]+spoof2[1])/2<=defaultThreshold;
          String spoofText= spoof? 'Подделка':'Реальное фото';
          info='Время детектирования : ${elapsed1.inMilliseconds*0.001}\nВремя распознавания : ${(stopwatch.elapsed-elapsed1).inMilliseconds*0.001}\nНайдено лиц на фото: ${landmarks.length}\n$spoofText: $realValue';
        }
        stopwatch.stop();
        setState(() {
          Navigator.of(context).push(
            MaterialPageRoute( builder: (context) => DisplayPictureScreen(image: img_2_7,text:info,feature: feature,errors:errors,spoof:spoof), ),
          );
        });

      });
    }
  }
//-----------------------------------------------------------------------
  Future<List<double>> imageToFloatTensor(ui.Image image) async {
    List<double> buf = List.filled(inferResolution*inferResolution*3, 0.0);
    final bytes = (await image.toByteData(format: ui.ImageByteFormat.rawRgba))!;
    final sbuf  = Uint8List.view(bytes.buffer);
    final int x0= max(0,(inferResolution-image.width)~/2);
    final int y0= max(0,(inferResolution-image.height)~/2);
    for (int i=y0;i<image.height;i++) {
      for (int j=x0;j<image.width;j++) {
        buf[i*inferResolution+j+inferResolution*inferResolution*0]=sbuf[(i*image.width+j)*4+0].toDouble();
        buf[i*inferResolution+j+inferResolution*inferResolution*1]=sbuf[(i*image.width+j)*4+1].toDouble();
        buf[i*inferResolution+j+inferResolution*inferResolution*2]=sbuf[(i*image.width+j)*4+2].toDouble();
      }
    }
    return buf;
  }
//-----------------------------------------------------------------------
  Future<ui.Image> floatTensorToImage(List tensorData,ui.Image image) {
    final dst = Uint8List(4 * 224 * 224);
    for (int x = 0; x < 224; x++) {
      for (int y = 0; y < 224; y++) {
        final index = x * 224 * 4 + y * 4;
        dst[index + 0] = tensorData[0][0][x][y].clamp(0, 255).toInt(); // r
        dst[index + 1] = tensorData[0][1][x][y].clamp(0, 255).toInt(); // g
        dst[index + 2] = tensorData[0][2][x][y].clamp(0, 255).toInt(); // b
        dst[index + 3] = 255; // a
      }
    }
    final completer = Completer<ui.Image>();
    ui.decodeImageFromPixels(dst, 224, 224, ui.PixelFormat.rgba8888, (ui.Image image) {
      completer.complete(image);
    });
    return completer.future;
  }
}

// A widget that displays the picture taken by the user.
class DisplayPictureScreen extends StatelessWidget {
  final ui.Image? image;
  final List<double>? feature;
  final String text;
  final String? errors;
  final bool? spoof;
  const DisplayPictureScreen({super.key, required this.image,required this.text,required this.feature,required this.errors,required this.spoof});
   
  @override
  Widget build(BuildContext context) {
    List<Widget>  children=[];
    children.add(const SizedBox(height: 16));
    if (feature==null||image==null) {
      children.add(Text(text,style: const TextStyle(color: Colors.red)));
    }
    else {
      double sim=0.3;
      int index=-1;
      for (int i=0;i<faces.length;i++) {
        double sim1=similarity(faces[i][0],feature!);
        if (sim1>sim) {
          sim=sim1;
          index=i;
        }
      }
      TextStyle style  = const TextStyle(color: Colors.orange,fontWeight: FontWeight.bold);
      if (index>=0) {
        style  = const TextStyle(color: Colors.blue,fontWeight: FontWeight.bold);
        children.add(Text('Найден образец !\nУверенность: $sim',style: style));
        children.add(Row(children: [RawImage(image: image, height: 128),RawImage(image: faces[index][1], height: 128)]));
      }
      else {
        children.add(RawImage(image: image, height: 128,));
        children.add(Text('Фото не соответствует ни одному образцу.',style: style));
      }
      children.add(const SizedBox(height: 16));
      children.add(Text(text,style: style));
      children.add(const SizedBox(height: 32));
      children.add(ElevatedButton(
                    onPressed: () {
                      if (feature!=null) {
                        faces.add([feature!,image]);
                      }
                      Navigator.pop(context);
                    },
                    child: const Text('Запомнить как образец'),
                  ));
      children.add(const SizedBox(height: 32));
      if (spoof==true) {
        children.add(const Text('Подделка',style: TextStyle(color: Colors.red,fontWeight: FontWeight.bold))); 
      }
      if (errors!=null && errors!.isNotEmpty) {
        children.add(Text(errors!,style: const TextStyle(color: Colors.red,fontWeight: FontWeight.bold))); 
      }
    }
    return Scaffold(
      appBar: AppBar(title: const Text('Сделать еще фото ')),
      body: Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.start,
          children: children,
      ),
      ),
    );
  }
}


