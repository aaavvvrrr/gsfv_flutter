@echo off
if exist assetsb (
    if exist assets (
        ren assets assetsa
    )
    ren assetsb assets
    move assetsa\models\yolov8n-face.onnx assets\models
) else (
    if exist assets (
        ren assets assetsb
    )
    if exist assetsa (
        ren assetsa assets
    )
    move assetsb\models\yolov8n-face.onnx assets\models
)