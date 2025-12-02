from pathlib import Path
source = "D:\DeepLearningAgain\Yolo\yolov5-master\yolov5-master\detect_video\D01_20250909221852.mkv"
path1 = Path(source)
print(path1.name.split(".")[0])