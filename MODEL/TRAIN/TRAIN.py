from ultralytics import YOLO

model = YOLO('yolov8n.pt')
#hrllo 

results = model.train(
   data="C:/Users/Pc/Desktop/miniproject/MODEL/TRAIN/data/openclosedds/data.yaml",
   imgsz=1280,
   epochs=50,
   batch=8,
   name='yolov8n_v8_50e'
)
