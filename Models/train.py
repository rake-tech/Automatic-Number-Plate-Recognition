from ultralytics import YOLO

model = YOLO("yolo11s.pt")

model.train(
    data=r"E:\Models\Car_Plate_Recognisation\yolo_dataset\data.yaml",
    epochs=150,
    imgsz=640,
    batch=8,
    device=0,
    workers=0,
    name="car_plate_detector"
)