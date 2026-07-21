from ultralytics import YOLO
import cv2
import easyocr
import re
import os

# ------------------------------
# Load YOLO and OCR
# ------------------------------
model = YOLO(
    r"E:\Models\Car_Plate_Recognisation\runs\detect\car_plate_detector\weights\best.pt"
)

reader = easyocr.Reader(['en'], gpu=True)

# ------------------------------
# Get image path from user
# ------------------------------
img_path = input("Enter image path : ").strip()

if not os.path.exists(img_path):
    print("Image not found!")
    exit()

img = cv2.imread(img_path)

if img is None:
    print("Unable to read image")
    exit()

# ------------------------------
# Detect plates
# ------------------------------
results = model.predict(
    img,
    conf=0.5,
    verbose=False
)

plates = []

for r in results:

    boxes = r.boxes.xyxy.cpu().numpy()

    for box in boxes:

        x1, y1, x2, y2 = map(int, box)

        plate = img[y1:y2, x1:x2]

        detections = reader.readtext(
            plate,
            allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        )

        text = ""

        for d in detections:
            text += d[1]

        text = text.upper()

        text = re.sub(
            r'[^A-Z0-9]',
            '',
            text
        )

        if text == "":
            text = "UNKNOWN"

        plates.append(text)

        # Draw bounding box
        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            (0,255,0),
            2
        )

        # Put number plate text
        cv2.putText(
            img,
            text,
            (x1, y1-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,0),
            2
        )

# ------------------------------
# Terminal Output
# ------------------------------

print("\n================================")

print(f"\n{len(plates)} Number Plate(s) detected\n")

for i, p in enumerate(plates, start=1):
    print(f"Plate {i} : {p}")

print("\n================================")


# ------------------------------
# Show Image
# ------------------------------

display = cv2.resize(img, (1200, 700))
cv2.imshow("ANPR", display)

cv2.waitKey(0)

cv2.destroyAllWindows()