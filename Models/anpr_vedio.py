from ultralytics import YOLO
import easyocr
import cv2
import re
import os
from collections import defaultdict, Counter

# ------------------------------------
# Load YOLO and EasyOCR
# ------------------------------------

model = YOLO(
    r"E:\Models\Car_Plate_Recognisation\runs\detect\car_plate_detector\weights\best.pt"
)

reader = easyocr.Reader(['en'], gpu=True)


# ------------------------------------
# User Input
# ------------------------------------

video_path = input("Enter video path : ").strip()

if not os.path.exists(video_path):
    print("Video not found")
    exit()


cap = cv2.VideoCapture(video_path)

frame_count = 0


# store OCR results for each track id
ocr_history = defaultdict(list)

# latest valid text for display
display_text = {}


# ------------------------------------
# Video Loop
# ------------------------------------

while True:

    ret, frame = cap.read()

    if not ret:
        break


    frame_count += 1


    results = model.track(

        frame,

        persist=True,

        tracker="botsort.yaml",

        conf=0.5,

        verbose=False

    )


    r = results[0]


    if r.boxes.id is not None:


        boxes = r.boxes.xyxy.cpu().numpy()

        ids = r.boxes.id.cpu().numpy().astype(int)



        for box, track_id in zip(boxes, ids):


            x1, y1, x2, y2 = map(int, box)



            plate = frame[y1:y2, x1:x2]



            # OCR every 5th frame
            if frame_count % 5 == 0:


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


                if len(text) >= 6:


                    ocr_history[track_id].append(text)


                    display_text[track_id] = text



            current_text = display_text.get(

                track_id,

                f"ID {track_id}"

            )



            cv2.rectangle(

                frame,

                (x1, y1),

                (x2, y2),

                (0,255,0),

                2

            )



            cv2.putText(

                frame,

                current_text,

                (x1, y1-10),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (0,255,0),

                2

            )



    # resize display


    h, w = frame.shape[:2]


    scale = min(

        1200/w,

        700/h

    )


    nw = int(w*scale)

    nh = int(h*scale)



    display = cv2.resize(

        frame,

        (nw, nh)

    )



    cv2.imshow(

        "ANPR Video",

        display

    )



    if cv2.waitKey(1) & 0xFF == ord('q'):

        break



cap.release()

cv2.destroyAllWindows()


# ------------------------------------
# Majority Voting
# ------------------------------------


final_plates = []


for track_id in ocr_history:


    counter = Counter(

        ocr_history[track_id]

    )


    best_plate = counter.most_common(1)[0][0]


    final_plates.append(

        best_plate

    )



# remove duplicates

final_plates = list(

    set(final_plates)

)



# ------------------------------------
# Terminal Output
# ------------------------------------


print("\n================================")


print(

    f"\n{len(final_plates)} Vehicle(s) detected\n"

)



for i, plate in enumerate(

        final_plates,

        start=1

):


    print(

        f"Vehicle {i} : {plate}"

    )



print("\n================================")