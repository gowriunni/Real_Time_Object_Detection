

import cv2
import os
import time

from ultralytics import YOLO
from object_counter import ObjectCounter
from line_counter import LineCounter


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "yolo26n.pt")
VIDEO_PATH = os.path.join(BASE_DIR, "videos", "test.mp4")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "tracked_video.mp4")

IMAGE_SIZE = 256
CONFIDENCE = 0.40
DEVICE = "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==================================================
# 2. LOAD YOLO MODEL
# ==================================================

print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

print("YOLO model loaded successfully!")


# ==================================================
# 3. INITIALIZE COUNTERS
# ==================================================

object_counter = ObjectCounter()


# ==================================================
# 4. OPEN VIDEO
# ==================================================

video = cv2.VideoCapture(VIDEO_PATH)

if not video.isOpened():
    raise FileNotFoundError(
        f"Cannot open video file: {VIDEO_PATH}"
    )


# ==================================================
# 5. GET VIDEO PROPERTIES
# ==================================================

width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

original_fps = video.get(cv2.CAP_PROP_FPS)

if original_fps <= 0:
    original_fps = 25

total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

print("\nVideo Information")
print("-------------------------")
print(f"Width: {width}")
print(f"Height: {height}")
print(f"Original FPS: {original_fps:.2f}")
print(f"Total Frames: {total_frames}")


# ==================================================
# 6. INITIALIZE LINE COUNTER
# ==================================================

line_y = int(height * 0.60)

line_counter = LineCounter(line_y=line_y)


# ==================================================
# 7. CREATE OUTPUT VIDEO
# ==================================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

output = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    original_fps,
    (width, height)
)

if not output.isOpened():
    video.release()
    raise RuntimeError("Cannot create output video")


# ==================================================
# 8. START OBJECT TRACKING
# ==================================================

print("\nObject tracking started!")
print("Press Q to stop processing.\n")

frame_number = 0
unique_count = 0

start_time = time.time()

while True:

    # Read next video frame
    success, frame = video.read()

    if not success:
        break

    frame_number += 1

    # ------------------------------------------------
    # YOLO DETECTION + BYTETRACK
    # ------------------------------------------------

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        device=DEVICE,
        verbose=False
    )

    result = results[0]

    # ------------------------------------------------
    # OBJECT COUNTING
    # ------------------------------------------------

    current_counts, unique_count = (
        object_counter.count_objects(result)
    )

    total_current = sum(current_counts.values())

    # ------------------------------------------------
    # LINE CROSSING DETECTION
    # ------------------------------------------------

    line_counter.update(result)

    # ------------------------------------------------
    # DRAW DETECTION BOXES AND TRACKING IDs
    # ------------------------------------------------

    annotated_frame = result.plot()

    # Draw virtual counting line
    cv2.line(
        annotated_frame,
        (0, line_counter.line_y),
        (width, line_counter.line_y),
        (0, 255, 255),
        2
    )

    # ------------------------------------------------
    # CALCULATE PROCESSING FPS
    # ------------------------------------------------

    elapsed_time = time.time() - start_time

    processing_fps = (
        frame_number / elapsed_time
        if elapsed_time > 0
        else 0
    )

    # ------------------------------------------------
    # DRAW DASHBOARD
    # ------------------------------------------------

    panel_height = min(250, height - 10)

    cv2.rectangle(
        annotated_frame,
        (10, 10),
        (350, panel_height),
        (30, 30, 30),
        -1
    )

    dashboard = [
        (f"Unique Objects: {unique_count}", (0, 255, 0)),
        (f"Current Objects: {total_current}", (255, 255, 255)),
        (f"Frame: {frame_number}/{total_frames}", (255, 255, 255)),
        (f"Processing FPS: {processing_fps:.2f}", (0, 255, 255)),
        (f"Entering: {line_counter.entering}", (0, 255, 0)),
        (f"Exiting: {line_counter.exiting}", (0, 0, 255))
    ]

    y_position = 40

    for text, color in dashboard:

        cv2.putText(
            annotated_frame,
            text,
            (20, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

        y_position += 30

    # ------------------------------------------------
    # DISPLAY OBJECT CATEGORY COUNTS
    # ------------------------------------------------

    y_position = 240

    for object_name, count in current_counts.items():

        if y_position > height - 65:
            break

        cv2.putText(
            annotated_frame,
            f"{object_name}: {count}",
            (20, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

        y_position += 22

    # ------------------------------------------------
    # SAVE PROCESSED FRAME
    # ------------------------------------------------

    output.write(annotated_frame)

    # ------------------------------------------------
    # DISPLAY LIVE VIDEO
    # ------------------------------------------------

    cv2.imshow(
        "YOLO26 Object Detection and Tracking",
        annotated_frame
    )

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==================================================
# 9. RELEASE RESOURCES
# ==================================================

end_time = time.time()

total_processing_time = end_time - start_time

video.release()
output.release()

cv2.destroyAllWindows()


# ==================================================
# 10. FINAL TRACKING REPORT
# ==================================================

print("\n========================================")
print("          TRACKING SUMMARY")
print("========================================")

print(f"Total Frames Processed: {frame_number}")
print(f"Total Unique Objects: {unique_count}")

print("\nUnique Tracking IDs:")
print(sorted(object_counter.unique_ids))

print("\n========================================")
print("         LINE CROSSING SUMMARY")
print("========================================")

print(f"Total Entering: {line_counter.entering}")
print(f"Total Exiting: {line_counter.exiting}")

print("\n========================================")
print("          PERFORMANCE REPORT")
print("========================================")

print(f"Processing Time: {total_processing_time:.2f} seconds")

if total_processing_time > 0:
    average_fps = frame_number / total_processing_time
else:
    average_fps = 0

print(f"Average Processing FPS: {average_fps:.2f}")

print("\n========================================")
print("Tracking completed successfully!")
print(f"Output saved at: {OUTPUT_PATH}")
print("========================================")
