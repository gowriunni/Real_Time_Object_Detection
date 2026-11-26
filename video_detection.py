
import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo26n.pt")

# Open video file
video = cv2.VideoCapture("videos/test.mp4")

# Check video
if not video.isOpened():
    print("Error: Cannot open video")
    exit()

# Get video properties
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = video.get(cv2.CAP_PROP_FPS)

# Create output video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

output = cv2.VideoWriter(
    "outputs/detected_video.mp4",
    fourcc,
    fps if fps > 0 else 25,
    (width, height)
)

print("Video detection started!")

while True:

    # Read video frame
    success, frame = video.read()

    if not success:
        break

    # Detect objects
    results = model.predict(
        frame,
        imgsz=320,
        conf=0.35,
        device="cpu",
        verbose=False
    )

    # Get result
    result = results[0]

    # Draw detections
    annotated_frame = result.plot()

    # Save processed frame
    output.write(annotated_frame)

    # Display video
    cv2.imshow("YOLO Video Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
video.release()
output.release()

cv2.destroyAllWindows()

print("Video detection completed!")
print("Saved: outputs/detected_video.mp4")
