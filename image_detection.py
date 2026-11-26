
import cv2
import os
from ultralytics import YOLO

# Get project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load YOLO model
model = YOLO(os.path.join(BASE_DIR, "yolo26n.pt"))

# Image path
image_path = os.path.join(BASE_DIR, "images", "test.png")

# Output directory
output_dir = os.path.join(BASE_DIR, "outputs")
os.makedirs(output_dir, exist_ok=True)

# Read image
image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found")
    exit()

# Detect objects
results = model.predict(
    image,
    imgsz=320,
    conf=0.35,
    device="cpu",
    verbose=False
)

# Get detection result
result = results[0]

# Display detected objects
for box in result.boxes:
    class_id = int(box.cls[0])
    object_name = model.names[class_id]
    confidence = float(box.conf[0])

    print(
        f"Object: {object_name} | "
        f"Confidence: {confidence:.2f}"
    )

# Draw bounding boxes
annotated_image = result.plot()

# Save output image
output_path = os.path.join(output_dir, "detected_image.png")

cv2.imwrite(output_path, annotated_image)

# Display image
cv2.imshow("YOLO Image Detection", annotated_image)

cv2.waitKey(0)
cv2.destroyAllWindows()

print("Image detection completed!")
print(f"Saved output: {output_path}")
