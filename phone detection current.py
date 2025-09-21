import cv2
import threading
from datetime import datetime
import pandas as pd
from inference_sdk import InferenceHTTPClient

# Roboflow client
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="oz0ejPxTJAZCkHrEjqye"
)

# Global variable for predictions
predictions = []

# DataFrame to store phone usage sessions
df = pd.DataFrame(columns=["Start Time", "End Time", "Duration (s)"])

# State variables
phone_in_use = False
session_start_time = None

# Confidence threshold
CONF_THRESH = 0.3

# Function to run inference in a separate thread
def run_inference(frame):
    global predictions
    small_frame = cv2.resize(frame, (640, 480))
    result = CLIENT.infer(small_frame, model_id="phone-using-dhjqe/3")  # NEW MODEL
    predictions = result.get("predictions", [])
    if predictions:
        print(predictions)  # DEBUG: see class names returned by the new model

# Open webcam
cap = cv2.VideoCapture(0)
frame_count = 0
inference_thread = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Run inference every 5 frames
    if frame_count % 5 == 0:
        if inference_thread is None or not inference_thread.is_alive():
            inference_thread = threading.Thread(target=run_inference, args=(frame.copy(),))
            inference_thread.start()

    # Check if phone usage is detected (any class containing "phone" above confidence threshold)
    phone_detected = any(
        "phone" in pred["class"].lower() and pred["confidence"] >= CONF_THRESH
        for pred in predictions
    )

    # Session start
    if phone_detected and not phone_in_use:
        phone_in_use = True
        session_start_time = datetime.now()

    # Session end
    elif not phone_detected and phone_in_use:
        phone_in_use = False
        session_end_time = datetime.now()
        duration = (session_end_time - session_start_time).total_seconds()
        df = pd.concat([df, pd.DataFrame([{
            "Start Time": session_start_time,
            "End Time": session_end_time,
            "Duration (s)": duration
        }])], ignore_index=True)

    # Draw predictions
    for pred in predictions:
        x, y, w, h = pred["x"], pred["y"], pred["width"], pred["height"]
        class_name = pred["class"]
        conf = pred["confidence"]
        x1, y1 = int(x - w / 2), int(y - h / 2)
        x2, y2 = int(x + w / 2), int(y + h / 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{class_name} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Show video
    cv2.imshow("Phone Usage Detection", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        # Record ongoing session if phone usage is still detected
        if phone_in_use:
            session_end_time = datetime.now()
            duration = (session_end_time - session_start_time).total_seconds()
            df = pd.concat([df, pd.DataFrame([{
                "Start Time": session_start_time,
                "End Time": session_end_time,
                "Duration (s)": duration
            }])], ignore_index=True)
        # Save CSV
        df.to_csv("phone_usage_log.csv", index=False)
        break

cap.release()
cv2.destroyAllWindows()