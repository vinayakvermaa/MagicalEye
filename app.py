from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
import os
import cv2
import numpy as np
import base64

app = Flask(__name__)

model = YOLO("runs/detect/train/weights/best.pt")


UPLOAD_FOLDER = "static"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":

        file = request.files["image"]

        if file.filename == "":
            return render_template("index.html")

        
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        # Run YOLO detection
        results = model(filepath)

        boxes = results[0].boxes
        count = len(boxes)

        # Confidence calculation
        if count > 0:
            confidences = boxes.conf.tolist()
            avg_conf = sum(confidences) / len(confidences)
            status = "NOT OK"
        else:
            avg_conf = 0
            status = "OK"

        # Draw bounding boxes
        result_img = results[0].plot()

        # Save result image
        result_path = os.path.join("static", "result.jpg")
        cv2.imwrite(result_path, result_img)

        return render_template(
            "index.html",
            result_image=result_path,
            status=status,
            count=count,
            confidence=round(avg_conf, 2)
        )

    return render_template("index.html")


# ------------------ LIVE CAMERA ------------------
@app.route("/detect_frame", methods=["POST"])
def detect_frame():

    data = request.json["image"]

    # Decode base64 image
    encoded_data = data.split(",")[1]
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Run YOLO detection
    results = model(frame)

    boxes = results[0].boxes
    count = len(boxes)

    # Confidence calculation
    if count > 0:
        confidences = boxes.conf.tolist()
        avg_conf = sum(confidences) / len(confidences)
        status = "NOT OK"
    else:
        avg_conf = 0
        status = "OK"

    # Draw bounding boxes
    result_img = results[0].plot()

    # Encode image back to base64
    _, buffer = cv2.imencode(".jpg", result_img)
    img_base64 = base64.b64encode(buffer).decode("utf-8")

    return jsonify({
        "image": "data:image/jpeg;base64," + img_base64,
        "status": status,
        "count": count,
        "confidence": round(avg_conf, 2)
    })


# ------------------ RUN APP ------------------
if __name__ == "__main__":
    import webbrowser
    webbrowser.open("http://127.0.0.1:5000")
    app.run(debug=True)