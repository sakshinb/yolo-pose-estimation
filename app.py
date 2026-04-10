import os
import cv2
import numpy as np
from flask import Flask, render_template, request
from ultralytics import YOLO

app = Flask(__name__)

# -------------------------------
# CREATE STATIC FOLDER
# -------------------------------
if not os.path.exists("static"):
    os.makedirs("static")

# -------------------------------
# LOAD MODEL
# -------------------------------
model = YOLO("runs/pose/fitness_pose/weights/best.pt")

# -------------------------------
# ANGLE FUNCTION
# -------------------------------
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.degrees(np.arccos(cosine))
    return int(angle)

# Keypoints index
LEFT_HIP = 10
LEFT_KNEE = 12
LEFT_ANKLE = 15


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':

        if 'file' not in request.files:
            return render_template('index.html', error="No file uploaded")

        file = request.files['file']

        if file.filename == '':
            return render_template('index.html', error="No file selected")

        filename = file.filename.lower()

        # -------------------------------
        # IMAGE PROCESSING
        # -------------------------------
        if filename.endswith(('.jpg', '.jpeg', '.png')):

            unique_name = f"output_{np.random.randint(10000)}.jpg"
            input_path = os.path.join("static", "input.jpg")
            output_path = os.path.join("static", unique_name)

            file.save(input_path)

            img = cv2.imread(input_path)
            results = model(img)

            counter = 0
            stage = None

            for r in results:
                if r.keypoints is not None:
                    kpts = r.keypoints.xy[0].cpu().numpy()

                    try:
                        hip = kpts[LEFT_HIP]
                        knee = kpts[LEFT_KNEE]
                        ankle = kpts[LEFT_ANKLE]

                        angle = calculate_angle(hip, knee, ankle)

                        if angle < 90:
                            stage = "down"
                        if angle > 160 and stage == "down":
                            stage = "up"
                            counter += 1

                        cv2.putText(img, f"Angle: {angle}",
                                    tuple(knee.astype(int)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.8, (0, 255, 0), 2)

                    except:
                        pass

                img = r.plot()

            cv2.putText(img, f"Squats: {counter}",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 0, 255), 3)

            cv2.imwrite(output_path, img)

            print("Saved image:", output_path)

            return render_template('index.html', image=output_path)

        # -------------------------------
        # VIDEO PROCESSING
        # -------------------------------
        elif filename.endswith('.mp4'):

            unique_name = f"output_{np.random.randint(10000)}.mp4"
            input_path = os.path.join("static", "input.mp4")
            output_path = os.path.join("static", unique_name)

            file.save(input_path)

            cap = cv2.VideoCapture(input_path)

            width = int(cap.get(3))
            height = int(cap.get(4))

            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps == 0:
                fps = 20

            # ✅ Use compatible codec
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            counter = 0
            stage = None

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = model(frame)

                for r in results:
                    if r.keypoints is not None:
                        kpts = r.keypoints.xy[0].cpu().numpy()

                        try:
                            hip = kpts[LEFT_HIP]
                            knee = kpts[LEFT_KNEE]
                            ankle = kpts[LEFT_ANKLE]

                            angle = calculate_angle(hip, knee, ankle)

                            if angle < 90:
                                stage = "down"
                            if angle > 160 and stage == "down":
                                stage = "up"
                                counter += 1

                            cv2.putText(frame, f"Angle: {angle}",
                                        tuple(knee.astype(int)),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.6, (0, 255, 0), 2)

                        except:
                            pass

                    frame = r.plot()

                cv2.putText(frame, f"Squats: {counter}",
                            (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 0, 255), 2)

                out.write(frame)

            cap.release()
            out.release()

            print("Saved video:", output_path)

            return render_template('index.html', video=output_path)

        else:
            return render_template('index.html', error="Unsupported file format")

    return render_template('index.html')


if __name__ == "__main__":
    app.run(debug=True)