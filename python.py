import os
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import cv2
import numpy as np
from PIL import Image
import mediapipe as mp
from werkzeug.utils import secure_filename
UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXT = {"png", "jpg", "jpeg"}

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB

mp_pose = mp.solutions.pose

# -------------------------- Utility Functions -------------------------- #
def allowed_file(filename):
    ext = filename.rsplit(".", 1)[-1].lower()
    return "." in filename and ext in ALLOWED_EXT


def remove_background_grabcut(img_bgr):
    mask = np.zeros(img_bgr.shape[:2], np.uint8)
    h, w = img_bgr.shape[:2]
    rect = (int(w * 0.05), int(h * 0.05), int(w * 0.9), int(h * 0.9))
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
    mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8")
    b, g, r = cv2.split(img_bgr)
    alpha = (mask2 * 255).astype(np.uint8)
    rgba = cv2.merge([b, g, r, alpha])
    return rgba


def load_image_rgba(path):
    pil = Image.open(path).convert("RGBA")
    return np.array(pil)


def overlay_rgba(background_bgr, cloth_rgba, center_x, center_y):
    hb, wb = background_bgr.shape[:2]
    hc, wc = cloth_rgba.shape[:2]

    x1 = int(center_x - wc / 2)
    y1 = int(center_y - hc / 2)
    x2 = x1 + wc
    y2 = y1 + hc

    if x1 >= wb or y1 >= hb or x2 <= 0 or y2 <= 0:
        return background_bgr

    xa1 = max(x1, 0)
    ya1 = max(y1, 0)
    xa2 = min(x2, wb)
    ya2 = min(y2, hb)

    ca_x1 = xa1 - x1
    ca_y1 = ya1 - y1
    ca_x2 = ca_x1 + (xa2 - xa1)
    ca_y2 = ca_y1 + (ya2 - ya1)

    bg_region = background_bgr[ya1:ya2, xa1:xa2].astype(float)
    cloth_region = cloth_rgba[ca_y1:ca_y2, ca_x1:ca_x2].astype(float)

    cloth_rgb = cloth_region[:, :, 0:3]
    alpha = cloth_region[:, :, 3:4] / 255.0

    out_region = alpha * cloth_rgb + (1 - alpha) * bg_region
    background_bgr[ya1:ya2, xa1:xa2] = out_region.astype(np.uint8)
    return background_bgr


# -------------------------- Pose Estimation -------------------------- #
def get_body_points(person_bgr):
    img_rgb = cv2.cvtColor(person_bgr, cv2.COLOR_BGR2RGB)
    with mp_pose.Pose(static_image_mode=True, model_complexity=1) as pose:
        results = pose.process(img_rgb)
        if not results.pose_landmarks:
            return None

        h, w = person_bgr.shape[:2]
        lm = results.pose_landmarks.landmark

        left_shoulder = (int(lm[11].x * w), int(lm[11].y * h))
        right_shoulder = (int(lm[12].x * w), int(lm[12].y * h))
        left_hip = (int(lm[23].x * w), int(lm[23].y * h))
        right_hip = (int(lm[24].x * w), int(lm[24].y * h))

        shoulder_center = (
            int((left_shoulder[0] + right_shoulder[0]) / 2),
            int((left_shoulder[1] + right_shoulder[1]) / 2),
        )
        hip_center = (
            int((left_hip[0] + right_hip[0]) / 2),
            int((left_hip[1] + right_hip[1]) / 2),
        )
        shoulder_dist = np.linalg.norm(
            [left_shoulder[0] - right_shoulder[0], left_shoulder[1] - right_shoulder[1]]
        )

        # 💡 Adjusted chest_y for better kurtha placement
        chest_y = int(shoulder_center[1] + 0.45 * (hip_center[1] - shoulder_center[1]))

        return {
            "left_shoulder": left_shoulder,
            "right_shoulder": right_shoulder,
            "center": shoulder_center,
            "chest_y": chest_y,
            "hip_center": hip_center,
            "dist": shoulder_dist,
        }


# -------------------------- Flask Routes -------------------------- #
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        person_file = request.files.get("person")
        cloth_file = request.files.get("cloth")

        if not person_file or not cloth_file:
            return "Upload both person and cloth images.", 400

        if allowed_file(person_file.filename) and allowed_file(cloth_file.filename):
            person_name = secure_filename(person_file.filename)
            cloth_name = secure_filename(cloth_file.filename)
            person_path = os.path.join(UPLOAD_FOLDER, "person_" + person_name)
            cloth_path = os.path.join(UPLOAD_FOLDER, "cloth_" + cloth_name)
            person_file.save(person_path)
            cloth_file.save(cloth_path)

            person_bgr = cv2.imread(person_path)
            ext = cloth_name.rsplit(".", 1)[-1].lower()
            if ext == "png":
                cloth_rgba = load_image_rgba(cloth_path)
            else:
                cloth_rgba = remove_background_grabcut(cv2.imread(cloth_path))

            body = get_body_points(person_bgr)
            if not body:
                h, w = person_bgr.shape[:2]
                body = {"center": (w // 2, h // 3), "chest_y": int(h * 0.45), "dist": w * 0.4}

            # --------------- Scale Cloth by Shoulder Distance --------------- #
            cloth_alpha = cloth_rgba[:, :, 3]
            ys, xs = np.where(cloth_alpha > 10)
            x_min, x_max = xs.min(), xs.max()
            cloth_width_px = x_max - x_min

            # Adjusted scaling factor for more natural kurtha size
            scale_factor = (body["dist"] * 2.0) / max(cloth_width_px, 1)
            new_w = max(1, int(cloth_rgba.shape[1] * scale_factor))
            new_h = max(1, int(cloth_rgba.shape[0] * scale_factor))
            cloth_resized = cv2.resize(cloth_rgba, (new_w, new_h), interpolation=cv2.INTER_AREA)

            # --------------- Rotate Cloth by Shoulder Slope --------------- #
            dx = body["right_shoulder"][0] - body["left_shoulder"][0]
            dy = body["right_shoulder"][1] - body["left_shoulder"][1]
            angle_deg = np.degrees(np.arctan2(dy, dx))

            (h_c, w_c) = cloth_resized.shape[:2]
            M = cv2.getRotationMatrix2D((w_c // 2, h_c // 2), angle_deg, 1.0)
            cloth_rot = cv2.warpAffine(
                cloth_resized,
                M,
                (w_c, h_c),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )

            # --------------- Align Cloth below face (torso area) --------------- #
            center_x, _ = body["center"]
            # Move cloth down between chest and hips for natural placement
            center_y = int(body["chest_y"] + 0.9 * (body["hip_center"][1] - body["chest_y"]))
            result_bgr = overlay_rgba(person_bgr.copy(), cloth_rot, center_x, center_y)

            out_name = f"result_{person_name.rsplit('.', 1)[0]}_{cloth_name.rsplit('.', 1)[0]}.jpg"
            out_path = os.path.join(UPLOAD_FOLDER, out_name)
            cv2.imwrite(out_path, result_bgr)

            return redirect(url_for("result", filename=out_name))
        return "File types not allowed", 400

    return render_template("upload.html")


@app.route("/result/<filename>")
def result(filename):
    return render_template("result.html", filename=filename)


@app.route("/uploads/<path:filename>")
def uploads(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


if __name__ == "__main__":
    app.run(debug=True)
