import os
import uuid
from pathlib import Path
import cv2
import numpy as np
from flask import Flask, render_template, request, flash, redirect, url_for
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-development-key")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit
UPLOAD_DIR = Path("static/uploads")
OUTPUT_DIR = Path("static/generated")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "tif", "tiff"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def detect_copy_move_forgery(image_path, output_prefix):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("The uploaded file could not be read as an image.")

    original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=5000)
    keypoints, descriptors = sift.detectAndCompute(gray, None)

    highlighted = original.copy()
    good_matches = []
    if descriptors is not None and len(keypoints) >= 4:
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        pairs = matcher.knnMatch(descriptors, descriptors, k=3)
        for pair in pairs:
            non_self = [m for m in pair if m.queryIdx != m.trainIdx]
            if len(non_self) < 2:
                continue
            first, second = non_self[:2]
            if first.distance < 0.70 * second.distance:
                p1 = np.array(keypoints[first.queryIdx].pt)
                p2 = np.array(keypoints[first.trainIdx].pt)
                if np.linalg.norm(p1 - p2) > 30:
                    good_matches.append(first)

    # Draw possible matching keypoints on a copy of the original.
    for match in good_matches:
        x1, y1 = keypoints[match.queryIdx].pt
        x2, y2 = keypoints[match.trainIdx].pt
        cv2.circle(highlighted, (int(x1), int(y1)), 7, (255, 0, 0), 2)
        cv2.circle(highlighted, (int(x2), int(y2)), 7, (255, 0, 0), 2)

    match_view = cv2.drawMatches(
        image, keypoints, image, keypoints, good_matches[:100], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    ) if descriptors is not None and len(keypoints) >= 4 else image.copy()

    highlighted_name = f"{output_prefix}_highlighted.png"
    matches_name = f"{output_prefix}_matches.png"
    cv2.imwrite(str(OUTPUT_DIR / highlighted_name),
                cv2.cvtColor(highlighted, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(OUTPUT_DIR / matches_name), match_view)

    return {
        "highlighted": f"generated/{highlighted_name}",
        "matches": f"generated/{matches_name}",
        "keypoints": len(keypoints),
        "match_count": len(good_matches)
    }

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    original_url = None
    if request.method == "POST":
        uploaded = request.files.get("image")
        if not uploaded or uploaded.filename == "":
            flash("Please choose an image file.", "error")
        elif not allowed_file(uploaded.filename):
            flash("Unsupported format. Upload JPG, JPEG, PNG, BMP or TIFF.", "error")
        else:
            safe_name = secure_filename(uploaded.filename)
            suffix = Path(safe_name).suffix.lower()
            unique = uuid.uuid4().hex
            input_path = UPLOAD_DIR / f"{unique}{suffix}"
            try:
                uploaded.save(input_path)
                # Decode once to reject invalid image files and enforce a pixel limit.
                check = cv2.imread(str(input_path))
                if check is None:
                    raise ValueError("The selected file is not a readable image.")
                if check.shape[0] * check.shape[1] > 20_000_000:
                    raise ValueError("Image is too large. Use an image with no more than 20 million pixels.")
                result = detect_copy_move_forgery(input_path, unique)
                original_url = f"uploads/{input_path.name}"
            except ValueError as exc:
                flash(str(exc), "error")
            except Exception:
                app.logger.exception("Image processing failed")
                flash("Image processing failed. Check the server logs.", "error")
            finally:
                # Keep the uploaded original temporarily so it can be previewed.
                # A production service should periodically clean old upload/output files.
                pass
    return render_template("index.html", result=result, original_url=original_url)

@app.errorhandler(413)
def too_large(error):
    flash("Upload is too large. Maximum size is 8 MB.", "error")
    return redirect(url_for("index"))

@app.route("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
