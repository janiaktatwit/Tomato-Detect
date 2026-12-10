import cv2
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

#scikit-learn logistic regression (classification) model 
SCREEN_SIZE=128 ## for adjusting screen resizing, ratio, etc (128 a lot less flickery)

CAMERA_MAX_AREA_RATIO = 0.5 ##original .25
FEATURE_MIN_AREA_RATIO = 0.0005 ##used for resized SCREEN_SIZE*SCREEN_SIZE
CAMERA_MIN_AREA_RATIO = 0.0005 ##used for full resolution (native camera)
CAMERA_WIDTH = 27 #inch 41 at 36 inch; 27 at 24 inch
CAMERA_HEIGHT = 21 #inch 31 at 36 inch; 21 at 24 inch
OBJECT_AVG_DEPTH = 24 #inch 36; 24; 
AVG_WIDTH = 84 #pixels at 128x128 60 at 36 inch; 84 at 24 inch;
AVG_HEIGHT = 73 #pixels at 128x128 55 at 36 inch; 73 at 24 inch;
PURPLE = (180, 0, 180)   # BGR, highlighting unripe
GREEN  = (0, 255, 0)     # BGR, highlighting ripe




def extract_image_features(imagePath):
    img = cv2.imread(imagePath)
    if img is None:
        return None

    contours, _ = cv2.findContours(candidate_mask(img), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        img = img[y:y+h, x:x+w]

    return extract_features(img)

def extract_features(img):
    img = cv2.resize(pad_to_square(img), (SCREEN_SIZE, SCREEN_SIZE))
    total_area = SCREEN_SIZE * SCREEN_SIZE
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = candidate_mask(img)

    red_frac = green_frac = circularity = aspectRatio = solidity = 0.0
    brown_frac = mean_s = mean_v = 0.0                      # NEW defaults
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)

        if area / total_area >= FEATURE_MIN_AREA_RATIO:
            blob = np.zeros_like(mask)
            cv2.drawContours(blob, [c], -1, 255, thickness=cv2.FILLED)
            blob_px = max(np.count_nonzero(blob), 1)
            red_frac   = np.count_nonzero(red_mask(hsv) & blob) / blob_px
            green_frac = np.count_nonzero(green_mask(hsv) & blob) / blob_px

            # NEW: brown + overall color stats of the blob
            brown = cv2.inRange(hsv, (10, 60, 40), (25, 255, 200))
            brown_frac = np.count_nonzero(brown & blob) / blob_px
            mean_h, mean_s, mean_v = cv2.mean(hsv, mask=blob)[:3]

            # shape (unchanged)
            perimeter = cv2.arcLength(c, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter ** 2)
            x, y, w, h = cv2.boundingRect(c)
            aspectRatio = min(w, h) / max(w, h)
            hull_area = cv2.contourArea(cv2.convexHull(c))
            solidity = area / hull_area if hull_area > 0 else 0.0

    return [red_frac, green_frac, circularity, aspectRatio, solidity,brown_frac, mean_s / 255, mean_v / 255]      

def red_mask(hsv):
    return cv2.inRange(hsv, (0, 100, 70), (6, 255, 255)) | \
           cv2.inRange(hsv, (165, 70, 70), (180, 255, 255))

def green_mask(hsv):
    return cv2.inRange(hsv, (35, 50, 40), (85, 255, 255))

def clean_mask(mask, img):
    side = min(img.shape[:2])
    k_close = max(3, int(side * 0.05) | 1)
    k_open  = max(3, int(side * 0.015) | 1)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    open_k  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled

def candidate_mask(img):
    "Any red OR green tomato"
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return clean_mask(red_mask(hsv) | green_mask(hsv), img)

import shutil

def best_blob(img, min_color=0.6, min_area=300):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    colored = red_mask(hsv) | green_mask(hsv)
    cnts, _ = cv2.findContours(candidate_mask(img), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_score = None, 0
    for c in cnts:
        area = cv2.contourArea(c)
        per = cv2.arcLength(c, True)
        if area < min_area or per == 0:
            continue
        circ = 4 * np.pi * area / per**2
        x, y, w, h = cv2.boundingRect(c)
        extent = area / (w * h)
        if circ < 0.7 or extent > 0.9 or min(w, h) / max(w, h) < 0.6:
            continue

        # fraction of the blob that is actually red/green
        fill = np.zeros(img.shape[:2], np.uint8)
        cv2.drawContours(fill, [c], -1, 255, thickness=cv2.FILLED)
        color_frac = np.count_nonzero(colored & fill) / max(np.count_nonzero(fill), 1)
        if color_frac < min_color:
            continue

        if area * circ > best_score:
            best, best_score = c, area * circ
    return best

def save_crops(folder, out="debug_crops_v2"):
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    kept = 0
    for f in os.listdir(folder):
        img = cv2.imread(os.path.join(folder, f))
        if img is None:
            continue
        c = best_blob(img)
        if c is None:
            print("rejected:", f)
            continue
        x, y, w, h = cv2.boundingRect(c)
        cv2.imwrite(os.path.join(out, f), img[y:y+h, x:x+w])
        kept += 1
    print("kept", kept, "crops in", os.path.abspath(out))


def pad_to_square(img):
    h, w = img.shape[:2]
    s = max(h, w)                    # side length of the square
    top = (s - h) // 2               # extra rows above
    left = (s - w) // 2              # extra columns to the left
    return cv2.copyMakeBorder(
        img,
        top, s - h - top,            # top, bottom
        left, s - w - left,          # left, right
        cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )

def load_dataset(base_folder="dataset_V2"):
    X = []
    y =[]

    for folder, label in [("negatives", 0), ("ripe", 1), ("unripe", 2)]:
        full_path = os.path.join(base_folder, folder)
        for file in os.listdir(full_path):
            path = os.path.join(full_path, file)
            features = extract_image_features(path)
            if features is not None:
                X.append(features)
                y.append(label)

    return np.array(X), np.array(y)

def train_model():
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred,
          target_names=["not tomato", "ripe", "unripe"]))
    return model

def get_position(box, frame_width, frame_height):
    x, y, w, h = box
    ref_w = AVG_WIDTH
    ref_h = AVG_HEIGHT

    # depth
    depth_w = OBJECT_AVG_DEPTH * ref_w / w
    depth_h = OBJECT_AVG_DEPTH * ref_h / h
    depth = (depth_w + depth_h) / 2

    # fov grows with depth
    fov_w = CAMERA_WIDTH * depth / OBJECT_AVG_DEPTH
    fov_h = CAMERA_HEIGHT * depth / OBJECT_AVG_DEPTH

    # offset of the box center from the image center, in inches
    cx = x + w / 2
    cy = y + h / 2
    x_in = (cx - frame_width / 2) / frame_width * fov_w     # + = right of center
    y_in = -(cy - frame_height / 2) / frame_height * fov_h    # + = above center

    return x_in, y_in, depth

def run_camera(model):
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Error opening camera")
        return
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Could not return frame")
            break

        contours, _ = cv2.findContours(candidate_mask(frame), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ripe_boxes, unripe_boxes = [], []
        frame_area = frame.shape[0] * frame.shape[1]

        for c in contours:
            ratio = cv2.contourArea(c) / frame_area
            if not (CAMERA_MIN_AREA_RATIO <= ratio <= CAMERA_MAX_AREA_RATIO):
                continue
            x, y, w, h = cv2.boundingRect(c)
            label = model.predict([extract_features(frame[y:y+h, x:x+w])])[0]

            if label == 1:      # ripe
                ripe_boxes.append((x, y, w, h))
                cv2.rectangle(frame, (x, y), (x+w, y+h), GREEN, 2)
            elif label == 2:    # unripe: highlight only, no position
                unripe_boxes.append((x, y, w, h))
                cv2.rectangle(frame, (x, y), (x+w, y+h), PURPLE, 2)

        # position output: rightmost RIPE tomato only
        if ripe_boxes:
            rightmost = max(ripe_boxes, key=lambda b: b[0] + b[2] / 2)
            rx, ry, rw, rh = rightmost
            cv2.rectangle(frame, (rx, ry), (rx+rw, ry+rh), GREEN, 4)  

            fh, fw = frame.shape[:2]
            x_in, y_in, depth = get_position(rightmost, fw, fh)
            displacementX_Y = np.sqrt(x_in**2 + y_in**2)
            displacement_Adjusted = np.sqrt(displacementX_Y**2 + depth**2)
            yaw_Angle   = np.degrees(np.arctan2(x_in, depth)) ##not needed anymore
            pitch_Angle = np.degrees(np.arctan2(y_in, depth)) ##not needed anymore

            info = f"X:{x_in:.1f}in  Y:{y_in:.1f}in  Depth:{depth:.1f}in"
            disp_info = (f"Disp(XY):{displacementX_Y:.1f}in  "
                         f"Dist:{displacement_Adjusted:.1f}in  "
                         f"Yaw:{yaw_Angle:.0f}deg  Pitch:{pitch_Angle:.0f}deg")
            cv2.putText(frame, info, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(frame, disp_info, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            print(info)
            print(disp_info)

        label_text = f"RIPE: {len(ripe_boxes)}  UNRIPE: {len(unripe_boxes)}"
        cv2.putText(frame, label_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("Tomato ML Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    save_crops("dataset_V2/ripe")
    model = train_model()
    run_camera(model)