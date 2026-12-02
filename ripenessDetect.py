import cv2
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

#scikit-learn logistic regression (classification) model 
SCREEN_SIZE=128 ## for adjusting screen resizing, ratio, etc (128 a lot less flickery)

CAMERA_MAX_AREA_RATIO = 0.6 ##original .25
FEATURE_MIN_AREA_RATIO = 0.0005 ##used for resized SCREEN_SIZE*SCREEN_SIZE
CAMERA_MIN_AREA_RATIO = 0.0005 ##used for full resolution (native camera)
CAMERA_WIDTH = 27 #inch 41 at 36 inch; 27 at 24 inch
CAMERA_HEIGHT = 21 #inch 31 at 36 inch; 21 at 24 inch
OBJECT_AVG_DEPTH = 24 #inch 36; 24; 
AVG_WIDTH = 84 #pixels at 128x128 60 at 36 inch; 84 at 24 inch;
AVG_HEIGHT = 73 #pixels at 128x128 55 at 36 inch; 73 at 24 inch;


def extract_image_features(imagePath):
    img = cv2.imread(imagePath)
    if img is None:
        return None

    contours, _ = cv2.findContours(red_mask(img), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        img = img[y:y+h, x:x+w]

    return extract_features(img)

def extract_features(img):
    img = cv2.resize(pad_to_square(img), (SCREEN_SIZE, SCREEN_SIZE))
    total_area = SCREEN_SIZE * SCREEN_SIZE

    mask_red = red_mask(img)

    red_ratio = np.count_nonzero(mask_red) / total_area

    area_ratio = 0.0
    circularity = 0.0
    aspectRatio = 0.0
    solidity = 0.0
    contours, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)

        # Ignore too small red things
        if area / total_area >= FEATURE_MIN_AREA_RATIO:
            area_ratio = area / total_area

            perimeter = cv2.arcLength(c, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter ** 2)

            x, y, w, h = cv2.boundingRect(c)
            aspectRatio = min(w, h) / max(w, h)                  # 1.0 = square, regardless of orientation
            hull_area = cv2.contourArea(cv2.convexHull(c))
            solidity = area / hull_area if hull_area > 0 else 0.0
    return [red_ratio, circularity, aspectRatio, solidity]

def red_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 60, 40), (10, 255, 255)) | \
           cv2.inRange(hsv, (165, 60, 40), (180, 255, 255))   # wider hue for crimson

    side = min(img.shape[:2])
    k_close = max(3, int(side * 0.05) | 1)    # bigger close to merge fragments
    k_open  = max(3, int(side * 0.015) | 1)   # small open to remove specks only

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    open_k  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)

    # fill holes (highlights, stem) so each object is one solid blob
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled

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

    for folder, label in [("ripe", 2), ("unripe", 1), ("negative", 0)]:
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

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25,random_state=42)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy:", accuracy)
    return model

def get_position(box, frame_width, frame_height):
    x, y, w, h = box
    # ref w/h were measured at 128x128, 36" in away
    ref_w = AVG_WIDTH #(~3" in pixels at 128x128)
    ref_h = AVG_HEIGHT #(~2.75 in pixels at 128x128)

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
    cap = cv2.VideoCapture(1) ##1 for usb camera, 0 for internal (0 = primary if only 1 camera installed)*****
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # manual mode (either 1 or 0.75 if it fails)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    
    if not cap.isOpened():
        print("Error opening camera")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Could not return frame")
            break
        #bounding box start
        mask_red = red_mask(frame)
        contours, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        frame_area = frame.shape[0] * frame.shape[1]
        for c in contours:
            displacementX_Y = 0.0 # hypotenuse of distance and x distance
            displacement_Adjusted = 0.0 # hypotenuse of distance and y distance
            ratio = cv2.contourArea(c) / frame_area
            if CAMERA_MIN_AREA_RATIO <= ratio <= CAMERA_MAX_AREA_RATIO:
                x, y, w, h = cv2.boundingRect(c)
                crop = frame[y:y+h, x:x+w]
                if model.predict([extract_features(crop)])[0] > 0:
                    boxes.append((x, y, w, h))
                    print(f"Width: {w}, Height: {h}")
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        if boxes:
            rightmost = max(boxes, key=lambda b: b[0] + b[2] / 2) # largest center-x
            fh, fw = frame.shape[:2]
            x_in, y_in, depth = get_position(rightmost, fw, fh)
            
            displacementX_Y = np.sqrt(x_in**2 + y_in**2) #distance from center on screen (independent of depth)
            displacement_Adjusted = np.sqrt(displacementX_Y**2 + depth**2) #actual distance from camera to tomato (hypotenuse of depth and the hypotenuse of X & Y)
            #displacement_Angle = np.degrees(np.arctan2(y_in, x_in)) % 360 # location of tomato relative to center (0/360 = right, 90 = up, 180 = left, 270 = down) (compass like angle)
            #direction_Angle = np.degrees(np.arctan2(displacementX_Y, depth)) # angle of displacement from camera to tomato (angle of hypotenuse of depth and the hypotenuse of X & Y) ()
            yaw_Angle   = np.degrees(np.arctan2(x_in, depth))   # + = right, - = left
            pitch_Angle = np.degrees(np.arctan2(y_in, depth))   # + = up,    - = down  
            
            
            
            info = f"X:{x_in:.1f}in  Y:{y_in:.1f}in  Depth:{depth:.1f}in"
            disp_info = (f"Disp(XY):{displacementX_Y:.1f}in  "
             f"Dist:{displacement_Adjusted:.1f}in  "
             f"Yaw:{yaw_Angle:.0f}deg  "
             f"Pitch:{pitch_Angle:.0f}deg")

            cv2.putText(frame, info, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(frame, disp_info, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            print(info)
            print(disp_info)
        #bounding box end

        label = str(len(boxes)) + " TOMATO DETECTED"
        cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Tomato ML Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'): #q to quit
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    model = train_model()
    run_camera(model)