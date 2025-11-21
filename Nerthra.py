import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance
from collections import deque
import math
import time

def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    if C < 0.01:
        return 0.3
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = distance.euclidean(mouth['top'], mouth['bottom'])
    B = distance.euclidean(mouth['left'], mouth['right'])
    if B < 0.01:
        return 0.0
    mar = A / B
    return mar

def get_head_pose(landmarks, w, h):
    nose_tip = np.array([landmarks[1].x * w, landmarks[1].y * h])
    chin = np.array([landmarks[152].x * w, landmarks[152].y * h])
    forehead = np.array([landmarks[10].x * w, landmarks[10].y * h])
    left_eye_corner = np.array([landmarks[33].x * w, landmarks[33].y * h])
    right_eye_corner = np.array([landmarks[263].x * w, landmarks[263].y * h])
    face_height = abs(forehead[1] - chin[1])
    nose_offset = nose_tip[1] - forehead[1]
    pitch_ratio = nose_offset / face_height if face_height > 0 else 0.5
    eye_dx = right_eye_corner[0] - left_eye_corner[0]
    eye_dy = right_eye_corner[1] - left_eye_corner[1]
    roll_angle = math.degrees(math.atan2(eye_dy, eye_dx))
    nose_x = nose_tip[0]
    left_x = left_eye_corner[0]
    right_x = right_eye_corner[0]
    face_width = right_x - left_x

    if face_width > 0:
        yaw_ratio = (nose_x - left_x) / face_width
    else:
        yaw_ratio = 0.5

    PITCH_THRESHOLD_UP = 0.40
    PITCH_THRESHOLD_DOWN = 0.65
    ROLL_THRESHOLD = 15
    YAW_THRESHOLD = 0.12

    is_tilted = False
    tilt_message = ""

    if pitch_ratio < PITCH_THRESHOLD_UP:
        is_tilted = True
        tilt_message = "Head tilted UP"
    elif pitch_ratio > PITCH_THRESHOLD_DOWN:
        is_tilted = True
        tilt_message = "Head tilted DOWN"

    yaw_deviation = abs(yaw_ratio - 0.5)
    if yaw_deviation > YAW_THRESHOLD:
        is_tilted = True
        if tilt_message:
            tilt_message += " & SIDEWAYS"
        else:
            tilt_message = "Head turned SIDEWAYS"

    if abs(roll_angle) > ROLL_THRESHOLD:
        is_tilted = True
        if "SIDEWAYS" not in tilt_message:
            if tilt_message:
                tilt_message += " & TILTED"
            else:
                tilt_message = "Head TILTED"

    return pitch_ratio, roll_angle, is_tilted, tilt_message

class HeadMovementDetector:
    def __init__(self, window_size=40, movement_threshold=0.10, min_changes=5):
        self.pitch_history = deque(maxlen=window_size)
        self.movement_threshold = movement_threshold
        self.min_changes = min_changes
        self.unusual_behavior_counter = 0
        self.alert_cooldown = 0
        
    def update(self, pitch):
        self.pitch_history.append(pitch)
        if self.alert_cooldown > 0:
            self.alert_cooldown -= 1
        if len(self.pitch_history) < self.pitch_history.maxlen:
            return False, ""

        direction_changes = 0
        for i in range(1, len(self.pitch_history) - 1):
            prev_pitch = self.pitch_history[i - 1]
            curr_pitch = self.pitch_history[i]
            next_pitch = self.pitch_history[i + 1]
            movement1 = curr_pitch - prev_pitch
            movement2 = next_pitch - curr_pitch
            if abs(movement1) > self.movement_threshold:
                if (movement1 > 0 and movement2 < 0) or (movement1 < 0 and movement2 > 0):
                    direction_changes += 1
        
        pitch_range = max(self.pitch_history) - min(self.pitch_history)
        is_unusual = (direction_changes >= self.min_changes and pitch_range > 0.20)

        if is_unusual:
            self.unusual_behavior_counter += 1
            if self.unusual_behavior_counter > 5 and self.alert_cooldown == 0:
                self.alert_cooldown = 90
                print("ALERT: Unusual head movement detected - constant up/down motion!")
                return True, "UNUSUAL HEAD MOVEMENT!"
            return True, "Unusual head behavior"
        else:
            self.unusual_behavior_counter = max(0, self.unusual_behavior_counter - 1)
        
        return False, ""

class DrowsinessDetector:
    def __init__(self):
        self.eye_closed_frames = 0
        self.prolonged_closure_threshold = 20
        self.microsleep_threshold = 35
        self.prolonged_closures = 0
        self.last_closure_time = 0
        self.yawn_times = deque(maxlen=10)
        self.frequent_yawn_window = 60
        self.frequent_yawn_threshold = 2
        self.ear_history = deque(maxlen=150)
        self.blink_times = deque(maxlen=30)
        self.drowsiness_indicators = {
            'prolonged_closure': 0,
            'frequent_yawns': 0,
            'low_ear_average': 0,
            'abnormal_blink_rate': 0
        }
        self.alert_cooldown = 0
        self.last_alert_time = 0
        
    def update(self, ear, mar, ear_threshold, mar_threshold, current_time):
        self.ear_history.append(ear)
        if self.alert_cooldown > 0:
            self.alert_cooldown -= 1
        self.drowsiness_indicators = {
            'prolonged_closure': 0,
            'frequent_yawns': 0,
            'low_ear_average': 0,
            'abnormal_blink_rate': 0
        }
        
        if ear < ear_threshold:
            self.eye_closed_frames += 1
            if self.prolonged_closure_threshold <= self.eye_closed_frames < self.microsleep_threshold:
                self.drowsiness_indicators['prolonged_closure'] = 60
                if current_time - self.last_closure_time > 3:
                    self.prolonged_closures += 1
                    self.last_closure_time = current_time
                    print(f"Prolonged eye closure detected! Count: {self.prolonged_closures}")
            elif self.eye_closed_frames >= self.microsleep_threshold:
                self.drowsiness_indicators['prolonged_closure'] = 85
                print(f"MICROSLEEP! Eyes closed for {self.eye_closed_frames} frames")
        else:
            self.eye_closed_frames = 0
        
        yawns_in_window = sum(1 for t in self.yawn_times if current_time - t < self.frequent_yawn_window)
        if yawns_in_window >= self.frequent_yawn_threshold:
            self.drowsiness_indicators['frequent_yawns'] = 30
            if yawns_in_window >= 4:
                self.drowsiness_indicators['frequent_yawns'] = 45
        
        if len(self.ear_history) >= 100:
            recent_ear = list(self.ear_history)[-100:]
            avg_ear = np.mean(recent_ear)
            std_ear = np.std(recent_ear)
            if avg_ear < ear_threshold * 1.08:
                self.drowsiness_indicators['low_ear_average'] = 35
            if avg_ear < ear_threshold * 1.12 and std_ear < 0.025:
                self.drowsiness_indicators['low_ear_average'] = 45
        
        if len(self.blink_times) >= 15:
            time_span = current_time - self.blink_times[0]
            if time_span > 0:
                blinks_per_minute = (len(self.blink_times) / time_span) * 60
                if blinks_per_minute < 12:
                    self.drowsiness_indicators['abnormal_blink_rate'] = 35
                elif blinks_per_minute > 35:
                    self.drowsiness_indicators['abnormal_blink_rate'] = 25

        drowsiness_score = sum(self.drowsiness_indicators.values())
        drowsiness_score = min(drowsiness_score, 100)

        if self.prolonged_closures > 0:
            history_penalty = min(self.prolonged_closures * 8, 25)
            drowsiness_score = min(drowsiness_score + history_penalty, 100)

        if drowsiness_score >= 55:
            is_drowsy = True
            drowsiness_level = "CRITICAL"
            alert_message = "CRITICAL DROWSINESS!"
        elif drowsiness_score >= 35:
            is_drowsy = True
            drowsiness_level = "HIGH"
            alert_message = "HIGH DROWSINESS DETECTED!"
        elif drowsiness_score >= 20:
            is_drowsy = True
            drowsiness_level = "MODERATE"
            alert_message = "Drowsiness Warning"
        else:
            is_drowsy = False
            drowsiness_level = "ALERT"
            alert_message = ""
        
        if is_drowsy and drowsiness_score >= 35 and self.alert_cooldown == 0:
            self.alert_cooldown = 60
            print(f"DROWSINESS ALERT: {alert_message} (Score: {drowsiness_score:.0f})")
            print(f"   Indicators: {self.drowsiness_indicators}")
        
        return is_drowsy, drowsiness_level, alert_message, drowsiness_score
    
    def register_blink(self, current_time):
        self.blink_times.append(current_time)
    
    def register_yawn(self, current_time):
        self.yawn_times.append(current_time)

mp_face_mesh = mp.solutions.face_mesh
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]

UPPER_LIP = 13
LOWER_LIP = 14
MOUTH_LEFT = 78
MOUTH_RIGHT = 308

EAR_BUFFER = deque(maxlen=50)
EAR_THRESHOLD = 0.20
EAR_CONSEC_FRAMES = 3
MAX_BLINK_FRAMES = 15

MAR_BUFFER = deque(maxlen=50)
MAR_THRESHOLD = 0.5
MAR_CONSEC_FRAMES = 10

blink_counter = 0
total_blinks = 0
yawn_counter = 0
total_yawns = 0

head_movement_detector = HeadMovementDetector(
    window_size=40,
    movement_threshold=0.10,
    min_changes=5
)

drowsiness_detector = DrowsinessDetector()

cap = cv2.VideoCapture(0)
with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        mar = 0.0
        pitch = 0.0
        roll = 0.0
        current_time = time.time()

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                landmarks = face_landmarks.landmark
                mouth_coords = {
                    'top': np.array([landmarks[UPPER_LIP].x * w, landmarks[UPPER_LIP].y * h]),
                    'bottom': np.array([landmarks[LOWER_LIP].x * w, landmarks[LOWER_LIP].y * h]),
                    'left': np.array([landmarks[MOUTH_LEFT].x * w, landmarks[MOUTH_LEFT].y * h]),
                    'right': np.array([landmarks[MOUTH_RIGHT].x * w, landmarks[MOUTH_RIGHT].y * h])
                }

                mar = mouth_aspect_ratio(mouth_coords)
                pitch, roll, is_tilted, tilt_message = get_head_pose(landmarks, w, h)
                is_unusual_movement, unusual_message = head_movement_detector.update(pitch)

                if is_unusual_movement:
                    cv2.putText(frame, "WARNING", (30, 50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    cv2.putText(frame, unusual_message, (30, 90), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    cv2.putText(frame, "Please keep head steady!", (30, 130), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)
                    blink_counter = 0
                    yawn_counter = 0
                
                elif is_tilted:
                    cv2.putText(frame, "WARNING!", (30, 50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    cv2.putText(frame, tilt_message, (30, 90), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    blink_counter = 0
                    yawn_counter = 0
                
                else:
                    left_eye = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in LEFT_EYE_INDICES])
                    right_eye = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in RIGHT_EYE_INDICES])

                    left_ear = eye_aspect_ratio(left_eye)
                    right_ear = eye_aspect_ratio(right_eye)
                    ear = (left_ear + right_ear) / 2.0

                    EAR_BUFFER.append(ear)
                    MAR_BUFFER.append(mar)
                    
                    if len(EAR_BUFFER) > 10:
                        EAR_THRESHOLD = np.mean(EAR_BUFFER) * 0.75
                    
                    if len(MAR_BUFFER) > 10:
                        MAR_THRESHOLD = np.mean(MAR_BUFFER) * 1.5

                    if ear < EAR_THRESHOLD:
                        blink_counter += 1
                    else:
                        if EAR_CONSEC_FRAMES <= blink_counter <= MAX_BLINK_FRAMES:
                            total_blinks += 1
                            drowsiness_detector.register_blink(current_time)
                            print(f"✓ Blink #{total_blinks}")
                        blink_counter = 0

                    if mar > MAR_THRESHOLD:
                        yawn_counter += 1
                    else:
                        if yawn_counter >= MAR_CONSEC_FRAMES:
                            total_yawns += 1
                            drowsiness_detector.register_yawn(current_time)
                            print(f"Yawn #{total_yawns}")
                        yawn_counter = 0

                    is_drowsy, drowsiness_level, drowsy_message, drowsiness_score = drowsiness_detector.update(
                        ear, mar, EAR_THRESHOLD, MAR_THRESHOLD, current_time
                    )

                    cv2.drawContours(frame, [cv2.convexHull(left_eye)], -1, (0, 255, 0), 1)
                    cv2.drawContours(frame, [cv2.convexHull(right_eye)], -1, (0, 255, 0), 1)

                    cv2.rectangle(frame, 
                                tuple(mouth_coords['left'].astype(int)), 
                                tuple(mouth_coords['right'].astype(int)), 
                                (255, 0, 255), 1)
                    cv2.line(frame, 
                           tuple(mouth_coords['top'].astype(int)), 
                           tuple(mouth_coords['bottom'].astype(int)), 
                           (255, 0, 255), 1)
                    
                    if is_drowsy:
                        if drowsiness_level == "CRITICAL":
                            cv2.putText(frame, "CRITICAL DROWSINESS!", (30, 50), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                            cv2.putText(frame, "TAKE A BREAK NOW!", (30, 90), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                            cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 10)
                        elif drowsiness_level == "HIGH":
                            cv2.putText(frame, "HIGH DROWSINESS", (30, 50), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 140, 255), 2)
                            cv2.putText(frame, drowsy_message, (30, 90), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)
                        else:
                            cv2.putText(frame, "Drowsiness Warning", (30, 50), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
                    elif yawn_counter > 0:
                        cv2.putText(frame, "Yawning...", (30, 90), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 165, 0), 2)
                        cv2.putText(frame, "Status: OK", (30, 50), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    elif blink_counter > 0:
                        cv2.putText(frame, "Blinking...", (30, 50), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    else:
                        cv2.putText(frame, "Status: OK", (30, 50), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    score_color = (0, 255, 0) if drowsiness_score < 20 else (0, 200, 255) if drowsiness_score < 35 else (0, 140, 255) if drowsiness_score < 55 else (0, 0, 255)
                    cv2.putText(frame, f"Drowsiness: {drowsiness_score:.0f}/100", (30, 170), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, score_color, 2)
                
                cv2.putText(frame, f"Pitch: {pitch:.2f} Roll: {roll:.1f}deg MAR: {mar:.2f}", 
                           (30, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.putText(frame, f"Blinks: {total_blinks}", (w-250, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"Yawns: {total_yawns}", (w-250, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 165, 0), 2)
        
        cv2.imshow("Blink, Yawn & Drowsiness Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
