import cv2
import numpy as np
from ultralytics import YOLO

# ===================== Utility Functions =====================

def euclidean_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

def get_arm_angles(keypoints):
    left = angle(keypoints[5], keypoints[7], keypoints[9])
    right = angle(keypoints[6], keypoints[8], keypoints[10])
    return left, right

def get_leg_motion(prev, curr):
    leg_indices = [11, 12, 13, 14, 15, 16]  # hips, knees, ankles
    return np.mean([euclidean_distance(prev[i], curr[i]) for i in leg_indices])

def get_upper_body_tilt(keypoints):
    left_shoulder, right_shoulder, left_hip, right_hip = keypoints[5], keypoints[6], keypoints[11], keypoints[12]
    shoulder_line = np.arctan2(left_shoulder[1]-right_shoulder[1], left_shoulder[0]-right_shoulder[0])
    hip_line = np.arctan2(left_hip[1]-right_hip[1], left_hip[0]-right_hip[0])
    return abs(np.degrees(shoulder_line - hip_line))

def motion_speed(prev, curr):
    return np.mean([euclidean_distance(prev[i], curr[i]) for i in range(len(curr))])

def persons_distance(kp1, kp2):
    return euclidean_distance(np.mean(kp1[:17], axis=0), np.mean(kp2[:17], axis=0))

# ===================== Fight Logic =====================

def compute_scores(kp_prev, kp_curr, kp_other_prev, kp_other_curr):
    # Compute sub-scores for each logic
    scores = {
        'distance': 0.0,
        'arms': 0.0,
        'legs': 0.0,
        'tilt': 0.0,
        'motion': 0.0
    }

    # Distance
    dist = persons_distance(kp_curr, kp_other_curr)
    scores['distance'] = max(0, (150 - dist) / 150) if dist < 150 else 0

    # Arm motion
    left_prev, right_prev = get_arm_angles(kp_prev)
    left_curr, right_curr = get_arm_angles(kp_curr)
    arm_motion = abs(left_curr - left_prev) + abs(right_curr - right_prev)
    scores['arms'] = min(1.0, arm_motion / 60.0)

    # Leg motion
    leg_motion = get_leg_motion(kp_prev, kp_curr)
    scores['legs'] = min(1.0, leg_motion / 20.0)

    # Body tilt
    tilt = get_upper_body_tilt(kp_curr)
    scores['tilt'] = min(1.0, tilt / 45.0)

    # Total body motion
    motion = motion_speed(kp_prev, kp_curr)
    scores['motion'] = min(1.0, motion / 20.0)

    return scores

def fight_score(scores, weights):
    return sum(scores[k] * weights[k] for k in weights)

# ===================== Main =====================

def main(video_path):
    model = YOLO("yolov8n-pose.pt")  # you can use yolov11n-pose.pt
    cap = cv2.VideoCapture(video_path)

    prev_keypoints = {}
    weights = {'distance':0.2, 'arms':0.35, 'legs':0.15, 'tilt':0.25, 'motion':0.35}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)
        detections = results[0].keypoints.xy
        fight_detected = False
        live_scores = {'distance':0,'arms':0,'legs':0,'tilt':0,'motion':0,'total':0}

        if len(detections) >= 2:
            for i in range(len(detections)):
                kp_curr = detections[i].cpu().numpy()
                if i in prev_keypoints:
                    kp_prev = prev_keypoints[i]

                    for j in range(len(detections)):
                        if i == j: continue
                        kp_other_curr = detections[j].cpu().numpy()
                        kp_other_prev = prev_keypoints.get(j, kp_other_curr)

                        scores = compute_scores(kp_prev, kp_curr, kp_other_prev, kp_other_curr)
                        total = fight_score(scores, weights)
                        live_scores = {**scores, 'total': total}

                        if total > 0.6:
                            fight_detected = True
                            break
                prev_keypoints[i] = kp_curr

        # ===================== Display Overlay =====================
        y_offset = 40
        color = (0,0,255) if fight_detected else (0,255,0)
        text = f"FIGHT: {live_scores['total']:.2f}"
        cv2.putText(frame, text, (30, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
        y_offset += 30

        # Show individual scores
        for key, val in live_scores.items():
            if key == 'total': continue
            cv2.putText(frame, f"{key}: {val:.2f}", (30, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            y_offset += 25

        results[0].plot(show=False, img=frame)

        cv2.imshow("Fight Detection (Live Scores)", frame)
        if cv2.waitKey(1) == ord('q'):
            break
        
    cap.release()
    cv2.destroyAllWindows()

# ===================== Run =====================
if __name__ == "__main__":
    main("fightingInput.mp4")  # replace with your video path
