# 🥊 Real-Time Fight Detection using YOLOv8 Pose Estimation

This project uses **human pose estimation** with **YOLOv8** to detect potential **fighting or aggressive interactions** between two people in a video.  
It evaluates movement dynamics such as **distance**, **arm motion**, **leg motion**, **body tilt**, and **overall motion speed**, combining them into a live “fight score.”

---

## 🎯 Project Objective
Automatically detect and display real-time **fight likelihood** scores in video footage based on human body movement patterns and posture changes.

---

## 🧩 Features

✅ Real-time detection using **Ultralytics YOLOv8 Pose**  
✅ Modular scoring system with **weighted motion metrics**  
✅ Displays live per-frame sub-scores (arms, legs, tilt, etc.)  
✅ Highlights aggressive or abnormal behavior dynamically  
✅ Customizable weights for fine-tuning accuracy  

---

## ⚙️ Requirements

Install dependencies using:


pip install opencv-python numpy ultralytics

---

## 🚀 How It Works

Pose Detection:
Each frame is processed by the YOLOv8 pose model to extract keypoints of all detected persons.

Motion Tracking:
The system computes distances and angles between body joints across consecutive frames.

Feature Extraction:

Distance: Checks how close two people are.

Arms: Calculates angular motion of both arms.

Legs: Measures leg movement magnitude.

Tilt: Detects upper body tilt or instability.

Motion: Estimates total body movement velocity.

Weighted Scoring:
Each of these features contributes to the final fight score, based on configurable weights.

Visualization:
The system overlays live scores and a color-coded “FIGHT” indicator on the video.

---

## ⚖️ Scoring System
Metric	Description	Weight
Distance	People too close together	0.20
Arms	Rapid arm angle changes (punching gestures)	0.35
Legs	Leg motion intensity	0.15
Tilt	Upper body tilt (aggressive posture)	0.25
Motion	General motion activity	0.35

# A fight is detected if the overall score exceeds 0.6.

---

🧩 Example Output
Frame	Detected Fight

	

🟩 Green: Calm / No fight
🟥 Red: High fight probability

---

## 🧮 Modular Functions Explained

| Function                         | Purpose                                 |
| -------------------------------- | --------------------------------------- |
| `euclidean_distance(p1, p2)`     | Distance between keypoints              |
| `angle(a, b, c)`                 | Calculates angle at joint `b`           |
| `get_arm_angles(keypoints)`      | Measures left & right arm bending       |
| `get_leg_motion(prev, curr)`     | Quantifies leg displacement             |
| `get_upper_body_tilt(keypoints)` | Detects upper body posture tilt         |
| `motion_speed(prev, curr)`       | Calculates total motion                 |
| `persons_distance(kp1, kp2)`     | Distance between two people             |
| `compute_scores(...)`            | Generates per-feature fight scores      |
| `fight_score(scores, weights)`   | Combines all metrics into a total score |


---

# 🧑‍💻 Author

Shaikh Azan
📧 [azanasim1@gmail.com]
💡 Focused on AI, Human Pose Estimation, and Intelligent Video Analysis.

## 🪪 License

This project is licensed under the MIT License — use, modify, and share freely.
