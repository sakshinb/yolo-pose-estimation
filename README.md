# Group Member
- Preeti Koli – PRN: 202301040213
- Sakshi Bhingarkar – PRN: 202301040260
- Vaishnavi Thorave – PRN: 202301040261
- Kulshree Nakshane – PRN: 202301040299

# 🧍 YOLOv8 Pose Estimation – Human Pose Detection System

## 📌 Overview
This project implements a **human pose estimation system** using the **YOLOv8 deep learning model** to detect and analyze key body joints from images and videos. It leverages a custom dataset with annotated human keypoints (head, shoulders, elbows, wrists, hips, knees, ankles) and applies transfer learning for efficient training and accurate predictions.
## ⚙️ Methodology
- **Dataset**: Annotated human keypoints, split into training, validation, and testing sets.  
- **Model**: Pretrained YOLOv8 pose model (`yolov8n-pose.pt`) fine-tuned on the custom dataset.  
- **Training**: Performed locally on an **NVIDIA RTX 3050 GPU** for faster computation.  
- **Learning**: Model trained to capture spatial relationships between joints under varying angles, lighting, and occlusions.  
- **Deployment**: Best model (`best.pt`) used for predictions on images and videos, outputting keypoints, confidence scores, and skeleton overlays.  
## 🚀 Key Achievements
- Successfully implemented YOLOv8 pose estimation model  
- Applied **transfer learning** for faster convergence  
- Achieved accurate **human keypoint detection**  
- Generated **real-time pose skeleton visualization**  
- Enabled **image and video-based predictions**  
- Utilized **GPU acceleration** for efficient training  
## 🎯 Applications
- Fitness and exercise monitoring  
- Sports performance analysis  
- Gesture recognition systems  
- Surveillance and activity detection  
- Healthcare and physiotherapy analysis  
- Human-computer interaction  
## 📊 Results
- Accurate detection of human keypoints  
- Real-time skeleton reconstruction and visualization  
- Robust performance under occlusion, lighting variation, and different viewing angles  
## 🖥️ Local Deployment
The trained model can be deployed locally to process **live or recorded video** for pose detection without retraining. This enables lightweight, real-time applications on consumer hardware.
## ✅ Conclusion
This project demonstrates the **practical implementation of YOLOv8 for human pose estimation**. The model effectively detects body keypoints and reconstructs human poses with strong accuracy, highlighting the capability of lightweight YOLO models for **real-time applications and local deployment**.
