\# 🧠 Facial Emotion Recognition Through Custom Lightweight CNN Model



A real-time facial emotion recognition system developed as a \*\*Final Year Project\*\* by students of Sri Venkateswara College of Engineering, Tirupati.



\---



\## 👥 Team Members



| Name | Roll Number |

|------|------------|

| Dudde Hithesh | 22BFA32022 |

| M Lasya | 22BFA32062 |

| Gurram Praveen | 22BFA32038 |

| GollaPinni Prasanth | 22BFA32033 |



\*\*Under the guidance of:\*\* S Narasimhulu, M.Tech (Ph.D)



\---



\## 📌 Project Overview



This project implements a \*\*lightweight CNN model\*\* for real-time facial emotion recognition that runs on both:

\- 💻 \*\*Laptop\*\* (Python + OpenCV)

\- 📱 \*\*Mobile\*\* (Flutter + TFLite)



Unlike traditional cloud-based systems, our solution processes everything \*\*on-device\*\* for:

\- ⚡ Zero latency

\- 🔒 Enhanced privacy

\- 📴 No internet required



\---



\## 😊 Emotions Detected



| Emotion | Hospital Message |

|---------|-----------------|

| 😠 Angry | Patient is agitated — Medical staff required |

| 🤢 Disgust | Patient is uncomfortable — Check environment |

| 😨 Fear | Patient is fearful — Needs reassurance |

| 😊 Happy | Patient is happy — Condition is stable |

| 😐 Neutral | Patient is calm — Monitoring continues |

| 😢 Sad | Patient is sad — Needs attention |

| 😲 Surprise | Patient is startled — Check surroundings |



\---



\## 🧬 Model Details



| Property | Value |

|----------|-------|

| Dataset | FER-2013 (28,709 training images) |

| Architecture | Custom lightweight Sequential CNN |

| Model Accuracy | 67.9% |

| Inference Time | \~35ms per frame |

| Input Size | 48x48 grayscale |

| Output | 7 emotion classes |

| Mobile Format | TFLite (int8 quantization) |

| Model Size | \~3.4 MB |



\---



\## 💻 Laptop Version (Python)



\### Features

\- Real-time emotion detection using OpenCV + TensorFlow

\- Face detection using Haar Cascade Classifier

\- Blue bounding box drawn around detected face

\- Emotion label with confidence percentage shown above box

\- Medical use case messages displayed in green



\### How to Run

```bash

cd laptop\_version

pip install tensorflow opencv-python numpy

python detect\_emotion.py

```



\### Requirements

\- Python 3.10

\- TensorFlow 2.13

\- OpenCV 4.8

\- NumPy



\---



\## 📱 Flutter Mobile App



\### Features

\- Android app built with Flutter

\- On-device inference using TFLite

\- Front camera real-time emotion detection

\- Color-coded emotion display

\- Medical messages for hospital use case

\- No internet connection required



\### How to Run

```bash

cd flutter\_app

flutter pub get

flutter run

```



\### Requirements

\- Flutter 3.x

\- Android SDK

\- Physical Android device (recommended)



\---



\## 🏥 Hospital Use Case



This system is designed for \*\*patient emotion monitoring\*\* in hospital settings. Medical staff can use this to:

\- Monitor patient emotional state remotely

\- Get real-time alerts when patients show distress

\- Track emotional patterns over time



\---



\## 🛠️ Tech Stack



| Layer | Technology |

|-------|-----------|

| Language (Laptop) | Python 3.10 |

| ML Framework | TensorFlow 2.13 / TFLite |

| Computer Vision | OpenCV 4.8 |

| Mobile Framework | Flutter / Dart |

| Dataset | FER-2013 |

| Face Detection | Haar Cascade (Laptop) / ML Kit (Mobile) |



\---



\## 📁 Repository Structure



Facial-Emotion-Recognition/

│

├── laptop\_version/

│   ├── train\_model.py        # CNN model training

│   ├── detect\_emotion.py     # Real-time webcam detection

│   └── convert\_to\_tflite.py  # Convert model to TFLite

│

├── flutter\_app/

│   ├── lib/main.dart         # Main Flutter app code

│   ├── assets/               # TFLite model

│   ├── android/              # Android config

│   └── pubspec.yaml          # Flutter dependencies

│

└── README.md



\---



\## 🏫 Department



\*\*Computer Science and Engineering (Data Science)\*\*

Sri Venkateswara College of Engineering (Autonomous)

Karakambadi Road, Tirupati - 517507

\*\*Batch:\*\* 2022-2026



\---



\## 📊 Results



| Platform | FPS | Accuracy | Latency |

|----------|-----|----------|---------|

| Laptop (Python) | \~30 FPS | 67.9% | \~35ms |

| Mobile (Flutter) | \~10 FPS | \~65% | \~100ms |





