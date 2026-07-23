# Arabic Sign Language Detection System (ArSLDS) 🤟

A real-time, web-based computer vision application designed to detect and translate **Arabic Sign Language (ArSL)** gestures into readable Arabic text.

This project was developed to help bridge the communication gap for the **deaf and hard-of-hearing community in the Arab world** by providing an accessible and efficient sign language recognition system.

## Features
- **Real-time Detection:** Achieves high-accuracy, real-time gesture recognition with **less than 1 second of latency**.
- **Client-Side Edge Computing:** Processes video feeds securely and efficiently within the browser.
- **Robust Tracking:** Utilizes **Google MediaPipe** to extract 3D hand landmarks under varying environmental conditions.
- **Deep Learning Inference:** Powered by a custom **PyTorch Convolutional Neural Network (CNN)** trained on more than **43,000 samples** across **32 Arabic Sign Language (ArSL) classes**.
- **Confidence-Gating:** Employs sliding-window voting logic to reduce prediction flickering and ensure stable translation output.

## Tech Stack
- **Machine Learning & Computer Vision:** Python, PyTorch (CUDA Optimized), OpenCV, Google MediaPipe
- **Web Backend:** Flask, REST APIs, MJPEG Streaming
- **Frontend:** HTML5, CSS3, JavaScript

## Datasets Used
- **RGB Arabic Alphabets Sign Language Dataset**
- **Arabic Alphabets Sign Language Dataset (ArASL)**

## Screenshots

### System Interface
> *Real-time Arabic Sign Language detection and word composition in action.*

![ArSLDS Interface](image_c424b6.jpg)

## How to Run Locally

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/ArSLDS-Arabic-Sign-Language-Detection.git](https://github.com/your-username/ArSLDS-Arabic-Sign-Language-Detection.git)
```

### 2. Activate the Virtual Environment
If you are using a virtual environment, activate it with:
```bash
venv\Scripts\activate
```

### 3. Install Dependencies
Install the required Python packages using:
```bash
pip install -r requirements.txt
```

### 4. Run the Flask Server
Start the application by running:
```bash
python app.py
```

### 5. Open the Application
Open your web browser and navigate to:
```bash
http://localhost:5000/
```

## Contributors
* Hamad Lafi Alharbi 
* Osama Nashi Aldhafeeri 
* Talal Qasem Alanazi 
* Riyadh Saeed Alghamdi 
* Mohammad Daham Alshammari 

## Project Overview
The Arabic Sign Language Detection System (ArSLDS) combines computer vision, deep learning, and web technologies to provide real-time Arabic Sign Language recognition.

By leveraging PyTorch, OpenCV, and Google MediaPipe, the system identifies hand gestures and translates recognized signs into readable Arabic text. The application is designed with a focus on real-time performance, robust hand tracking, and stable prediction output.

## License
This project is intended for academic and educational purposes. Please refer to the repository for licensing and usage information.
