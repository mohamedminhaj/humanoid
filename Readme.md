## Running the Face Detection System

### 1. Activate the virtual environment
```bash
source ~/humonoid/env/bin/activate
```

### 2. Navigate to the project folder
```bash
cd ~/humonoid
```

### 3. Run the face detection system
```bash
python3 face_detection.py
```

> `face_detection.py` automatically launches `camera_server.py` in the background using the system Python (`/usr/bin/python3`) to access the Pi Camera via `picamera2`/`libcamera`. You do not need to run `camera_server.py` separately or pipe it manually — both processes are managed internally through a subprocess pipe.

### Quitting
Press **Q** in the video window, or **Ctrl+C** in the terminal, to stop the program.

### Every time you restart the Pi
```bash
source ~/humonoid/env/bin/activate
cd ~/humonoid
python3 face_detection.py
```