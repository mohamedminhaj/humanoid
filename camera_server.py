
import sys
import struct
from picamera2 import Picamera2

WIDTH  = 640
HEIGHT = 480

picam = Picamera2()
config = picam.create_preview_configuration(
    main={"size": (WIDTH, HEIGHT), "format": "RGB888"}
)
picam.configure(config)
picam.start()

# Signal to parent process that camera is ready
sys.stderr.write("CAMERA_READY\n")
sys.stderr.flush()

try:
    while True:
        frame = picam.capture_array()   # HxWx3 RGB uint8 numpy array
        data  = frame.tobytes()
        # 4-byte length header + raw pixel data
        sys.stdout.buffer.write(struct.pack("I", len(data)))
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
except (BrokenPipeError, KeyboardInterrupt):
    pass
finally:
    picam.stop()