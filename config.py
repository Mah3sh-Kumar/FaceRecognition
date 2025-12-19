import os

# Configuration for the face recognition system

# Directory paths
KNOWN_FACES_DIR = "known_faces"
IMAGES_DIR = os.path.join(KNOWN_FACES_DIR, "images")
ENCODINGS_DIR = os.path.join(KNOWN_FACES_DIR, "encodings")

# Recognition parameters
FACE_MATCH_THRESHOLD = 0.5  # Lower is more strict
MIN_FACE_SIZE = 100  # Minimum face size in pixels
MAX_FACE_DISTANCE = 0.6  # Maximum distance for a positive match
CONFIDENCE_THRESHOLD = 0.8  # Minimum confidence for face detection

# Camera settings
CAMERA_INDEX = 0  # Default camera
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# UI settings
WINDOW_TITLE = "Face Recognition System"
WINDOW_WIDTH = 400
WINDOW_HEIGHT = 300

# Messages
WELCOME_MESSAGE = "Face Recognition System"
REGISTER_INSTRUCTIONS = "📸 Press 'S' to capture face | 'Q' to quit"
RECOGNIZE_INSTRUCTIONS = "Press 'Q' to quit"
FACE_SAVED_MESSAGE = "✅ Face registered for {}"
FACE_SAVE_ERROR = "❌ Ensure exactly ONE face is visible"
NO_FACE_DETECTED = "No face detected. Please ensure your face is visible to the camera."
MULTIPLE_FACES_DETECTED = "Multiple faces detected. Please ensure only one face is visible."

# Error messages
CAMERA_ERROR = "Error: Could not access camera. Please check if another application is using it."
ENCODING_ERROR = "Error: Could not generate face encoding. Please try again."
LOADING_ERROR = "Error: Could not load known faces. Please check the encodings directory."