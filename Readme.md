Face Recognition System
This is a real-time face recognition system built with Python, Flask, OpenCV, and Twilio. It detects and recognizes faces using a webcam, sends SMS alerts via Twilio when unknown faces are detected for over 5 seconds, and provides a responsive web interface for control and monitoring. The system includes robust camera initialization, filtered logs, and a clean UI for ease of use.
Features

Real-Time Face Detection: Uses OpenCV's Haar Cascade classifier to detect faces in the video feed.
Face Recognition: Employs LBPH Face Recognizer to identify known faces and label unknown ones.
SMS Alerts: Sends SMS notifications via Twilio when an unknown face is detected for more than 5 seconds.
Web Interface: Built with Flask and Tailwind CSS, featuring:
Live video feed display.
Controls to start/stop camera, enable/disable recognition, and add faces.
Real-time log display with filtering (essential logs by default, debug logs optional via toggle).

Log Filtering: Shows only critical logs (e.g., camera events, SMS sent, face added) by default, with debug logs (e.g., face detection counts) available when enabled.
Reliable Camera Handling: Includes retry logic to prevent initial "Failed to capture frame" errors, ensuring stable camera initialization.
Responsive Design: Works on desktop and mobile devices with a sidebar for controls and logs.

Requirements

Software:
Python 3.8 or later
Flask, Flask-SocketIO, opencv-contrib-python, numpy, twilio

Hardware:
Webcam or external camera

Other:
Internet connection for Twilio and dependency installation
Twilio account for SMS alerts

Operating Systems:
Windows 10/11 (primary focus)
Linux/MacOS supported with minor adjustments (e.g., virtual environment activation)

Installation
For detailed setup instructions on Windows, see INSTALL_WINDOWS.md. Summary:

Install Python 3.8+ and ensure it’s added to PATH.
Create a virtual environment:python -m venv venv
venv\Scripts\activate

Install dependencies:pip install flask flask-socketio opencv-contrib-python numpy twilio

Configure Twilio credentials in app.py:
Replace YOUR_TWILIO_ACCOUNT_SID, YOUR_TWILIO_AUTH_TOKEN, YOUR_TWILIO_PHONE_NUMBER, and YOUR_RECIPIENT_PHONE_NUMBER.

Ensure project structure:
app.py
templates/index.html
face_templates/ (created automatically)

Run the application:python app.py

Access at http://localhost:5000.

Usage

Access the Web Interface:
Open http://localhost:5000 in a web browser.

Start Camera:
Click "Start Camera" to begin the video feed.
The feed should start within 1–2 seconds, with a log showing "Camera started (index X)" in green.

Add a Face:
Enter a name in the input field.
Ensure a face is visible in the camera.
Click "Add Face" to register the face.
Check logs for "Added face for [name]" (green) or errors (red).

Enable Face Recognition:
Click "Enable Recognition" to start identifying faces.
Known faces are labeled with names and confidence scores; unknown faces are marked "UNKNOWN".

Monitor Unknown Faces:
If an unknown face is detected for >5 seconds, an SMS is sent, and logs show:
"Unknown face detected, starting timer" (gray).
"Unknown face detected for over 5 seconds, SMS sent" (green).

When the face leaves, logs show "Unknown face no longer detected, resetting timer" (gray).

View Logs:
Essential logs (e.g., camera events, SMS sent, face added) appear in the sidebar.
Check "Show Debug Logs" to view detailed logs (e.g., face detection counts, recognition confidence).
Logs are color-coded: green (SUCCESS), red (ERROR), gray (INFO/DEBUG).

Stop Camera:
Click "Stop Camera" to end the feed, with a log showing "Camera stopped" (green).

Project Structure

app.py: Main application script handling:
Camera initialization and video streaming.
Face detection and recognition using OpenCV.
Twilio SMS alerts.
Real-time log updates via SocketIO.

templates/index.html: Web interface with:
Video feed display.
Controls for camera, recognition, and face addition.
Log display with debug toggle.

face_templates/: Stores face template images for recognition.
face_recognition_data.json: Stores face names for persistence.

Technical Details

Framework: Flask for web serving, Flask-SocketIO for real-time log updates.
Face Detection: OpenCV Haar Cascade (haarcascade_frontalface_alt.xml) for detecting faces.
Face Recognition: LBPH Face Recognizer for matching faces against stored templates.
SMS Alerts: Twilio API sends SMS when unknown faces are detected for >5 seconds.
Log Filtering: Only INFO, SUCCESS, ERROR logs appear in the UI by default; DEBUG logs (e.g., face detection counts) are shown when debug mode is enabled.
Camera Handling: Retries frame capture (5 attempts) and video feed loading (3 attempts) to prevent initialization errors.
UI: Tailwind CSS for a responsive, modern interface with color-coded logs and a sidebar for controls/logs.
Error Handling: Robust retry logic and detailed logs for camera, recognition, and SMS errors.

Troubleshooting

Camera Issues ("Failed to capture frame"):
Ensure no other application is using the camera.
Test with:import cv2
cap = cv2.VideoCapture(0)
while cap.isOpened():
ret, frame = cap.read()
if ret:
cv2.imshow('Test', frame)
if cv2.waitKey(1) & 0xFF == ord('q'):
break
cap.release()
cv2.destroyAllWindows()

In app.py, increase time.sleep(1) in start_camera to time.sleep(2) or adjust retry counts.

No Video Feed:
Check browser console (Right-click > Inspect > Console) for errors.
Access http://localhost:5000/video_feed directly to verify the stream.
Ensure logs show "Camera started" without errors.

Twilio SMS Not Sending:
Verify credentials in app.py.
Test with:from twilio.rest import Client
client = Client("YOUR*ACCOUNT_SID", "YOUR_AUTH_TOKEN")
message = client.messages.create(body="Test", from*="YOUR_TWILIO_NUMBER", to="YOUR_RECIPIENT_NUMBER")
print(message.sid)

Check Twilio Console (https://console.twilio.com/) for errors or rate limits.

Too Many Logs:
Ensure "Show Debug Logs" is unchecked.
Verify ui_visible=False for non-critical logs in app.py.

Recognition Issues:
Add multiple face images per person for better accuracy.
Adjust confidence < 100 threshold in detect_and_recognize_faces if needed.

Future Improvements

Add functionality to delete or edit stored faces.
Support multiple cameras or camera selection.
Integrate deep learning models (e.g., DeepFace) for improved recognition accuracy.
Add user authentication for secure access.
Implement log export or persistent storage.

License
MIT License. Feel free to use, modify, and distribute this code.
Contact
For issues, feature requests, or contributions, please open an issue on the repository or contact the developer.
