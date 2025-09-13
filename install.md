Face Recognition System Installation Guide for Windows
This guide provides detailed instructions to install and run the face recognition system on a Windows machine. The system uses Python, Flask, OpenCV, and Twilio to provide real-time face detection, recognition, and SMS alerts for unknown faces detected for over 5 seconds. The web interface includes a video feed, controls, and filtered logs for user interaction.
Prerequisites

Operating System: Windows 10 or 11 (64-bit recommended).
Hardware: Webcam or external camera connected to your PC.
Internet Connection: Required for downloading dependencies and Twilio SMS functionality.
Twilio Account: Required for SMS alerts (sign up at twilio.com).
Administrator Privileges: May be needed for installing software or drivers.

Step-by-Step Installation

1. Install Python

Download Python 3.8 or later (3.10 recommended) from python.org. Select the 64-bit installer for Windows.
Run the installer:
Check "Add Python to PATH" at the bottom of the installer window.
Choose "Install Now" or customize to include pip and optional features.

Verify installation by opening Command Prompt (cmd):python --version
pip --version

Expected output: Python version (e.g., Python 3.10.0) and pip version (e.g., pip 22.3).

2. Install Git (Optional)
   If you’re cloning the project from a Git repository:

Download and install Git for Windows from git-scm.com.
Verify installation:git --version

Expected output: git version X.X.X.

3. Set Up Project Directory

Open Command Prompt and create a project directory:mkdir C:\FaceRecognition
cd C:\FaceRecognition

If using Git, clone the repository:git clone <repository-url>

Otherwise, manually place the following files in C:\FaceRecognition:
app.py: Main application script.
templates/index.html: Web interface file.

4. Create and Activate a Virtual Environment

Create a virtual environment to isolate dependencies:python -m venv venv

Activate the virtual environment:venv\Scripts\activate

The prompt should show (venv) to indicate the virtual environment is active.

5. Install Dependencies
   Install required Python packages:
   pip install flask flask-socketio opencv-contrib-python numpy twilio

flask: Web framework for serving the application.
flask-socketio: Real-time log updates in the web interface.
opencv-contrib-python: OpenCV with face recognition modules.
numpy: Array operations for image processing.
twilio: SMS notifications for unknown faces.

Verify installation:
pip list

Ensure all packages are listed with their versions. 6. Configure Twilio Credentials

Sign up for a Twilio account at twilio.com.
From the Twilio Console, obtain:
Account SID
Auth Token
Twilio phone number (e.g., +1XXXXXXXXXX)

Open app.py in a text editor (e.g., Notepad or VS Code) and replace the placeholders:self.twilio_client = Client("YOUR_TWILIO_ACCOUNT_SID", "YOUR_TWILIO_AUTH_TOKEN")
self.twilio_from = "YOUR_TWILIO_PHONE_NUMBER"
self.twilio_to = "YOUR_RECIPIENT_PHONE_NUMBER"

Replace YOUR_TWILIO_ACCOUNT_SID and YOUR_TWILIO_AUTH_TOKEN with your Twilio credentials.
Replace YOUR_TWILIO_PHONE_NUMBER with your Twilio number.
Replace YOUR_RECIPIENT_PHONE_NUMBER with the phone number to receive SMS alerts (e.g., +1XXXXXXXXXX).

7. Set Up Project Structure
   Ensure the project directory (C:\FaceRecognition) contains:

app.py: Main application script.
templates/index.html: Web interface (create a templates folder if needed).
face_templates/: Directory for storing face template images (created automatically).

Create the face_templates directory:
mkdir face_templates

8. Verify Webcam
   Ensure your webcam is working:

Open Device Manager (Win + X > Device Manager) and check for your camera under "Cameras" or "Imaging devices."
Test the camera with a simple script:import cv2
cap = cv2.VideoCapture(0)
while cap.isOpened():
ret, frame = cap.read()
if ret:
cv2.imshow('Test', frame)
if cv2.waitKey(1) & 0xFF == ord('q'):
break
cap.release()
cv2.destroyAllWindows()

Save as test_camera.py, run with python test_camera.py, and ensure the webcam feed appears. Press q to exit.

9. Run the Application

Ensure the virtual environment is active:venv\Scripts\activate

Run the application:python app.py

Open a web browser and navigate to http://localhost:5000.

10. Test the Application

Start Camera:
Click "Start Camera" and verify the video feed starts within 1–2 seconds.
Check logs for "Camera started (index X)" in green.

Add Face:
Enter a name, ensure a face is visible, and click "Add Face."
Confirm logs show "Added face for [name]" in green.

Enable Recognition:
Click "Enable Recognition" and show a known face to verify recognition.
Logs should not show "Unknown face" for known faces.

Test Unknown Face Detection:
Show an unrecognized face for >5 seconds.
Verify an SMS is received and logs show:
"Unknown face detected, starting timer" (gray).
"Unknown face detected for over 5 seconds, SMS sent" (green).

Logs:
Ensure only essential logs (e.g., camera events, SMS sent) appear unless "Show Debug Logs" is checked.
Toggle debug mode to see detailed logs (e.g., face detection counts).

Troubleshooting

"Failed to capture frame" on Start:
Ensure no other application (e.g., Zoom, Skype) is using the camera.
Run the webcam test script above to confirm functionality.
In app.py, increase time.sleep(1) to time.sleep(2) in start_camera or adjust retry counts.

No Video Feed:
Check browser console (Right-click > Inspect > Console) for errors.
Access http://localhost:5000/video_feed directly to verify the stream.
Ensure logs show "Camera started" without immediate errors.

Twilio SMS Not Sending:
Verify credentials in app.py.
Test with:from twilio.rest import Client
client = Client("YOUR*ACCOUNT_SID", "YOUR_AUTH_TOKEN")
message = client.messages.create(body="Test", from*="YOUR_TWILIO_NUMBER", to="YOUR_RECIPIENT_NUMBER")
print(message.sid)

Check Twilio Console (https://console.twilio.com/) for errors or rate limits.

Dependency Installation Fails:
Run:pip install --force-reinstall flask flask-socketio opencv-contrib-python numpy twilio

Ensure the virtual environment is active and Python is in PATH.

Logs Too Frequent:
Ensure "Show Debug Logs" is unchecked.
Verify ui_visible=False for non-critical logs in app.py.

Additional Notes

Always activate the virtual environment before running the app or installing dependencies.
Update webcam drivers via Device Manager if camera issues persist.
For better recognition accuracy, add multiple face images per person (up to 5 recommended).

If issues persist, share UI logs or command prompt errors for further assistance.
