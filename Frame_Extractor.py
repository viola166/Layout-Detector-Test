from io import BytesIO
import os
import cv2
from dotenv import load_dotenv
import psycopg2
from supabase import create_client, Client

load_dotenv()

class FrameExtractor:
    def __init__(self, lecture_name: str, video_id: int, video_path: str):
        self.lecture_name = lecture_name
        self.video_id = video_id
        self.video_path = video_path
        self.supabase_key = os.getenv('SUPABASE_KEY')
        self.supabase_url = os.getenv('SUPABASE_URL')
        self.supabase_bucket_name = os.getenv('SUPABASE_BUCKET_NAME')

        self.supabase: Client = create_client(self.supabase_url, self.supabase_key)

        self.cap = cv2.VideoCapture(self.video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)


    def get_frames(self, frame_indices):
        
        uploaded_frames = []

        for idx in frame_indices:
            
            if not self.cap.isOpened():
                print(f"Warning: Could not open video at frame {idx}")
            # Convert frame index to milliseconds using fps
            timestamp_ms = (idx / self.fps) * 1000
            self.cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_ms)
            success, frame = self.cap.read()

            if success:

                success, buffer = cv2.imencode('.png', frame)
                if not success:
                    print(f"Warning: Could not encode frame {idx} to PNG")
                    continue
                png_bytes = buffer.tobytes()

                # Construct the remote path inside the bucket, e.g., "video_name/idx.png"
                remote_path = f"{self.lecture_name}/{self.video_id}/frames/{idx}.png"
                remote_path_corrected = remote_path.replace(" ", "%20")

                full_url = f"{self.supabase_url}/storage/v1/object/public/{self.supabase_bucket_name}/{remote_path_corrected}"

                # Upload to Supabase Storage
                response = self.supabase.storage.from_(self.supabase_bucket_name).upload(remote_path_corrected, png_bytes, file_options={"content-type": "image/png",})

                height, width = frame.shape[:2]

                uploaded_frames.append(
                    {
                        "frame_index": idx, 
                        "path": full_url, 
                        "height": height, 
                        "width": width
                    })

            else:
                print(f"Warning: Failed to read frame at index {idx} (timestamp: {timestamp_ms} ms)")

        self.cap.release()

        return uploaded_frames
