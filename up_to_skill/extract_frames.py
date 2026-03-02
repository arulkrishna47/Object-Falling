import cv2
import os

SEQUENCE_LENGTH = 16
IMAGE_SIZE = 224


def extract_frames(video_path, save_dir):
    cap = cv2.VideoCapture(video_path)
    frames = []
    clip_count = 0


    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))
        frames.append(frame)

        if len(frames) == SEQUENCE_LENGTH:
            clip_folder = os.path.join(save_dir, f"clip_{clip_count}")
            os.makedirs(clip_folder, exist_ok=True)

            for i, f in enumerate(frames):
                frame_path = os.path.join(clip_folder, f"frame_{i}.jpg")
                cv2.imwrite(frame_path, f)

            frames = []
            clip_count += 1

    cap.release()


def process_all_videos(input_root, output_root):
    for category in ["falling", "normal"]:
        input_dir = os.path.join(input_root, category)
        output_dir = os.path.join(output_root, category)

        os.makedirs(output_dir, exist_ok=True)

        for video in os.listdir(input_dir):
            video_path = os.path.join(input_dir, video)
            video_name = os.path.splitext(video)[0]
            save_dir = os.path.join(output_dir, video_name)

            extract_frames(video_path, save_dir)


if __name__ == "__main__":
    process_all_videos("raw_videos", "dataset/train")