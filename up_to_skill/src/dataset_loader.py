import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class FallDataset(Dataset):
    def __init__(self, root_dir, frames_per_clip=8):
        self.samples = []
        self.frames_per_clip = frames_per_clip
        self.class_to_idx = {}

        idx = 0
        for class_name in sorted(os.listdir(root_dir)):
            class_path = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_path):
                continue

            self.class_to_idx[class_name] = idx
            idx += 1

            for video_name in os.listdir(class_path):
                video_path = os.path.join(class_path, video_name)
                if not os.path.isdir(video_path):
                    continue

                for clip_name in os.listdir(video_path):
                    clip_path = os.path.join(video_path, clip_name)
                    if not os.path.isdir(clip_path):
                        continue

                    frame_paths = sorted([
                        os.path.join(clip_path, f)
                        for f in os.listdir(clip_path)
                        if f.lower().endswith(".jpg")
                        and os.path.isfile(os.path.join(clip_path, f))
                    ])

                    if len(frame_paths) >= frames_per_clip:
                        self.samples.append((frame_paths, self.class_to_idx[class_name]))

        print("Classes:", self.class_to_idx)
        print("Loaded clips:", len(self.samples))

        self.transform = transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        frame_paths, label = self.samples[index]
        frames = []

        for i in range(self.frames_per_clip):
            img_path = frame_paths[i]
            try:
                img = Image.open(img_path).convert("RGB")
                img = self.transform(img)
                frames.append(img)
            except Exception as e:
                print("Skipping frame:", img_path, e)
                return None, None

        clip = torch.stack(frames)  # (T, C, H, W)
        return clip, torch.tensor(label, dtype=torch.long)