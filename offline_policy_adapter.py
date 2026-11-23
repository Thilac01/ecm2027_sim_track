
from collections import deque

import cv2
import numpy as np
import torch
from torch import nn


class CNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2),
            nn.ReLU(),

            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten()
        )

        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )

        self.head = nn.Linear(64, 20)

    def forward(self, x):
        batch, seq, c, h, w = x.shape

        x = x.reshape(batch * seq, c, h, w)

        features = self.cnn(x)

        features = features.reshape(batch, seq, -1)

        output, _ = self.lstm(features)

        return self.head(output[:, -1, :])


class RobotPolicy:
    def __init__(self, checkpoint_path):
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        self.model = CNNLSTM()

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.mean = (
            checkpoint["action_mean"]
            .cpu().numpy()
        )

        self.std = (
            checkpoint["action_std"]
            .cpu().numpy()
        )

        self.seq_len = int(
            checkpoint["sequence_length"]
        )

        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.seq_len)
        self.previous_quats = [None, None]

    def preprocess(self, image):
        image = np.asarray(image)

        if image.dtype != np.uint8:
            raise ValueError("Image must be uint8")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected RGB image with 3 channels")

        image = cv2.resize(
            image,
            (160, 120),
            interpolation=cv2.INTER_AREA
        )

        image = image.astype(np.float32) / 255.0

        image = np.transpose(
            image,
            (2, 0, 1)
        ).copy()

        return image

    def predict(self, rgb_image):
        frame = self.preprocess(rgb_image)

        self.history.append(frame)

        while len(self.history) < self.seq_len:
            self.history.appendleft(frame.copy())

        sequence = np.stack(
            list(self.history),
            axis=0
        )

        x = torch.from_numpy(sequence[None])

        with torch.no_grad():
            normalized_prediction = (
                self.model(x).cpu().numpy()[0]
            )

        action20 = (
            normalized_prediction * self.std
            + self.mean
        )

        # Convert gripper logits to binary commands.
        action20[14:16] = np.where(
            normalized_prediction[14:16] >= 0,
            1.0,
            -1.0
        )

        # Normalize arm orientation quaternions.
        for arm, start in enumerate([3, 10]):
            q = action20[
                start:start + 4
            ].astype(np.float64)

            norm = np.linalg.norm(q)

            if not np.isfinite(norm) or norm < 1e-8:
                raise ValueError(
                    "Invalid predicted quaternion"
                )

            q /= norm

            previous = self.previous_quats[arm]

            if previous is not None:
                if np.dot(q, previous) < 0:
                    q = -q

            action20[start:start + 4] = q

            self.previous_quats[arm] = q.copy()

        # Legacy 20D -> native 19D conversion.
        action19 = np.zeros(
            19,
            dtype=np.float32
        )

        action19[:16] = action20[:16]

        w1, w2, w3, w4 = action20[16:20]

        action19[16] = (
            w1 + w2 + w3 + w4
        ) / 4

        action19[17] = (
            -w1 + w2 + w3 - w4
        ) / 4

        action19[18] = (
            -w1 + w2 - w3 + w4
        ) / 4

        if not np.isfinite(action19).all():
            raise ValueError(
                "Non-finite robot action"
            )

        return action19


if __name__ == "__main__":
    torch.set_num_threads(4)

    policy = RobotPolicy(
        "models/robotics_aware_lstm.pt"
    )

    print("RobotPolicy loaded successfully")
    print("Sequence length:", policy.seq_len)
