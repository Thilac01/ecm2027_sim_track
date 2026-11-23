"""Offline-only ECM 2027 V3 candidate.

Uses the existing MyPolicy implementation and deliberately retains its
simulator-execution lock. This file does NOT establish physical safety.
"""
from pathlib import Path

import torch
from my_chamber_policy import MyPolicy

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / 'models' / 'full_episode_lstm_v3.pt'


class MyV3Policy(MyPolicy):
    """V3 checkpoint-selecting candidate; not approved for live rollout."""

    def get_model(self, usr_args):
        if not isinstance(usr_args, dict):
            raise TypeError('Policy arguments must be a dictionary')
        args = dict(usr_args)
        checkpoint_path = Path(args.get('checkpoint') or DEFAULT_CHECKPOINT).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f'V3 checkpoint not found: {checkpoint_path}')
        checkpoint = torch.load(str(checkpoint_path), map_location='cpu', weights_only=True)
        if checkpoint.get('training_objective') != 'full_episode_v3':
            raise ValueError('Expected a full_episode_v3 checkpoint')
        if checkpoint.get('gripper_encoding') != 'positive_open_negative_close':
            raise ValueError('Unexpected gripper encoding')
        if int(checkpoint.get('sequence_length', -1)) != 4:
            raise ValueError('Expected four-frame visual history')
        for key in ('action_mean', 'action_std'):
            if torch.as_tensor(checkpoint[key]).numel() != 20:
                raise ValueError(f'{key} must contain 20 elements')
        args['checkpoint'] = str(checkpoint_path)
        return super().get_model(args)

    def eval(self, task_env, observation, usr_args, video_writer):
        raise RuntimeError(
            'V3 candidate is OFFLINE ONLY. Simulator execution is blocked until '
            'robot-root target conventions, initialization, workspace and collision '
            'constraints have been verified on the actual GPU simulator.'
        )
