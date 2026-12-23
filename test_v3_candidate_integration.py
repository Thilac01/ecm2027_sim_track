"""CPU-only V3 integration smoke test. No simulator or physical actuation."""
from pathlib import Path
import json
import numpy as np
import torch

from v3_candidate_policy import MyV3Policy

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / 'models' / 'full_episode_lstm_v3.pt'
REPORT = ROOT / 'evaluation' / 'v3_candidate_smoke_test.json'


def assert_actions(actions, environments):
    assert actions.shape == (environments, 19), actions.shape
    assert actions.dtype == np.float32, actions.dtype
    assert np.isfinite(actions).all(), 'Non-finite action'
    for idx in (3, 10):
        norms = np.linalg.norm(actions[:, idx:idx + 4], axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4), norms
    assert np.isin(actions[:, 14:16], (-1.0, 1.0)).all()


def main():
    print('===== ECM 2027 V3 CANDIDATE CPU SMOKE TEST =====')
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f'Missing checkpoint: {CHECKPOINT}')
    torch.set_num_threads(4)
    policy = MyV3Policy({'checkpoint': str(CHECKPOINT), 'instruction': 'Service the chamber'})
    print('Loaded checkpoint:', policy.checkpoint)

    # Two synthetic cameras (mock observations, NOT genuine simulator frames).
    h, w = 480, 640
    y = np.arange(h, dtype=np.uint8)[:, None]
    x = np.arange(w, dtype=np.uint8)[None, :]
    img1 = np.empty((h, w, 3), dtype=np.uint8)
    img1[..., 0] = x
    img1[..., 1] = y
    img1[..., 2] = 90
    img2 = img1.copy()
    img2[..., 2] = 175
    images = np.stack([img1, img2])
    nested = {'policy': {'first_person_camera_rgb': images}, 'embodiment_general_obs': {}}

    first = None
    held_same = True
    for step in range(30):
        policy.set_simulator_observations(nested)
        result = policy.get_action()
        assert_actions(result, 2)
        if step == 0:
            first = result.copy()
        elif step % 10 != 0:
            # Inputs are constant; this additionally checks the scheduler holds
            # commands between 5-Hz inference steps.
            held_same = held_same and np.array_equal(result, previous)
        previous = result.copy()

    assert held_same, 'Scheduler did not retain the previous command'
    assert policy.scheduler.inference_counts == [3, 3], policy.scheduler.inference_counts
    print('PASS: 2 environments x 30 control ticks')
    print('PASS: Inference counts', policy.scheduler.inference_counts)
    print('PASS: 19D, finite, quaternion, gripper and hold checks')

    policy.reset_environment(0)
    policy.set_simulator_observations(nested)
    after_reset = policy.get_action()
    assert_actions(after_reset, 2)
    delta = float(np.max(np.abs(after_reset[0] - first[0])))
    assert delta <= 1e-5, f'Reset mismatch: {delta}'
    print('PASS: Environment-0 reset reproduces initial output; max delta:', delta)

    try:
        policy.eval(None, None, {}, None)
    except RuntimeError as exc:
        assert 'OFFLINE ONLY' in str(exc)
        print('PASS: Live simulator execution blocked')
    else:
        raise AssertionError('Live execution guard missing')

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        'checkpoint': str(CHECKPOINT),
        'environments': 2,
        'control_ticks_per_environment': 30,
        'inference_counts_before_reset': [3, 3],
        'first_action_reset_max_delta': delta,
        'offline_contract_passed': True,
        'simulator_execution_enabled': False,
        'physical_safety_verified': False,
        'task_completion_verified': False
    }, indent=2), encoding='utf-8')
    print('Saved:', REPORT)
    print('NO SIMULATOR OR ROBOT ACTIONS EXECUTED')


if __name__ == '__main__':
    main()
