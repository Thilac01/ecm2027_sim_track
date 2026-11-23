"""Create a local V3 evaluation YAML based on the existing repository template.

The YAML is for configuration inspection, NOT automatic simulator execution.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / 'configs' / 'evaluation' / 'chamber_policy_template.yml'
OUTPUT = ROOT / 'configs' / 'evaluation' / 'chamber_policy_v3_candidate.yml'
MODEL = ROOT / 'models' / 'full_episode_lstm_v3.pt'


def main():
    if not TEMPLATE.is_file() or not MODEL.is_file():
        raise FileNotFoundError('Missing config template or V3 checkpoint')
    source = TEMPLATE.read_text(encoding='utf-8')
    lines = source.splitlines()
    seen = {'policy_name': 0, 'checkpoint': 0}
    updated = []
    for line in lines:
        if line.startswith('policy_name:'):
            updated.append('policy_name: v3_candidate_policy:MyV3Policy')
            seen['policy_name'] += 1
        elif line.startswith('checkpoint:'):
            updated.append('checkpoint: ' + MODEL.resolve().as_posix())
            seen['checkpoint'] += 1
        else:
            updated.append(line)
    if seen != {'policy_name': 1, 'checkpoint': 1}:
        raise ValueError(f'Unexpected template structure: {seen}')
    OUTPUT.write_text('\n'.join(updated) + '\n', encoding='utf-8')
    print('Created:', OUTPUT)
    print('NOTE: Existing simulator eval remains blocked by MyV3Policy.eval().')
    print('NOTE: This local Windows checkpoint path must be regenerated on Linux.')


if __name__ == '__main__':
    main()
