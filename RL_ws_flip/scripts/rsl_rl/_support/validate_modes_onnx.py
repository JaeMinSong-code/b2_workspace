"""Standalone NumPy/ONNX Runtime parity check, also shipped with each bundle."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def validate(bundle):
    bundle = Path(bundle)
    data = np.load(bundle / 'validation/parity_cases.npz')
    session = ort.InferenceSession(str(bundle / 'policy.onnx'), providers=['CPUExecutionProvider'])
    if session.get_inputs()[0].name != 'observations' or session.get_outputs()[0].name != 'actions':
        raise ValueError('Unexpected ONNX input/output names')
    expected, obs = data['actions'], data['observations']
    if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1:
        raise ValueError('Expected a single-input/single-output actor')
    if session.get_inputs()[0].shape[1] != obs.shape[1] or session.get_inputs()[0].type != 'tensor(float)':
        raise ValueError('ONNX input width/dtype does not match validation observations')
    report = {'runtime': ort.__version__, 'provider': 'CPUExecutionProvider',
              'input_dim': obs.shape[1], 'output_dim': expected.shape[1], 'batches': {}}
    for size in (1, 4, len(obs)):
        actual = session.run(['actions'], {'observations': obs[:size]})[0]
        np.testing.assert_allclose(actual, expected[:size], atol=2e-5, rtol=2e-5)
        report['batches'][str(size)] = {'max_abs_error': float(np.max(np.abs(actual - expected[:size])))}
    report['status'] = 'passed'
    (bundle / 'validation/onnx_runtime.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    validate(parser.parse_args().bundle)
