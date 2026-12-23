"""Export the YOPO-Simple policy and its motion-primitive transforms to ONNX."""

import argparse
from pathlib import Path
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream', type=Path, help='Path to the upstream YOPO-Simple checkout')
    parser.add_argument('output', type=Path, help='Destination ONNX file')
    args = parser.parse_args()
    source = args.upstream.resolve() / 'YOPO'
    sys.path.insert(0, str(source))

    from config.config import cfg
    from policy.yopo_network import YopoNetwork

    class OfficeYopo(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.policy = YopoNetwork()
            weights = source / 'saved/YOPO_1/epoch50.pth'
            self.policy.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))

        def forward(self, depth, motion):
            transform = self.policy.state_transform
            motion = transform.prepare_input(motion)
            end_states, costs = self.policy(depth, motion)
            states = transform.pred_to_endstate(end_states)
            return states.reshape(1, 9, 15).transpose(1, 2), costs.reshape(1, 15)

    # Keep output velocities/accelerations in the training units. The Office
    # controller rescales them for its own speed and trajectory horizon.
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = OfficeYopo().to(device).eval()
    inputs = (torch.ones(1, 1, cfg['image_height'], cfg['image_width'], device=device),
              torch.zeros(1, 9, device=device))
    with torch.no_grad():
        torch.onnx.export(model, inputs, str(args.output), opset_version=17,
                          input_names=['depth', 'motion'], output_names=['end_states', 'costs'])


if __name__ == '__main__':
    main()
