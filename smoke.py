"""Check the two output paths on synthetic CSI without training or data files."""
import torch
from models.onestep_video_swin_refiner import OneStepVideoSwinRefiner
from models.onestep_vit_refiner import OneStepViTRefiner
from benchmarks.complexity_analysis import ViTMainHeadOnly, VideoSwinMainHeadOnly


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    y = torch.randn(1, 8, 2, 32, 256)
    args = (torch.zeros_like(y), y, torch.full((1, 1), .5), torch.full((1, 1), 10.))
    for model, wrapper, size in [
        (OneStepViTRefiner(), ViTMainHeadOnly, 248452),
        (OneStepVideoSwinRefiner(), VideoSwinMainHeadOnly, 530852),
        (OneStepVideoSwinRefiner(window_size=(4, 4, 8)), VideoSwinMainHeadOnly, 825764),
    ]:
        model.eval()
        assert sum(p.numel() for p in model.parameters()) == size
        # Swin output projections start at zero. Exercise a nonzero path here.
        if isinstance(model, OneStepVideoSwinRefiner):
            torch.nn.init.normal_(model.full_head.net[-1].weight, std=.01)
        both = model(*args)
        one = wrapper(model, True).eval()(*args)
        assert one.shape == both['res_repa'].shape == y.shape
        assert torch.isfinite(one).all() and one.abs().max() > 0
        torch.testing.assert_close(one, both['res_full'])
        print(size, 'parameters, main head agrees with full forward')


if __name__ == '__main__':
    main()
