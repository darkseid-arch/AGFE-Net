from .agfe_net import AGFENet

__all__ = ["AGFENet", "build_model"]


def build_model(cfg):
    return AGFENet(cfg)
