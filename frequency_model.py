from jepa import JEPA
from frequency_filter import filter_imagenet_normalized, validate


class FrequencyJEPA(JEPA):
    def __init__(self, frequency_mode="all", cutoff_ratio=0.25, frequency_gain=1.0, **kwargs):
        super().__init__(**kwargs)
        validate(frequency_mode, cutoff_ratio, frequency_gain)
        self.frequency_mode = frequency_mode
        self.cutoff_ratio = float(cutoff_ratio)
        self.frequency_gain = float(frequency_gain)

    def encode(self, info):
        copied = dict(info)
        copied["pixels"] = filter_imagenet_normalized(
            info["pixels"], self.frequency_mode, self.cutoff_ratio, self.frequency_gain
        )
        return super().encode(copied)
