"""Training datasets and the ESD-Contact archive format."""

__HIGH_QUALITY_DATASETS__ = ['C3VD', 'C3VDv2', 'SimCol', 'EndoSynth', 'Hamlyn', 'ESDContact']

__IMAGE_DATASETS__ = ['EndoSynth']

# Exclude datasets whose camera orientation is unavailable or invalid.
__NO_CAMERA_LOSS_DATASETS__ = ['PolypVirtual']

__3D_DATASETS__ = ['C3VD', 'C3VDv2', 'EndoSynth', 'SCARED', 'SimCol', 'PolypVirtual', 'StereoMIS', 'Hamlyn', 'ESDContact', 'KidneyDepth']
__SEG_DATASETS__ = ['Endovis18', 'ESDSEG', 'EndoSynth', 'ESDContact']
__CONTACT_DATASETS__ = ['ESDContact']
