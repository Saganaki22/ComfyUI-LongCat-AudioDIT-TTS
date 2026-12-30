"""LongCat AudioDiT custom nodes for ComfyUI."""

from .nodes.loader import _register_folder
from .nodes.multi_speaker_node import LongCatMultiSpeakerTTS
from .nodes.tts_node import LongCatTTS
from .nodes.voice_clone_node import LongCatVoiceCloneTTS
from .nodes.v2_loader import register_folder
from .nodes.v2_nodes import LongCatAudioDiT2Loader, LongCatAudioDiT2MultiSpeaker, LongCatAudioDiT2TTS

__version__ = "0.2.2"

_register_folder()
register_folder()

NODE_CLASS_MAPPINGS = {
    "LongCatTTS": LongCatTTS,
    "LongCatVoiceCloneTTS": LongCatVoiceCloneTTS,
    "LongCatMultiSpeakerTTS": LongCatMultiSpeakerTTS,
    "LongCatAudioDiT2Loader": LongCatAudioDiT2Loader,
    "LongCatAudioDiT2TTS": LongCatAudioDiT2TTS,
    "LongCatAudioDiT2MultiSpeaker": LongCatAudioDiT2MultiSpeaker,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LongCatTTS": "LongCat AudioDiT TTS",
    "LongCatVoiceCloneTTS": "LongCat AudioDiT Voice Clone TTS",
    "LongCatMultiSpeakerTTS": "LongCat AudioDiT Multi-Speaker TTS",
    "LongCatAudioDiT2Loader": "LongCat AudioDiT2 Load Model",
    "LongCatAudioDiT2TTS": "LongCat AudioDiT2 TTS & Voice Clone",
    "LongCatAudioDiT2MultiSpeaker": "LongCat AudioDiT2 Multi-Speaker TTS",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "__version__"]
