"""LongCat search paths from ComfyUI's registered extra_model_paths.yaml entries."""

from pathlib import Path

# Custom folders are not included in ComfyUI's example YAML. A standard model
# path such as D:/models/checkpoints may still have a sibling D:/models/audiodit2.
_MODEL_FOLDERS = (
    "checkpoints", "configs", "loras", "vae", "clip", "text_encoders",
    "diffusion_models", "unet", "clip_vision", "style_models", "embeddings",
    "diffusers", "vae_approx", "controlnet", "gligen", "upscale_models",
    "latent_upscale_models", "hypernetworks", "photomaker", "classifiers",
    "model_patches", "audio_encoders", "background_removal", "frame_interpolation",
    "geometry_estimation", "optical_flow", "detection", "audiodit", "audiodit2",
)


def model_roots(category, fallback):
    """Keep registered order, then search existing sibling folders for reads only.

    The first entry is always a registered location or the local default, so a
    download never creates an inferred folder on another drive.
    """
    try:
        import folder_paths
    except ImportError:
        return [fallback]
    try:
        registered = folder_paths.get_folder_paths(category)
    except KeyError:
        registered = []
    roots = dict.fromkeys([*(Path(p) for p in registered), fallback])
    registry = getattr(folder_paths, "folder_names_and_paths", {})
    parents = dict.fromkeys(
        Path(path).parent
        for key in _MODEL_FOLDERS
        for path in registry.get(key, ([], set()))[0]
    )
    for parent in parents:
        sibling = parent / category
        if sibling in roots:
            continue
        try:
            if sibling.is_dir():
                roots[sibling] = None
        except OSError:
            # Removable and network drives can disappear between executions.
            continue
    return list(roots)
