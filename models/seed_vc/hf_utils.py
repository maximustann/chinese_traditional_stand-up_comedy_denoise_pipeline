import os
from pathlib import Path
from huggingface_hub import hf_hub_download


def load_custom_model_from_hf(repo_id, model_filename="pytorch_model.bin", config_filename=None, cache_dir=None):
    if cache_dir is None:
        cache_dir = os.environ.get("SEED_VC_CACHE_DIR", "./checkpoints")
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    def _get(fname):
        try:
            return hf_hub_download(repo_id=repo_id, filename=fname, cache_dir=str(cache_dir), local_files_only=True)
        except Exception:
            return hf_hub_download(repo_id=repo_id, filename=fname, cache_dir=str(cache_dir))

    model_path = _get(model_filename)
    if config_filename is None:
        return model_path
    config_path = _get(config_filename)
    return model_path, config_path
