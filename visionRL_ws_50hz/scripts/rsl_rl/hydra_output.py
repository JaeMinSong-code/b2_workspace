"""Keep Hydra execution records beside the model used by a script."""

from datetime import datetime
from pathlib import Path
import sys

from omegaconf import OmegaConf


class ModelHydraOutput:
    """Resolve the model before Hydra creates its output directory.

    The resolver receives the composed agent config, so Hydra's checkpoint
    selection overrides also apply. Cache the result to load the exact model
    whose directory was selected for logging.
    """

    def __init__(self, job_name, resolve_model):
        self._resolve_model = resolve_model
        self._model_path = None
        self._job_name = job_name
        self._timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        resolver_name = f"{job_name}_model_output"

        def output_dir(*, _root_):
            model = self.model_path(_root_.agent)
            return str(model.parent / "hydra" / f"{self._job_name}_{self._timestamp}")

        OmegaConf.register_new_resolver(resolver_name, output_dir, replace=True)
        # Explicit Hydra CLI overrides remain available to the caller.
        defaults = {
            "hydra.run.dir": f"${{{resolver_name}:}}",
            "hydra.job.chdir": "False",
        }
        for key, value in defaults.items():
            if not any(arg.split("=", 1)[0].lstrip("+") == key for arg in sys.argv[1:]):
                sys.argv.append(f"{key}={value}")

    def model_path(self, agent_cfg):
        if self._model_path is None:
            path = Path(self._resolve_model(agent_cfg)).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Model file not found: {path}")
            self._model_path = path
        return self._model_path
