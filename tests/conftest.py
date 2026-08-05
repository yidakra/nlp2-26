"""Test scaffolding for the SFT training scripts.

The training scripts import heavy ML libraries (torch, trl, transformers, peft,
datasets, jieba, ...) at module load. None of that is needed to unit-test the
pure data-prep / tokenization / loss-masking helpers, so we register lightweight
stub modules in ``sys.modules`` *before* the scripts are imported. This keeps the
tests GPU-free and network-free.
"""

import sys
import types
from pathlib import Path

# Make ``scripts`` importable as a package-free module directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _make_module(name):
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod


class _FakeTensor(list):
    """Stand-in for torch.Tensor: behaves like the nested list it wraps."""


def _install_stubs():
    # --- torch -------------------------------------------------------------
    if "torch" not in sys.modules:
        torch = _make_module("torch")
        torch.long = "long"
        torch.bfloat16 = "bfloat16"

        def tensor(data, dtype=None):
            return _FakeTensor(data)

        torch.tensor = tensor
        # Backends/cuda attributes only touched inside main(); provide no-ops.
        torch.backends = types.SimpleNamespace(
            cuda=types.SimpleNamespace()
        )
        torch.cuda = types.SimpleNamespace()

    # --- datasets ----------------------------------------------------------
    if "datasets" not in sys.modules:
        datasets = _make_module("datasets")

        class _Dataset(list):
            @classmethod
            def from_list(cls, records):
                return cls(records)

            @classmethod
            def from_dict(cls, mapping):
                keys = list(mapping)
                n = len(mapping[keys[0]]) if keys else 0
                return cls([{k: mapping[k][i] for k in keys} for i in range(n)])

        datasets.Dataset = _Dataset
        datasets.load_from_disk = lambda *a, **k: _Dataset()

    # --- transformers ------------------------------------------------------
    if "transformers" not in sys.modules:
        transformers = _make_module("transformers")
        transformers.AutoTokenizer = object
        transformers.AutoModelForCausalLM = object

        class TrainerCallback:  # noqa: D401 - simple stub base class
            pass

        transformers.TrainerCallback = TrainerCallback

    # --- peft --------------------------------------------------------------
    if "peft" not in sys.modules:
        peft = _make_module("peft")
        peft.LoraConfig = object
        peft.PeftModel = object

    # --- trl ---------------------------------------------------------------
    if "trl" not in sys.modules:
        trl = _make_module("trl")
        trl.SFTTrainer = object
        trl.SFTConfig = object

    # --- jieba / pycccedict / tqdm / numpy (term_aware only) ---------------
    if "jieba" not in sys.modules:
        jieba = _make_module("jieba")
        jieba.lcut = lambda text: list(text)

    if "pycccedict" not in sys.modules:
        _make_module("pycccedict")
        cccedict_mod = _make_module("pycccedict.cccedict")

        class CcCedict:
            def get_entries(self):
                return []

        cccedict_mod.CcCedict = CcCedict

    if "tqdm" not in sys.modules:
        tqdm_mod = _make_module("tqdm")
        tqdm_mod.tqdm = lambda iterable=None, **k: iterable if iterable is not None else []

    if "numpy" not in sys.modules:
        numpy = _make_module("numpy")
        # Only referenced inside debug_chunks(), which the tests don't call.
        numpy.array = lambda x: list(x)


_install_stubs()
