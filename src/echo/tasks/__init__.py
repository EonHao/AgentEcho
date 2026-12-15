from .hiddenbench import FOLDS, load_tasks
from .schema import Setup, Task, Unit, make_setup

DATASETS = ("hiddenbench", "bcp")


def load_dataset(name: str = "hiddenbench") -> list[Task]:
    """Tasks of an experiment's `dataset`: HiddenBench (default) or BC-HP, the hidden-profile version of
    BrowseComp-Plus (tasks/browsecomp.py; built by scripts/data/build_bcp.py)."""
    if name == "hiddenbench":
        return load_tasks()
    if name == "bcp":
        from .browsecomp import load_tasks as load_bcp
        return load_bcp()
    raise ValueError(f"unknown dataset {name!r}; expected one of {DATASETS}")
