"""OpenMC Python API if it is installed, otherwise a placeholder that fails with a clear message when used.

Some analysis scripts import constants or samplers from modules that also build OpenMC models. With this import they run
in the light analysis environment (environment-analysis.yml), which has no OpenMC.
"""
try:
    import openmc
    import openmc.data
    import openmc.mgxs as mgxs
except ImportError:
    class _Missing:
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            raise ImportError("this step needs OpenMC, which is not installed in this environment (see REPRODUCE.md)")

    openmc = mgxs = _Missing()
