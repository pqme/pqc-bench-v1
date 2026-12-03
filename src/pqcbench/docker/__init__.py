"""Docker-based isolated build/test harness: build/cache an `Environment`'s image, prepare
an instance (checkout + patch + build, network enabled), and run its test command in a
fresh, network-disabled container. See `runner.py` for the two-phase design."""
