"""The compose stack is trusted-local: no published port listens beyond loopback."""

from __future__ import annotations

import tomllib
from pathlib import Path

import yaml

COMPOSE = Path(__file__).resolve().parents[2] / "docker-compose.yml"


def test_every_published_port_binds_the_loopback_interface_only() -> None:
    services = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]
    published = {
        name: [str(port) for port in service.get("ports", [])] for name, service in services.items()
    }

    assert any(published.values()), "the stack publishes no port; update this test"
    for name, ports in published.items():
        for port in ports:
            assert port.startswith("127.0.0.1:"), f"{name} publishes {port} on every interface"


DOCKERFILE = COMPOSE.parent / "Dockerfile"


def _image_env() -> dict[str, str]:
    """The ENV the Dockerfile sets, joined across its continuation lines."""
    text = DOCKERFILE.read_text(encoding="utf-8").replace("\\\n", " ")
    env: dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("ENV "):
            env.update(pair.split("=", 1) for pair in line[4:].split() if "=" in pair)
    return env


def test_the_model_cache_survives_a_rebuilt_container() -> None:
    """A container rebuild used to start with an empty Hugging Face cache and
    download the local models again: HF_HOME must sit on a mounted volume."""
    hf_home = _image_env().get("HF_HOME")
    assert hf_home, "the image sets no HF_HOME, so the model cache is in the container"
    services = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]
    built_here = {
        name: s for name, s in services.items() if s.get("build", {}).get("context") == "."
    }
    assert set(built_here) == {"api", "worker"}
    for name, service in built_here.items():
        targets = [str(volume).split(":")[1] for volume in service.get("volumes", [])]
        assert any(Path(hf_home).is_relative_to(target) for target in targets), (name, targets)


def test_the_worker_can_be_told_it_may_send_run_content() -> None:
    worker = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]["worker"]
    assert worker["environment"]["RAG_CRUCIBLE_ASSUME_YES"] == "${RAG_CRUCIBLE_ASSUME_YES:-}"


def test_the_image_copies_every_file_the_wheel_force_includes() -> None:
    """The image installs the project from the files it copied, so a file the
    wheel force-includes from outside the package and the image never copied
    fails the build there (the init --target template once did)."""
    pyproject = tomllib.loads((COMPOSE.parent / "pyproject.toml").read_text(encoding="utf-8"))
    forced = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    copied = [
        source.rstrip("/")
        for line in DOCKERFILE.read_text(encoding="utf-8").splitlines()
        if line.startswith("COPY ") and "--from=" not in line
        for source in line.split()[1:-1]
    ]

    assert forced, "the wheel force-includes nothing; update this test"
    for path in forced:
        assert any(path == c or path.startswith(c + "/") for c in copied), (
            f"the Dockerfile does not copy {path}, which the wheel force-includes"
        )
