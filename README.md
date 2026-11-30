# dl-labs

A Docker-based, reproducible Deep Learning training environment
with PyTorch, CUDA support, hands-on Jupyter notebooks,
and real-world logistics and supply chain use cases.

## Local Environment Setup

### Requirements

| Component | Requirement |
|---|---|
| Python | 3.11 (pinned in `.python-version`, managed by uv; system Python is not used) |
| uv | Recent release (validated with uv 0.11.7) |
| Platforms | Windows x86-64, Linux x86-64 |
| GPU (optional) | NVIDIA GPU with a driver supporting CUDA 12.6+ (Windows ≥ 560, Linux ≥ 560 recommended) |

If Python 3.11 is not available, uv installs an isolated copy:

```bash
uv python install 3.11
```

### Install

Dependencies are defined in `pyproject.toml` and locked in `uv.lock`.
PyTorch is provided through two **mutually exclusive** accelerator extras.
Select exactly one:

```bash
# CPU-only PyTorch (any machine)
uv sync --locked --extra cpu

# CUDA 12.6 PyTorch (NVIDIA GPU)
uv sync --locked --extra cuda
```

> Plain `uv sync` does **not** select an accelerator and installs no PyTorch build.
> Requesting both extras (`--extra cpu --extra cuda`) is rejected by uv.

The `dev` dependency group (pytest) is installed by default.

| Profile | PyTorch build | Package index |
|---|---|---|
| `cpu` | `torch 2.14.1+cpu` | `https://download.pytorch.org/whl/cpu` |
| `cuda` | `torch 2.14.1+cu126` | `https://download.pytorch.org/whl/cu126` |

All other packages resolve from PyPI. The PyTorch indexes are `explicit` and used only for `torch`.

### Switching Profiles

Re-run `uv sync` with the other extra. uv replaces the PyTorch build in `.venv` in place:

```bash
uv sync --locked --extra cuda   # switch to GPU
uv sync --locked --extra cpu    # switch to CPU
```

### Dependency Locking

```bash
uv lock            # re-resolve after editing pyproject.toml
uv lock --check    # verify uv.lock is up to date
```

Do not install packages with `pip install`; add them to `pyproject.toml` and re-lock.

### Verification

`uv run` syncs the environment before running. Without an accelerator extra it does not
install any PyTorch build (on a fresh clone `import torch` fails), so state the profile
explicitly. Note that the extra also *switches* the environment: running
`uv run --extra cpu` in a CUDA environment replaces the CUDA build with the CPU build.

```bash
# CPU profile
uv run --locked --extra cpu python -c "import torch; print(torch.__version__)"

# CUDA profile
uv run --locked --extra cuda python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

If the environment was already synchronized with `uv sync --locked --extra <profile>`,
`uv run --no-sync` runs against it as-is without touching installed packages:

```bash
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### CPU Fallback

Code selects the device at runtime:

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

With the `cpu` profile, or with the `cuda` profile on a machine without a usable
NVIDIA GPU/driver, `torch.cuda.is_available()` returns `False` and computation runs on CPU.

### Known Limitations

- The `nvidia-smi` "CUDA Version" is the maximum runtime the driver supports, not the
  installed toolkit. PyTorch ships its own CUDA runtime; no CUDA Toolkit install is needed.
- PyTorch 2.15 is published only for CUDA 13.2 (requires an R580+ driver), so the project
  stays on PyTorch 2.14.x with CUDA 12.6 for broad driver compatibility.
- The lockfile targets Windows x86-64 and Linux x86-64 only; macOS and ARM are not supported.
- The `cuda` profile is a large download (several GB) on Linux, where CUDA libraries are
  installed as separate `nvidia-*` wheels.

## Docker Environment Setup

The Docker environment provides the same locked dependencies as the local setup inside a
Linux container, in two profiles built from a single `Dockerfile` and the same `uv.lock`:

| Compose profile | Service | Image | PyTorch build | GPU |
|---|---|---|---|---|
| `cpu` | `dl-lab-cpu` | `dl-labs:cpu` | `2.14.1+cpu` | No |
| `cuda` | `dl-lab-cuda` | `dl-labs:cuda` | `2.14.1+cu126` | NVIDIA, passed through at runtime |

### Requirements

- **Docker Desktop** (Windows) with the **WSL2 backend** and **Linux containers**, or Docker Engine (Linux).
- **Docker Compose v2** (`docker compose`, validated with v5.6.1).
- **CUDA profile only:**
  - NVIDIA GPU with a driver supporting CUDA 12.6+ installed on the **host**.
    Do not install a Linux NVIDIA driver inside WSL2; the Windows driver is shared with WSL2.
  - Windows: Docker Desktop GPU support (WSL2 backend) provides the NVIDIA runtime.
  - Linux: NVIDIA Container Toolkit installed and configured for Docker.
  - No CUDA Toolkit is required on the host or in the image; the CUDA runtime libraries
    come with the locked PyTorch wheels.

Check GPU passthrough on the host before using the CUDA profile:

```powershell
docker run --rm --gpus all python:3.11.15-slim-trixie nvidia-smi
```

### Build and Start

```powershell
# CPU profile
docker compose --profile cpu up --build -d

# CUDA profile
docker compose --profile cuda up --build -d
```

Images can also be built without starting a container:

```powershell
docker compose --profile cpu build dl-lab-cpu
docker compose --profile cuda build dl-lab-cuda
```

The CUDA image is built without GPU access; the GPU is only attached when the container starts.
`docker compose up` without `--profile` starts nothing, because both services are profile-gated.

### Access JupyterLab

JupyterLab listens on `127.0.0.1:8888` (localhost only) and requires a token.
A new random token is generated at every container start; read it from the logs:

```powershell
docker compose logs dl-lab-cpu
docker compose logs dl-lab-cuda
```

Open the printed `http://127.0.0.1:8888/lab?token=...` URL. Do not share or commit the token.

### Stop

```powershell
docker compose --profile cpu down
docker compose --profile cuda down
```

### Switching Profiles

Both services publish host port `8888`, and Compose profiles do not exclude each other.
**Stop the running profile before starting the other one**; running both at the same time
fails with a port conflict and is not a supported setup.

```powershell
docker compose --profile cpu down
docker compose --profile cuda up -d
```

### GPU Verification

```powershell
docker compose exec dl-lab-cuda python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
docker compose exec dl-lab-cuda nvidia-smi
```

`torch.cuda.is_available()` must return `True` in the `dl-lab-cuda` container. If it returns
`False`, the container fell back to CPU; that is not a working GPU setup.

### Bind Mounts

Only the working directories are mounted into `/app`, so changes persist on the host and
survive container removal and image rebuilds:

| Host | Container |
|---|---|
| `./labs` | `/app/labs` |
| `./data` | `/app/data` |
| `./config` | `/app/config` |
| `./src` | `/app/src` |
| `./doc` | `/app/doc` |

The Python environment lives in `/opt/venv` inside the image. The host `.venv`, `.git` and
any `.env` files are never mounted or copied into the image.

### Dependency Reproducibility

- The image runs `uv sync --locked --extra <cpu|cuda>`: the build fails if `uv.lock` is out
  of date and never modifies it.
- Base image (`python:3.11.15-slim-trixie`) and uv (`0.11.7`) are pinned by tag and digest.
- Dependencies are installed at build time only; containers never install packages at startup.
- `ACCELERATOR` accepts only `cpu` or `cuda`; any other value fails the build.
- To change dependencies, edit `pyproject.toml`, run `uv lock`, and rebuild the images.

### Runtime Details

- Containers run as the unprivileged user `labuser` (UID 1000). `/opt/venv` is read-only for
  this user; install packages through `pyproject.toml`, not inside a running container.
- `shm_size` is `1gb` for PyTorch `DataLoader` workers (Docker's default is 64 MB).
- `init: true` runs a minimal init process for signal handling and child process cleanup.
- No restart policy is set: containers do not start automatically with Docker Desktop.

### Known Limitations

- The CUDA image is several GB larger than the CPU image because of the CUDA runtime wheels.
- On Windows, bind-mounted files from the Windows filesystem are slower than files inside WSL2.
- Docker Desktop limits container memory to its WSL2 VM allocation (by default about half of host RAM).
- Docker Desktop GPU support on Windows requires the WSL2 backend; Hyper-V backend is not supported.

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `failed to connect to the docker API` | Docker Desktop is not running. Start it and retry. |
| `Bind for 127.0.0.1:8888 failed: port is already allocated` | Another profile or application uses port 8888. Stop it first. |
| `could not select device driver "nvidia"` | GPU support is unavailable in Docker. Check the host driver and Docker GPU support. |
| `torch.cuda.is_available()` is `False` in `dl-lab-cuda` | GPU not passed through. Run the `nvidia-smi` check above. |
| Browser asks for a password or token | Use the tokenized URL from `docker compose logs`. |
| `DataLoader` worker crashes with shared memory errors | Lower `num_workers` or batch size. |