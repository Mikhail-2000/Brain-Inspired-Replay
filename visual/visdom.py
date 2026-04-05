from collections import defaultdict
from pathlib import Path
import csv
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import make_grid


_WINDOW_CACHE = {}
_SCALAR_HISTORY = defaultdict(list)
_BASE_DIR = Path("./store/plots/live")


def _slugify(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._") or "plot"


def _window_path(env, win, suffix):
    env_dir = _BASE_DIR / _slugify(env)
    env_dir.mkdir(parents=True, exist_ok=True)
    return env_dir / "{}{}".format(_slugify(win), suffix)


def _save_figure(fig, env, win):
    fig.tight_layout()
    fig.savefig(_window_path(env, win, ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def visualize_images(tensor, title, win=None, env="main", w=400, h=400, nrow=8):
    """Render an image grid to a PNG file instead of a visdom window."""

    del w, h
    win = title if win is None else win
    image_tensor = tensor.detach().cpu()
    image_grid = make_grid(image_tensor, nrow=nrow, pad_value=1)
    image_np = np.transpose(image_grid.numpy(), (1, 2, 0))

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.imshow(image_np.squeeze(), cmap="gray" if image_np.shape[-1] == 1 else None)
    ax.set_title(title)
    ax.axis("off")
    _WINDOW_CACHE[win] = str(_window_path(env, win, ".png"))
    _save_figure(fig, env, win)


def scatter_plot(X, title, colors=None, env="main", win=None, w=400, h=400):
    """Render a scatter plot to a PNG file instead of a visdom window."""

    del w, h
    win = title if win is None else win
    points = _to_numpy(X)
    color_values = None if colors is None else _to_numpy(colors)

    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    ax.scatter(points[:, 0], points[:, 1], c=color_values, s=20, alpha=0.7, cmap="tab10")
    ax.set_title(title)
    _WINDOW_CACHE[win] = str(_window_path(env, win, ".png"))
    _save_figure(fig, env, win)


def visualize_hist(X, title, win=None, env="main", w=400, h=400):
    """Render a histogram to a PNG file instead of a visdom window."""

    del w, h
    win = title if win is None else win
    values = _to_numpy(X).reshape(-1)

    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    ax.hist(values, bins=30)
    ax.set_title(title)
    _WINDOW_CACHE[win] = str(_window_path(env, win, ".png"))
    _save_figure(fig, env, win)


def visualize_scalars(scalars, names, iteration, title, win=None, env="main", ylabel=None):
    """Persist scalar history as PNG and CSV files for live monitoring."""

    assert len(scalars) == len(names)
    win = title if win is None else win
    ylabel = title if ylabel is None else ylabel

    history = _SCALAR_HISTORY[(env, win)]
    row = {"iteration": iteration}
    for scalar, name in zip(scalars, names):
        scalar_np = _to_numpy(scalar).reshape(-1)
        row[name] = float(scalar_np[0])
    history.append(row)

    csv_path = _window_path(env, win, ".csv")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["iteration", *names])
        writer.writeheader()
        writer.writerows(history)

    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    iterations = [item["iteration"] for item in history]
    for name in names:
        values = [item.get(name, np.nan) for item in history]
        ax.plot(iterations, values, label=name)
    ax.set_xlabel("Iterations")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    _WINDOW_CACHE[win] = str(_window_path(env, win, ".png"))
    _save_figure(fig, env, win)
