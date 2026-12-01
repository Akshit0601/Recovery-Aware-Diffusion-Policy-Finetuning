#!/usr/bin/env python
"""Render crisp Robosuite Lift offscreen camera snapshots (Panda arm + red cube) for slides."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import robosuite as suite


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = suite.make(
        env_name="Lift",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview", "frontview", "birdview"],
        camera_heights=600,
        camera_widths=800,
        control_freq=20,
    )
    obs = env.reset()
    # Center cube cleanly at (0, 0) on the table for a clear didactic visual
    jname = env.cube.joints[0]
    qpos = env.sim.data.get_joint_qpos(jname).copy()
    qpos[0], qpos[1] = 0.0, 0.0
    env.sim.data.set_joint_qpos(jname, qpos)
    env.sim.forward()
    obs = env._get_observations(force_update=True)

    for cam in ("agentview", "frontview", "birdview"):
        img = np.flipud(obs[f"{cam}_image"])
        Image.fromarray(img).save(out_dir / f"robosuite_lift_{cam}.png")
    env.close()
    print(f"Saved Lift snapshots to {out_dir}")


if __name__ == "__main__":
    main()
