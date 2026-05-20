import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import Circle

import plotter
from param import Param
from run import make_instance


def robot_marker(problem, robot):
	if robot in getattr(problem, "evaders", []):
		return "o"
	if robot in getattr(problem, "pursuers", []):
		return "^"
	return "s"


def short_robot_label(problem, robot):
	if robot in getattr(problem, "evaders", []):
		return "E{}".format(getattr(problem, "evaders", []).index(robot) + 1)
	if robot in getattr(problem, "pursuers", []):
		return "P{}".format(getattr(problem, "pursuers", []).index(robot) + 1)
	return "R{}".format(robot + 1)


def robot_xy(problem, state, robot):
	idxs = np.asarray(problem.state_idxs[robot], dtype=int)
	pos_idxs = idxs[np.asarray(problem.position_idx, dtype=int)]
	return np.asarray(state, dtype=float).reshape(-1)[pos_idxs]


def configure_axis(problem, ax, show_x=True, show_y=True):
	lims = np.asarray(problem.state_lims, dtype=float)
	xlim = lims[problem.position_idx[0], :]
	ylim = lims[problem.position_idx[1], :]
	ax.set_xlim(xlim)
	ax.set_ylim(ylim)
	ax.set_aspect("equal", adjustable="box")
	ax.grid(True, color="0.88", linewidth=0.55)
	ax.tick_params(labelsize=7, length=2.5)
	if not show_x:
		ax.tick_params(labelbottom=False)
	if not show_y:
		ax.tick_params(labelleft=False)
	ax.set_xlabel("x" if show_x else "", fontsize=8)
	ax.set_ylabel("y" if show_y else "", fontsize=8)
	for spine in ax.spines.values():
		spine.set_linewidth(0.8)


def draw_robot_positions(problem, ax, state, colors, include_labels=True):
	positions = []
	labels = []
	for robot in range(problem.num_robots):
		xy = robot_xy(problem, state, robot)
		positions.append(xy)
		labels.append(short_robot_label(problem, robot))
		if robot in getattr(problem, "evaders", []):
			ax.add_patch(
				Circle(
					xy,
					getattr(problem, "desired_distance", 1.0),
					facecolor=colors[robot],
					edgecolor="none",
					alpha=0.12,
					zorder=4,
				)
			)
	for robot, xy in enumerate(positions):
		ax.scatter(
			xy[0],
			xy[1],
			s=78,
			marker=robot_marker(problem, robot),
			color=colors[robot],
			edgecolor="white",
			linewidth=1.0,
			zorder=8,
			label=labels[robot] if include_labels else None,
		)
		if include_labels:
			ax.text(
				xy[0] + 0.28,
				xy[1] + 0.28,
				labels[robot],
				fontsize=8,
				color="0.16",
				weight="bold",
				zorder=9,
			)


def make_selfplay_value_samples(problem, value_oracle, base_state, robot, num_eval=3000, seed=None):
	robot_state_idxs = np.asarray(problem.state_idxs[robot], dtype=int)
	not_robot_idxs = [i for i in range(problem.state_dim) if i not in set(robot_state_idxs.tolist())]
	base_state = np.asarray(base_state, dtype=float).reshape((-1, 1))

	np_state = np.random.get_state()
	if seed is not None:
		np.random.seed(seed)

	speed_state = {}
	for attr in ["current_evader_speed_lim", "current_pursuer_speed_lim", "action_lims", "control_lims"]:
		if hasattr(problem, attr):
			value = getattr(problem, attr)
			speed_state[attr] = np.array(value, copy=True) if isinstance(value, np.ndarray) else value

	states = []
	try:
		for _ in range(num_eval):
			state = problem.initialize()
			state[not_robot_idxs, :] = base_state[not_robot_idxs, :]
			states.append(state)
	finally:
		np.random.set_state(np_state)
		for attr, value in speed_state.items():
			setattr(problem, attr, value)

	state_array = np.stack(states, axis=0)
	state_points = state_array[:, :, 0]

	values = []
	for state in states:
		value = value_oracle.eval(problem, state)
		values.append(value)
	values = np.asarray(values, dtype=float).squeeze(axis=2)
	return state_points[:, robot_state_idxs[0]], state_points[:, robot_state_idxs[1]], values[:, robot]


def compute_value_maps(problem, value_oracle, base_state, num_eval):
	value_maps = []
	points = []
	for robot in range(problem.num_robots):
		x, y, values = make_selfplay_value_samples(
			problem,
			value_oracle,
			base_state,
			robot,
			num_eval=num_eval,
			seed=20260506 + robot,
		)
		value_maps.append(values)
		points.append((x, y))
	return points, value_maps


def draw_value_map(problem, ax, state, colors, robot, x, y, z, levels, cmap):
	pcm = ax.tricontourf(x, y, z, levels=levels, cmap=cmap, extend="both")
	ax.tricontour(x, y, z, levels=levels[::4], colors="white", linewidths=0.28, alpha=0.38)
	draw_robot_positions(problem, ax, state, colors, include_labels=False)
	xy = robot_xy(problem, state, robot)
	ax.scatter(
		xy[0],
		xy[1],
		s=118,
		marker=robot_marker(problem, robot),
		facecolor=colors[robot],
		edgecolor="black",
		linewidth=1.0,
		zorder=12,
	)
	ax.text(
		0.045,
		0.93,
		short_robot_label(problem, robot),
		transform=ax.transAxes,
		fontsize=8,
		weight="bold",
		color="0.12",
		bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=1.6),
		zorder=15,
	)
	return pcm


def draw_final_value_figure(problem, value_oracle, base_state, num_eval=3000):
	colors = plotter.get_n_colors(problem.num_robots)
	points, value_maps = compute_value_maps(problem, value_oracle, base_state, num_eval)
	all_values = np.concatenate([z.reshape(-1) for z in value_maps])
	vmin, vmax = np.nanpercentile(all_values, [2.0, 98.0])
	if not np.isfinite(vmin) or not np.isfinite(vmax) or abs(vmax - vmin) < 1e-8:
		vmin = float(np.nanmin(all_values))
		vmax = float(np.nanmax(all_values))
	if abs(vmax - vmin) < 1e-8:
		vmin -= 1.0
		vmax += 1.0

	levels = np.linspace(vmin, vmax, 24)
	cmap = "RdYlBu_r"

	fig = plt.figure(figsize=(7.35, 3.95), constrained_layout=False)
	outer = fig.add_gridspec(
		1,
		2,
		left=0.055,
		right=0.965,
		bottom=0.12,
		top=0.95,
		width_ratios=[1.03, 1.5],
		wspace=0.24,
	)

	ax_env = fig.add_subplot(outer[0, 0])
	problem.render(fig=fig, ax=ax_env)
	configure_axis(problem, ax_env, show_x=True, show_y=True)
	draw_robot_positions(problem, ax_env, base_state, colors, include_labels=True)
	ax_env.legend(
		loc="upper right",
		frameon=True,
		framealpha=0.9,
		fontsize=7,
		ncol=2,
		handletextpad=0.35,
		columnspacing=0.7,
		borderpad=0.35,
	)

	right = GridSpecFromSubplotSpec(
		2,
		3,
		subplot_spec=outer[0, 1],
		width_ratios=[1.0, 1.0, 0.055],
		wspace=0.12,
		hspace=0.12,
	)
	axes = [
		fig.add_subplot(right[0, 0]),
		fig.add_subplot(right[0, 1]),
		fig.add_subplot(right[1, 0]),
		fig.add_subplot(right[1, 1]),
	]
	cax = fig.add_subplot(right[:, 2])

	pcm = None
	for robot, ax in enumerate(axes):
		x, y = points[robot]
		pcm = draw_value_map(problem, ax, base_state, colors, robot, x, y, value_maps[robot], levels, cmap)
		configure_axis(problem, ax, show_x=robot >= 2, show_y=robot % 2 == 0)

	cbar = fig.colorbar(pcm, cax=cax)
	cbar.ax.tick_params(labelsize=7, length=2.5)
	cbar.set_label("V", fontsize=8)
	return fig


def main():
	param = Param()
	instance = make_instance(param, initial_seed=param.initial_seed)
	problem = instance["problem"]
	value_oracle = instance["value_oracle"]
	if value_oracle is None:
		raise RuntimeError("value_oracle is None. Please enable a value oracle in param.py.")

	base_state = np.asarray(instance["initial_state"], dtype=float)
	fig = draw_final_value_figure(problem, value_oracle, base_state)

	out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "current", "plots"))
	os.makedirs(out_dir, exist_ok=True)
	pdf_path = os.path.join(out_dir, "final_value_network_map.pdf")
	png_path = os.path.join(out_dir, "final_value_network_map.png")
	fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
	fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
	plt.close(fig)
	print("saved {}".format(pdf_path))
	print("saved {}".format(png_path))


if __name__ == "__main__":
	main()
