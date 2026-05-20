import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

import plotter
from param import Param
from run import get_run_label, make_instance, make_trial_seeds


def configure_param_for_tree_capture(param):
	param.parallel_on = False
	param.num_trials = 1
	param.vis_on = False
	param.paper_tree_density_on = True
	param.paper_tree_topk_on = True
	param.paper_tree_capture_once = True
	param.paper_tree_capture_step = getattr(param, "paper_tree_capture_step", 0)
	param.paper_tree_capture_turn = getattr(param, "paper_tree_capture_turn", 0)
	return param


def find_captured_tree_solver(solver):
	if solver is None:
		return None
	if getattr(solver, "paper_tree_state", None) is not None:
		return solver
	if hasattr(solver, "team_solvers"):
		for team_solver in solver.team_solvers.values():
			found = find_captured_tree_solver(team_solver)
			if found is not None:
				return found
	return None


def run_single_capture(param):
	initial_seed = make_trial_seeds(param, 1, "initial_seed")[0]
	run_seed = make_trial_seeds(param, 1, "run_seed")[0]
	np.random.seed(run_seed)
	instance = make_instance(param, initial_seed=initial_seed)
	instance["run_seed"] = run_seed
	problem = instance["problem"]
	solver = instance["solver"]
	curr_state = instance["initial_state"]
	if hasattr(solver, "current_step"):
		solver.current_step = 0
	action = solver.policy(problem, curr_state)
	dt = problem.dt
	if getattr(solver, "solver_name", None) in ["PUCT_V2", "C_PUCT_V2"]:
		dt = action[-1, 0]
		action = action[0:-1, :]
	reward = problem.reward(curr_state, action)
	next_state = problem.step(curr_state, action, dt)
	sim_result = {
		"instance": instance,
		"times": [problem.times[0], problem.times[1] if len(problem.times) > 1 else problem.times[0] + dt],
		"states": np.array([curr_state, next_state]),
		"actions": np.array([action]),
		"rewards": np.array([reward]),
	}
	sim_result["initial_seed"] = initial_seed
	sim_result["run_seed"] = run_seed
	tree_solver = find_captured_tree_solver(instance["solver"])
	if tree_solver is None:
		raise RuntimeError("No search tree was captured. Check paper_tree_* settings.")
	return sim_result, tree_solver


def states_matrix(sim_result):
	states = np.asarray(sim_result["states"], dtype=float)
	return states.reshape((states.shape[0], -1))


def draw_problem_background(problem, fig, ax):
	problem.render(fig=fig, ax=ax)
	ax.grid(True, color="0.9", linewidth=0.6)


def one_step_positions(problem, sim_result, robot, states, capture_step):
	next_step = min(capture_step + 1, states.shape[0] - 1)
	pos_idxs = plotter._robot_position_indices(problem, robot)
	if len(pos_idxs) < 2:
		return np.empty((0, 2))

	actions = np.asarray(sim_result.get("actions", []), dtype=float)
	if hasattr(problem, "sample_render_positions") and actions.size > 0 and capture_step < len(actions):
		try:
			step_states = states[capture_step:next_step + 1]
			step_actions = actions[capture_step:capture_step + 1]
			return np.asarray(
				problem.sample_render_positions(step_states, robot, actions=step_actions),
				dtype=float,
			).reshape((-1, 2))
		except Exception:
			pass
	return states[capture_step:next_step + 1, pos_idxs[:2]]


def smooth_histogram2d(hist, passes=2):
	smoothed = np.asarray(hist, dtype=float)
	kernel = np.array(
		[
			[1.0, 2.0, 1.0],
			[2.0, 4.0, 2.0],
			[1.0, 2.0, 1.0],
		],
		dtype=float,
	) / 16.0
	for _ in range(passes):
		padded = np.pad(smoothed, 1, mode="edge")
		next_hist = np.zeros_like(smoothed)
		for i in range(3):
			for j in range(3):
				next_hist += kernel[i, j] * padded[i:i + smoothed.shape[0], j:j + smoothed.shape[1]]
		smoothed = next_hist
	return smoothed


def draw_density_contours(ax, xy, weights, xlim, ylim, bins=58):
	valid = np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
	if not np.any(valid):
		return
	hist, x_edges, y_edges = np.histogram2d(
		xy[valid, 0],
		xy[valid, 1],
		bins=bins,
		range=((xlim[0], xlim[1]), (ylim[0], ylim[1])),
		weights=weights[valid],
	)
	hist = smooth_histogram2d(np.log1p(hist), passes=2)
	positive = hist[hist > 0]
	if positive.size == 0:
		return
	levels = np.quantile(positive, [0.55, 0.72, 0.86, 0.94])
	levels = np.unique(levels)
	if levels.size == 0:
		return
	x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
	y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
	ax.contour(
		x_centers,
		y_centers,
		hist.T,
		levels=levels,
		colors=["0.82", "0.72", "0.62", "0.52"][:len(levels)],
		linewidths=[0.55, 0.7, 0.9, 1.1][:len(levels)],
		alpha=0.92,
		zorder=2,
	)


def zoom_axis_around_action(ax, problem, root, next_pos, min_span=2.4, max_span=4.2):
	root = np.asarray(root, dtype=float).reshape(2)
	next_pos = np.asarray(next_pos, dtype=float).reshape(2)
	center = 0.5 * (root + next_pos)
	action_len = float(np.linalg.norm(next_pos - root))
	span = max(min_span, 4.0 * action_len)
	span = min(max_span, span)
	lims = np.asarray(problem.state_lims, dtype=float)

	x_low = center[0] - 0.5 * span
	x_high = center[0] + 0.5 * span
	y_low = center[1] - 0.5 * span
	y_high = center[1] + 0.5 * span

	if x_low < lims[0, 0]:
		x_high += lims[0, 0] - x_low
		x_low = lims[0, 0]
	if x_high > lims[0, 1]:
		x_low -= x_high - lims[0, 1]
		x_high = lims[0, 1]
	if y_low < lims[1, 0]:
		y_high += lims[1, 0] - y_low
		y_low = lims[1, 0]
	if y_high > lims[1, 1]:
		y_low -= y_high - lims[1, 1]
		y_high = lims[1, 1]

	ax.set_xlim(max(lims[0, 0], x_low), min(lims[0, 1], x_high))
	ax.set_ylim(max(lims[1, 0], y_low), min(lims[1, 1], y_high))


def draw_robot_trajectory_context(problem, sim_result, tree_state, tree_info, capture_step, title):
	states = states_matrix(sim_result)
	capture_step = int(max(0, min(capture_step, states.shape[0] - 1)))
	tree_states, parent, visits, depth, value = plotter._tree_arrays(problem, tree_state, tree_info)

	fig, ax = plt.subplots(figsize=(6.6, 5.35), constrained_layout=True)
	draw_problem_background(problem, fig, ax)

	colors = plotter.get_n_colors(problem.num_robots)
	focus_points = []
	for robot in range(problem.num_robots):
		xy_tree = plotter._robot_xy(problem, tree_states, robot)
		valid = np.isfinite(xy_tree[:, 0]) & np.isfinite(xy_tree[:, 1])
		if np.any(valid):
			ax.scatter(
				xy_tree[valid, 0],
				xy_tree[valid, 1],
				s=5,
				color=colors[robot],
				alpha=0.055,
				linewidths=0,
				zorder=1,
			)

		pos_idxs = plotter._robot_position_indices(problem, robot)
		if len(pos_idxs) < 2:
			continue
		traj = one_step_positions(problem, sim_result, robot, states, capture_step)
		if traj.shape[0] < 2:
			continue
		root = states[capture_step, pos_idxs[:2]]
		next_pos = traj[-1]
		label = plotter._robot_label(problem, robot)
		ax.plot(traj[:, 0], traj[:, 1], color=colors[robot], linewidth=2.4, label=label, zorder=12)
		ax.annotate(
			"",
			xy=next_pos,
			xytext=root,
			arrowprops=dict(arrowstyle="->", color=colors[robot], linewidth=1.8, shrinkA=4, shrinkB=4),
			zorder=14,
		)
		ax.scatter(root[0], root[1], marker="o", s=54, color=colors[robot], edgecolor="white", linewidth=0.8, zorder=18)
		ax.scatter(next_pos[0], next_pos[1], marker="^", s=58, color=colors[robot], edgecolor="white", linewidth=0.8, zorder=18)
		focus_points.append(traj)

	ax.set_title(title, fontsize=11)
	ax.set_xlabel("x")
	ax.set_ylabel("y")
	ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7)
	ax.text(
		0.015,
		0.975,
		"Faint points: searched states\nCircles: current positions\nTriangles/arrows: executed one-step motion",
		transform=ax.transAxes,
		fontsize=7.2,
		color="0.25",
		va="top",
		bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=2.0),
	)
	if focus_points:
		focus_axis_on_points(ax, problem, np.vstack(focus_points), padding=5.0)
	return fig


def draw_one_step_density_alignment(problem, sim_result, tree_state, tree_info, capture_step, title):
	states = states_matrix(sim_result)
	capture_step = int(max(0, min(capture_step, states.shape[0] - 1)))
	tree_states, parent, visits, depth, value = plotter._tree_arrays(problem, tree_state, tree_info)
	weights = np.log1p(np.maximum(visits, 0.0)) + 1.0

	ncols = 2
	nrows = int(np.ceil(problem.num_robots / ncols))
	fig, axes = plt.subplots(
		nrows,
		ncols,
		figsize=(7.0, 6.25),
		sharex=False,
		sharey=False,
		constrained_layout=True,
	)
	axes = np.asarray(axes).reshape(-1)
	robot_colors = plotter.get_n_colors(problem.num_robots)
	lims = np.asarray(problem.state_lims, dtype=float)
	xlim = lims[0, :]
	ylim = lims[1, :]

	for robot, ax in enumerate(axes):
		if robot >= problem.num_robots:
			ax.set_visible(False)
			continue
		draw_problem_background(problem, fig, ax)
		xy_tree = plotter._robot_xy(problem, tree_states, robot)
		draw_density_contours(ax, xy_tree, weights, xlim, ylim)

		pos_idxs = plotter._robot_position_indices(problem, robot)
		if len(pos_idxs) >= 2:
			traj = one_step_positions(problem, sim_result, robot, states, capture_step)
			if traj.shape[0] >= 2:
				root = states[capture_step, pos_idxs[:2]]
				next_pos = traj[-1]
				color = robot_colors[robot]
				ax.plot(traj[:, 0], traj[:, 1], color=color, linewidth=3.4, zorder=12)
				ax.annotate(
					"",
					xy=next_pos,
					xytext=root,
					arrowprops=dict(arrowstyle="->", color=color, linewidth=2.8, shrinkA=7, shrinkB=7, mutation_scale=18),
					zorder=14,
				)
				ax.scatter(root[0], root[1], marker="o", s=112, color=color, edgecolor="white", linewidth=1.4, zorder=18)
				ax.scatter(next_pos[0], next_pos[1], marker="^", s=132, color=color, edgecolor="white", linewidth=1.4, zorder=18)
				zoom_axis_around_action(ax, problem, root, next_pos)

		ax.set_title(plotter._robot_label(problem, robot), fontsize=9)
		ax.set_xlabel("x")
		ax.set_ylabel("y")
		ax.set_aspect("equal", adjustable="box")
	return fig


def draw_topk_explanation_page():
	fig = plt.figure(figsize=(7.0, 4.7), constrained_layout=True)
	gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.28])
	ax_demo = fig.add_subplot(gs[0, 0])
	ax_text = fig.add_subplot(gs[0, 1])

	nodes = np.array([
		[0.0, 0.0],
		[0.85, 0.55],
		[0.9, -0.45],
		[1.85, 0.85],
		[1.95, 0.28],
		[1.85, -0.75],
		[2.85, 1.05],
		[2.85, 0.45],
	])
	edges = [(0, 1, 18, 1), (0, 2, 6, 1), (1, 3, 13, 2), (1, 4, 9, 2), (2, 5, 5, 2), (3, 6, 8, 3), (4, 7, 4, 3)]
	segments = [[nodes[i], nodes[j]] for i, j, _, _ in edges]
	visits = np.array([v for _, _, v, _ in edges], dtype=float)
	depths = np.array([d for _, _, _, d in edges], dtype=float)
	widths = 0.6 + 2.8 * (visits - visits.min()) / max(visits.max() - visits.min(), 1.0)
	collection = LineCollection(
		segments,
		cmap="viridis",
		norm=Normalize(vmin=1, vmax=3),
		linewidths=widths,
		alpha=0.9,
	)
	collection.set_array(depths)
	ax_demo.add_collection(collection)
	ax_demo.scatter(nodes[:, 0], nodes[:, 1], s=18, color="0.15", zorder=3)
	ax_demo.scatter(nodes[0, 0], nodes[0, 1], marker="x", s=80, color="black", linewidths=1.6, zorder=4)
	ax_demo.text(nodes[0, 0] - 0.12, nodes[0, 1] - 0.18, "root", fontsize=8, ha="right")
	ax_demo.text(1.35, -1.08, "line width: visit count", fontsize=8, color="0.25", ha="center")
	ax_demo.set_title("Top-K tree visual encoding", fontsize=11)
	ax_demo.set_aspect("equal")
	ax_demo.set_xlim(-0.35, 3.1)
	ax_demo.set_ylim(-1.25, 1.35)
	ax_demo.axis("off")
	cbar = fig.colorbar(collection, ax=ax_demo, fraction=0.06, pad=0.02)
	cbar.set_label("depth", fontsize=8)
	cbar.ax.tick_params(labelsize=7)

	ax_text.axis("off")
	ax_text.set_title("How to read the Top-K search-tree plot", fontsize=12, loc="left")
	explanation = [
		"Each panel is one robot's position projected from the same PUCT search tree.",
		"The black x marks the root state, i.e. the robot position at the decision time.",
		"Edges are simulated state transitions generated during tree search.",
		"Only the highest-visit branches are retained, so the page shows the search backbone rather than every sampled edge.",
		"Color encodes tree depth. Early decisions are dark; deeper imagined futures are lighter.",
		"Line width encodes visit count. Thicker branches were preferred more often by the search.",
		"The plot is not the executed trajectory. It is a compact summary of virtual futures considered by PUCT.",
	]
	y = 0.88
	for item in explanation:
		ax_text.text(0.0, y, u"\u2022 " + item, fontsize=9, va="top", wrap=True)
		y -= 0.105
	return fig


def parent_path(parent, node_idx):
	path = []
	ptr = int(node_idx)
	seen = 0
	while ptr >= 0 and ptr < len(parent) and seen < len(parent):
		path.append(ptr)
		ptr = int(parent[ptr])
		seen += 1
	return np.array(path[::-1], dtype=int)


def select_virtual_paths(parent, visits, depth, max_paths=6):
	parent = np.asarray(parent, dtype=int)
	children = {idx: [] for idx in range(len(parent))}
	for idx, p in enumerate(parent):
		if p >= 0 and p < len(parent):
			children[int(p)].append(idx)

	leaves = [idx for idx in range(1, len(parent)) if len(children[idx]) == 0]
	if len(leaves) == 0:
		leaves = list(range(1, len(parent)))
	leaves = np.asarray(leaves, dtype=int)
	score = depth[leaves] + 0.25 * np.log1p(visits[leaves])
	order = np.argsort(score)[::-1]

	paths = []
	min_separation = 3
	for idx in leaves[order]:
		path = parent_path(parent, idx)
		if len(path) < 3:
			continue
		if any(abs(int(idx) - int(existing[-1])) < min_separation for existing in paths):
			continue
		paths.append(path)
		if len(paths) >= max_paths:
			break
	return paths


def select_candidate_paths(parent, visits, max_paths=5, horizon=12):
	parent = np.asarray(parent, dtype=int)
	children = {idx: [] for idx in range(len(parent))}
	for idx, p in enumerate(parent):
		if p >= 0 and p < len(parent):
			children[int(p)].append(idx)

	root_children = children.get(0, [])
	if len(root_children) == 0:
		return []
	root_children = sorted(root_children, key=lambda idx: visits[idx], reverse=True)

	paths = []
	for child in root_children[:max_paths]:
		path = [0, int(child)]
		ptr = int(child)
		for _ in range(max(0, horizon - 2)):
			next_children = children.get(ptr, [])
			if len(next_children) == 0:
				break
			ptr = int(max(next_children, key=lambda idx: visits[idx]))
			path.append(ptr)
		paths.append(np.asarray(path, dtype=int))
	return paths


def focus_axis_on_points(ax, problem, points, padding=0.8):
	if len(points) == 0:
		return
	points = np.asarray(points, dtype=float).reshape((-1, 2))
	points = points[np.isfinite(points).all(axis=1)]
	if points.shape[0] == 0:
		return
	x_min, y_min = np.min(points, axis=0)
	x_max, y_max = np.max(points, axis=0)
	if abs(x_max - x_min) < 1e-6:
		x_min -= 0.5
		x_max += 0.5
	if abs(y_max - y_min) < 1e-6:
		y_min -= 0.5
		y_max += 0.5
	lims = np.asarray(problem.state_lims, dtype=float)
	ax.set_xlim(max(lims[0, 0], x_min - padding), min(lims[0, 1], x_max + padding))
	ax.set_ylim(max(lims[1, 0], y_min - padding), min(lims[1, 1], y_max + padding))


def draw_tree_and_virtual_trajectories(problem, tree_state, tree_info, ego_robot=0):
	states, parent, visits, depth, value = plotter._tree_arrays(problem, tree_state, tree_info)
	selected = plotter._select_top_tree_nodes(parent, visits, top_fraction=0.08, max_edges=450, min_visits=1)
	selected_set = set(selected.tolist())
	edge_nodes = np.array([idx for idx in selected if idx > 0 and parent[idx] in selected_set], dtype=int)
	widths = plotter._edge_widths(visits[edge_nodes]) if len(edge_nodes) else np.array([])
	norm = Normalize(vmin=0, vmax=max(1.0, np.max(depth[selected]) if len(selected) else 1.0))

	fig, axes = plt.subplots(1, 2, figsize=(7.35, 4.45), constrained_layout=True)
	ax_tree, ax_paths = axes
	draw_problem_background(problem, fig, ax_tree)
	draw_problem_background(problem, fig, ax_paths)

	ego_xy = plotter._robot_xy(problem, states, ego_robot)
	segments = [[ego_xy[parent[idx]], ego_xy[idx]] for idx in edge_nodes]
	if segments:
		collection = LineCollection(segments, cmap="viridis", norm=norm, linewidths=widths, alpha=0.82, zorder=5)
		collection.set_array(depth[edge_nodes])
		ax_tree.add_collection(collection)
		fig.colorbar(collection, ax=ax_tree, fraction=0.04, pad=0.02, label="depth")
	ax_tree.scatter(ego_xy[selected, 0], ego_xy[selected, 1], s=5, color="0.1", alpha=0.28, linewidths=0, zorder=6)
	ax_tree.scatter(ego_xy[0, 0], ego_xy[0, 1], marker="x", s=54, color="black", linewidths=1.3, zorder=10)
	ax_tree.set_title("Filtered ego search tree", fontsize=10)
	ax_tree.set_xlabel("x")
	ax_tree.set_ylabel("y")
	focus_axis_on_points(ax_tree, problem, ego_xy[selected], padding=1.0)

	virtual_paths = select_candidate_paths(parent, visits, max_paths=5, horizon=12)
	path_points = []
	for path_idx, path in enumerate(virtual_paths):
		xy = plotter._robot_xy(problem, states[path], ego_robot)
		path_points.append(xy)
		is_selected = path_idx == 0
		color = "#1f77b4" if is_selected else "0.58"
		ax_paths.plot(
			xy[:, 0],
			xy[:, 1],
			color=color,
			linewidth=2.8 if is_selected else 1.05,
			alpha=0.95 if is_selected else 0.5,
			zorder=10 if is_selected else 6,
			label="selected candidate" if is_selected else ("alternative candidates" if path_idx == 1 else None),
		)
		ax_paths.scatter(
			xy[-1, 0],
			xy[-1, 1],
			s=34 if is_selected else 18,
			color=color,
			alpha=0.95 if is_selected else 0.5,
			linewidths=0,
			zorder=11 if is_selected else 7,
		)
		if is_selected and len(xy) >= 2:
			ax_paths.annotate(
				"",
				xy=xy[1],
				xytext=xy[0],
				arrowprops=dict(arrowstyle="->", color=color, linewidth=2.0, shrinkA=4, shrinkB=4),
				zorder=12,
			)
	xy0 = plotter._robot_xy(problem, states, ego_robot)[0]
	ax_paths.scatter(
		xy0[0],
		xy0[1],
		marker="x",
		s=58,
		color="black",
		linewidths=1.4,
		label="root state",
		zorder=14,
	)
	path_points.append(np.asarray([xy0], dtype=float))
	ax_paths.set_title("Candidate virtual trajectories for selection", fontsize=10)
	ax_paths.set_xlabel("x")
	ax_paths.set_ylabel("y")
	ax_paths.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8, ncol=1)
	if path_points:
		focus_axis_on_points(ax_paths, problem, np.vstack(path_points), padding=1.0)
	ax_paths.text(
		0.015,
		0.025,
		"PUCT samples candidate futures\nand executes the highest-visit branch",
		transform=ax_paths.transAxes,
		fontsize=7.0,
		color="0.25",
		va="bottom",
		bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=2.0),
	)
	return fig


def write_density_pdf(path, problem, sim_result, tree_state, tree_info, capture_step, capture_suffix, param):
	with PdfPages(path) as pdf:
		fig = plotter.plot_tree_density(
			problem,
			tree_state,
			tree_info=tree_info,
			bins=getattr(param, "paper_tree_density_bins", 65),
			weight_mode=getattr(param, "paper_tree_density_weight_mode", "log_visits"),
			title="Search density, {}".format(capture_suffix),
		)
		pdf.savefig(fig, bbox_inches="tight")
		plt.close(fig)

		fig = draw_one_step_density_alignment(
			problem,
			sim_result,
			tree_state,
			tree_info,
			capture_step,
			"Executed one-step motion after captured search, {}".format(capture_suffix),
		)
		pdf.savefig(fig, bbox_inches="tight")
		plt.close(fig)


def write_topk_pdf(path, problem, tree_state, tree_info, capture_suffix, param):
	with PdfPages(path) as pdf:
		fig = plotter.plot_tree_topk(
			problem,
			tree_state,
			tree_info=tree_info,
			top_fraction=getattr(param, "paper_tree_top_fraction", 0.05),
			max_edges=getattr(param, "paper_tree_top_max_edges", 700),
			min_visits=getattr(param, "paper_tree_top_min_visits", 1),
			title="Top search-tree branches, {}".format(capture_suffix),
		)
		pdf.savefig(fig, bbox_inches="tight")
		plt.close(fig)

		fig = draw_topk_explanation_page()
		pdf.savefig(fig, bbox_inches="tight")
		plt.close(fig)

		fig = draw_tree_and_virtual_trajectories(problem, tree_state, tree_info, ego_robot=0)
		pdf.savefig(fig, bbox_inches="tight")
		plt.close(fig)


def main():
	plt.rcParams.update({
		"font.size": 8.5,
		"axes.linewidth": 0.8,
		"pdf.fonttype": 42,
		"ps.fonttype": 42,
	})
	param = configure_param_for_tree_capture(Param())
	sim_result, tree_solver = run_single_capture(param)
	problem = sim_result["instance"]["problem"]
	tree_state = tree_solver.paper_tree_state
	tree_info = getattr(tree_solver, "paper_tree_info", None)
	capture_step = getattr(tree_solver, "paper_tree_step", param.paper_tree_capture_step)
	capture_turn = getattr(tree_solver, "paper_tree_turn", param.paper_tree_capture_turn)
	capture_suffix = "step{}_turn{}".format(capture_step, capture_turn)
	run_label = get_run_label(param)

	out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "current", "plots"))
	os.makedirs(out_dir, exist_ok=True)
	density_path = os.path.join(out_dir, "tree_density_{}_{}.pdf".format(run_label, capture_suffix))
	topk_path = os.path.join(out_dir, "tree_topk_{}_{}.pdf".format(run_label, capture_suffix))

	write_density_pdf(density_path, problem, sim_result, tree_state, tree_info, capture_step, capture_suffix, param)
	write_topk_pdf(topk_path, problem, tree_state, tree_info, capture_suffix, param)
	print("saved {}".format(density_path))
	print("saved {}".format(topk_path))


if __name__ == "__main__":
	main()
