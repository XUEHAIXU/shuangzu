import time

import numpy as np


class TerminalLogger:
    def __init__(self, run_name, total_iterations, total_timesteps, width=88, pad=34):
        self.run_name = run_name
        self.total_iterations = total_iterations
        self.total_timesteps = total_timesteps
        self.width = width
        self.pad = pad
        self.start_time = time.time()

    def log(
        self,
        iteration,
        total_step,
        collection_time,
        learn_time,
        fps,
        train_results,
        reward_names=None,
        reward_means=None,
        cost_names=None,
        cost_means=None,
        fail_rate=None,
        done_rate=None,
        stage_names=None,
        stage_means=None,
    ):
        iteration_time = collection_time + learn_time
        total_time = time.time() - self.start_time
        remaining_iterations = max(self.total_iterations - iteration, 0)
        eta = total_time / max(iteration, 1) * remaining_iterations

        title = f" \033[1m Learning iteration {iteration}/{self.total_iterations} \033[0m "
        lines = [
            "#" * self.width,
            title.center(self.width, " "),
            "",
            self._line("Run", self.run_name),
            self._line(
                "Computation",
                f"{fps:.0f} steps/s (collection: {collection_time:.3f}s, learning: {learn_time:.3f}s)",
            ),
        ]

        if train_results:
            lines += self._format_train_results(train_results)

        if reward_means is not None:
            lines.append(self._line("Mean reward / step", self._sum_value(reward_means)))
            lines.append(self._line("Reward terms", self._format_named_values(reward_names, reward_means)))
        if cost_means is not None:
            lines.append(self._line("Mean cost / step", self._sum_value(cost_means)))
            lines.append(self._line("Cost terms", self._format_named_values(cost_names, cost_means)))
        if stage_means is not None:
            lines.append(self._line("Stage ratio", self._format_named_values(stage_names, stage_means)))
        if fail_rate is not None:
            lines.append(self._line("Fail rate", f"{fail_rate:.4f}"))
        if done_rate is not None:
            lines.append(self._line("Done rate", f"{done_rate:.4f}"))

        lines += [
            "-" * self.width,
            self._line("Total timesteps", f"{total_step}/{self.total_timesteps}"),
            self._line("Iteration time", f"{iteration_time:.2f}s"),
            self._line("Total time", self._format_time(total_time)),
            self._line("ETA", self._format_time(eta)),
        ]
        print("\n".join(lines))

    def _format_train_results(self, train_results):
        preferred_order = [
            "reward_critic_loss",
            "cost_critic_loss",
            "actor_loss",
            "kl",
            "entropy",
            "actor_lr",
            "clip_ratio",
            "sym_constraint",
        ]
        lines = []
        for key in preferred_order:
            if key in train_results:
                lines.append(self._line(self._pretty_name(key), self._format_scalar(train_results[key])))

        if "objectives" in train_results:
            lines.append(self._line("Objective returns", self._format_values(train_results["objectives"])))
        if "constraints" in train_results:
            lines.append(self._line("Constraint returns", self._format_values(train_results["constraints"])))
        return lines

    def _line(self, key, value):
        return f"{(key + ':'):>{self.pad}} {value}"

    def _pretty_name(self, key):
        return key.replace("_", " ").capitalize()

    def _format_scalar(self, value):
        try:
            return f"{float(value):.6g}"
        except (TypeError, ValueError):
            return str(value)

    def _sum_value(self, values):
        values = np.asarray(values, dtype=np.float64)
        return f"{values.sum():.6g}"

    def _format_values(self, values):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        return ", ".join(f"{value:.4g}" for value in values)

    def _format_named_values(self, names, values):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if names is None:
            names = [str(idx) for idx in range(len(values))]
        return ", ".join(f"{name}: {value:.4g}" for name, value in zip(names, values))

    def _format_time(self, seconds):
        seconds = float(max(seconds, 0.0))
        if seconds < 60.0:
            return f"{seconds:.1f}s"
        minutes, secs = divmod(int(seconds), 60)
        if minutes < 60:
            return f"{minutes}m {secs}s"
        hours, minutes = divmod(minutes, 60)
        return f"{hours}h {minutes}m {secs}s"
