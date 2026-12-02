from datetime import datetime
import os
import utils


class Logger:
    def __init__(self, variant):

        self.log_path = self.create_log_path(variant)
        utils.mkdir(self.log_path)
        print(f"Experiment log path: {self.log_path}")

    def log_metrics(self, outputs, iter_num, total_transitions_sampled, writer):
        print("=" * 80)
        print(f"Iteration {iter_num}")
        for k, v in outputs.items():
            print(f"{k}: {v}")
            if writer:
                writer.add_scalar(k, v, iter_num)
                if k == "evaluation/return_mean_gm":
                    writer.add_scalar(
                        "evaluation/return_vs_samples",
                        v,
                        total_transitions_sampled,
                    )

    def create_log_path(self, variant):
        now = datetime.now().strftime("%Y.%m.%d/%H%M%S")
        exp_name = variant["exp_name"]
        prefix = variant["save_dir"]
        return (f"{prefix}/{now}-{exp_name}-{variant['env']}-{variant['algo']}-{variant['eval_context_length']}-{variant['subtraj_length']}"
                f"-{variant['subtraj_evaluation_length']}-{variant['online_lr']}-{variant['discount_factor']}-{variant['entropy_reg']}-{variant['init_temperature']}-{variant['kl_parameter']}-{variant['num_updates_per_pretrain_iter']}"
                f"-{variant['online_rtg']}-{variant['seed']}")
