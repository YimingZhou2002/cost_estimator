import csv
from node import Node, EnvWarmupNode
from log_parser import run_log_parser

class Placement:
    def __init__(self, nodes: list[Node], total_num_env: int,episode_step:int, rollout_epoch:int, total_gpu: int, env_gpu: int, rollout_gpu: int, actor_gpu: int, env_enable_offload: bool):
        self.nodes = nodes
        self.total_num_env = total_num_env
        self.episode_step = episode_step
        self.rollout_epoch = rollout_epoch
        self.total_gpu = total_gpu
        self.env_gpu = env_gpu
        self.rollout_gpu = rollout_gpu
        self.actor_gpu = actor_gpu
        self.env_enable_offload = env_enable_offload
        self.samples=total_num_env*episode_step*rollout_epoch
        self._calculate_cost()
    def _is_collocated(self) -> bool:
        if self.env_gpu==self.rollout_gpu==self.total_gpu:
            return True
        return False  
    def _calculate_cost(self) -> float:
        self.cost_warmup = self.nodes[0].get_cost(self.samples, self.env_enable_offload, is_collocated=self._is_collocated())  
        self.cost_env= self.nodes[1].get_cost(self.samples // self.env_gpu)
        self.cost_rollout = self.nodes[2].get_cost(self.samples // self.rollout_gpu)
        self.cost_actor = self.nodes[3].get_cost(self.samples // self.actor_gpu)
        if self._is_collocated():
            self.cost_total = self.cost_warmup + self.cost_env + self.cost_rollout + self.cost_actor
        else:
            self.cost_total = self.cost_warmup + max(self.cost_env, self.cost_rollout) + self.cost_actor
        self.unit_cost = self.cost_total / self.samples
        return self.cost_total
    def print_placement(self):
        print(f"| {self.total_num_env:>5d} | {self.env_gpu:>4d} | {self.rollout_gpu:>4d} | {self.actor_gpu:>4d} | {self.cost_warmup:>8.2f} | {self.cost_env:>8.2f} | {self.cost_rollout:>8.2f} | {self.cost_actor:>8.2f} | {self.cost_total:>8.2f} | {self.unit_cost:>8.2f} |")
def predict_placement_cost(nodes: list[Node], total_gpus: int, total_num_env: int, env_enable_offload: bool) -> list[Placement]:
    """Evaluate all valid placements for a given total_num_env and total_gpus.

    Returns a list of Placement objects for valid configurations only.
    """
    placements = []
    actor_gpu = total_gpus
    for env_gpu in range(1, total_gpus):
        rollout_gpu = total_gpus - env_gpu
        # rollout_gpu must be >= 1
        if rollout_gpu < 1:
            continue
        # all gpu counts must divide total_num_env evenly
        if total_num_env % env_gpu != 0 or total_num_env % rollout_gpu != 0 or total_num_env % actor_gpu != 0:
            continue
        placement = Placement(nodes, total_num_env, 80, 1, total_gpus, env_gpu, rollout_gpu, actor_gpu, env_enable_offload)
        placements.append(placement)
    if total_num_env % total_gpus != 0 or total_num_env % total_gpus != 0 or total_num_env % total_gpus != 0:
        return placements
    # Add collocated placement (all roles on all GPUs)
    # collocated_placement = Placement(nodes, total_num_env,total_gpus, total_gpus, total_gpus, total_gpus, env_enable_offload)
    # placements.append(collocated_placement)
    return placements
    

def iter_placements(nodes: list[Node], total_gpus: int, total_envs_nums: list[int], env_enable_offload: bool):
    """Iterate over different total_envs numbers and yield all valid placements."""
    for total_num_env in total_envs_nums:
        placements = predict_placement_cost(nodes, total_gpus, total_num_env, env_enable_offload)
        yield placements
    

CSV_FIELDS = ['nenv', 'env_gpu', 'rollout_gpu', 'actor_gpu', 'cost_warmup', 'cost_env', 'cost_rollout', 'cost_actor', 'cost_total', 'unit_cost']

def placement_to_dict(p: Placement) -> dict:
    return {
        'nenv': p.total_num_env,
        'env_gpu': p.env_gpu,
        'rollout_gpu': p.rollout_gpu,
        'actor_gpu': p.actor_gpu,
        'cost_warmup': round(p.cost_warmup, 2),
        'cost_env': round(p.cost_env, 2),
        'cost_rollout': round(p.cost_rollout, 2),
        'cost_actor': round(p.cost_actor, 2),
        'cost_total': round(p.cost_total, 2),
        'unit_cost': round(p.unit_cost, 2),
    }

def main():
    nodes, results = run_log_parser()
    header = f"| {'nenv':>5s} | {'env':>4s} | {'roll':>4s} | {'act':>4s} | {'warmup':>8s} | {'env':>8s} | {'rollout':>8s} | {'actor':>8s} | {'total':>8s} | {'unit':>8s} |"
    sep =    f"|-------|------|------|------|----------|----------|----------|----------|----------|----------|"
    print(header)
    print(sep)
    all_placements = []
    for placements in iter_placements(nodes, total_gpus=8, total_envs_nums=[32,64,96,128,192,256], env_enable_offload=True):
        if placements:
            for p in placements:
                p.print_placement()
                all_placements.append(placement_to_dict(p))
    # 输出 CSV
    csv_path = 'placements.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_placements)
    print(f"\nCSV saved to {csv_path}")

if __name__ == "__main__":
    main()