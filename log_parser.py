import json
import os
import re
from glob import glob

from node import Node, EnvWarmupNode


def parse_gpu_range(range_str: str) -> int:
    """Parse GPU range string like '0-3' into the number of GPUs (4).
    Special case: 'all' maps to 8 GPUs (full cluster).
    """
    if range_str == "all":
        return 8
    parts = range_str.split("-")
    return int(parts[1]) - int(parts[0]) + 1


def parse_config(config: dict) -> dict:
    """Extract relevant fields from the JSON config block."""
    rollout_epoch = config.get("algorithm", {}).get("rollout_epoch", 1)
    env_train = config.get("env", {}).get("train", {})
    cluster = config.get("cluster", {}).get("component_placement", {})
    return {
        "enable_offload": env_train.get("enable_offload", False),
        "total_num_envs": env_train.get("total_num_envs", 0),
        "group_size": env_train.get("group_size", 1),
        "max_episode_steps": env_train.get("max_episode_steps", 0),
        "rollout_epoch": rollout_epoch,
        "actor_gpus": parse_gpu_range(cluster.get("actor", "0-0")),
        "env_gpus": parse_gpu_range(cluster.get("env", "0-0")),
        "rollout_gpus": parse_gpu_range(cluster.get("rollout", "0-0")),
    }


def parse_timing_metrics(log_text: str) -> dict[str, float]:
    """Extract timing metrics from the Metric Table section."""
    metrics = {}
    # Match patterns like key=value in the Time section
    pattern = r"([a-z_/]+)=([0-9.]+)"
    for match in re.finditer(pattern, log_text):
        key, val = match.group(1), match.group(2)
        metrics[key] = float(val)
    return metrics


def is_run_successful(log_text: str) -> bool:
    """Check if the run completed successfully by looking for the Metric Table."""
    return "Metric Table" in log_text


def parse_log(log_path: str) -> dict | None:
    """Parse a single run_embodiment.log file.

    Returns a dict with config and timing info if the run succeeded, None otherwise.
    """
    with open(log_path, "r") as f:
        log_text = f.read()

    if not is_run_successful(log_text):
        print(f"[SKIP] {log_path}: run did not complete successfully")
        return None

    # Extract the JSON config block (the first '{' ... '}' that is a valid JSON object)
    config = None
    depth = 0
    start = None
    for i, ch in enumerate(log_text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    config = json.loads(log_text[start : i + 1])
                    break
                except json.JSONDecodeError:
                    # Not a valid JSON block, keep searching
                    start = None

    if config is None:
        print(f"[WARN] {log_path}: could not find valid JSON config block")
        return None

    parsed_config = parse_config(config)
    timing = parse_timing_metrics(log_text)

    # Extract the specific metrics we care about
    result = {
        "log_path": log_path,
        "config": parsed_config,
        "timing": {
            "env_interact_step": timing.get("env/env_interact_step"),
            "rollout_predict": timing.get("rollout/predict"),
            "generate_rollouts": timing.get("generate_rollouts"),
            "actor_run_training": timing.get("actor/run_training"),
            "step": timing.get("step"),
        },
    }
    return result


def parse_all_logs(log_dir: str) -> list[dict]:
    """Parse all run_embodiment.log files under log_dir.

    Args:
        log_dir: Path to the logs_profile directory.

    Returns:
        List of parsed result dicts (only successful runs).
    """
    results = []
    # log_files = sorted(glob(os.path.join(log_dir, "*", "run_embodiment.log")))
    log_files = sorted(glob(os.path.join(log_dir, "*", "*.log")))
    for log_path in log_files:
        result = parse_log(log_path)
        if result is not None:
            results.append(result)
    return results


def build_profile_nodes(results: list[dict]) -> list[Node]:
    """Build Node objects from parsed log results.

    Each log provides one data point per role (env, rollout, actor).
    The profile_data key is total_num_envs / num_gpus (samples_per_gpu).
    An EnvWarmupNode is also created for env warmup cost (env_interact_step).
    """
    env_data = {}
    env_warmup_data = {}
    rollout_data = {}
    actor_data = {}

    for r in results:
        cfg = r["config"]
        timing = r["timing"]
        total_envs = cfg["total_num_envs"]
        group_size = cfg["group_size"]
        rollout_epoch = cfg["rollout_epoch"]
        max_episode_steps = cfg["max_episode_steps"]
        enable_offload = cfg["enable_offload"]
        # env: samples_per_gpu = total_num_envs / env_gpus, cost = env_interact_step
        env_gpus = cfg["env_gpus"]
        samples=total_envs*rollout_epoch*max_episode_steps
        samples_per_env_gpu = samples // env_gpus
        env_data[samples_per_env_gpu] = timing["env_interact_step"]
        
        # env warmup: same samples_per_gpu as env, cost = 
        if enable_offload:
            # env_warmup_data[samples_per_env_gpu] = timing["generate_rollouts"]-max(timing["env_interact_step"], timing["rollout_predict"])
            env_warmup_data[samples] = timing["generate_rollouts"]-max(timing["env_interact_step"], timing["rollout_predict"])
            # print(f"{total_envs} (generate_rollouts={timing['generate_rollouts']} - max(env_interact_step={timing['env_interact_step']}, rollout_predict={timing['rollout_predict']}))")
            # print(f"  => env_warmup_data[{samples_per_env_gpu}] = {env_warmup_data[samples_per_env_gpu]}")
        # rollout: samples_per_gpu = total_num_envs / rollout_gpus, cost = rollout_predict
        rollout_gpus = cfg["rollout_gpus"]
        samples_per_rollout_gpu = samples // rollout_gpus
        rollout_data[samples_per_rollout_gpu] = timing["rollout_predict"]

        # actor: samples_per_gpu = total_num_envs / actor_gpus, cost = actor_run_training
        actor_gpus = cfg["actor_gpus"]
        samples_per_actor_gpu = samples // actor_gpus
        actor_data[samples_per_actor_gpu] = timing["actor_run_training"]

    nodes = []
    min_points = 2  # DataFitter requires at least 2 data points to fit curves
    for data, node_cls, role in [
        (env_warmup_data, EnvWarmupNode, "env_warmup"),
        (env_data, Node, "env"),
        (rollout_data, Node, "rollout"),
        (actor_data, Node, "actor"),
    ]:
        if len(data) >= min_points:
            nodes.append(node_cls(role=role, profile_data=data) if node_cls is Node else node_cls(profile_data=data))
        elif len(data) == 1:
            print(f"[WARN] Only 1 data point for '{role}' — curve fitting needs ≥2 distinct points.")
            print(f"        Need more logs with different GPU allocations for this role.")
        elif len(data) == 0:
            print(f"[WARN] No data for '{role}' — skipping node.")

    return nodes


def run_log_parser():
    log_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "logs_profile",
    )
    print(f"Parsing logs from: {log_dir}")
    results = parse_all_logs(log_dir)
    print(f"Found {len(results)} successful run(s)\n")

    for r in results:
        cfg = r["config"]
        timing = r["timing"]
        print(f"Log: {r['log_path']}")
        print(f"  Config: enable_offload={cfg['enable_offload']}, total_num_envs={cfg['total_num_envs']}")
        print(f"  GPUs: actor={cfg['actor_gpus']}, env={cfg['env_gpus']}, rollout={cfg['rollout_gpus']}")
        print(f"  Timing: env_interact_step={timing['env_interact_step']}, rollout_predict={timing['rollout_predict']}, "
              f"generate_rollouts={timing['generate_rollouts']}, actor_run_training={timing['actor_run_training']}, "
              f"step={timing['step']}")
        print()

    # Build profile nodes for downstream auto-placement
    nodes = build_profile_nodes(results)
    for node in nodes:
        print(f"Node({node.role}): profile_data={node.cost_estimator.profile_data}")
    return nodes,results

def main():
    run_log_parser()
    
if __name__ == "__main__":
    main()
