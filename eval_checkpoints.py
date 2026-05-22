"""
Evaluate multiple checkpoints and compare backflip success metrics.
Usage: python eval_checkpoints.py
"""
import sys, os, time, argparse, warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

# isaacgym MUST be imported before torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tasks import task_dict
from algos import algo_dict
from utils.wrapper import EnvWrapper

from copy import deepcopy
import numpy as np
import torch
from ruamel.yaml import YAML

TASK_CFG  = "tasks/h1_backflip.yaml"
ALGO_CFG  = "algos/comoppo/h1_backflip.yaml"
SEED      = 1
N_EPISODES = 20          # episodes per checkpoint
CHECKPOINTS = [          # steps
    100_000_000,
    200_000_000,
    300_000_000,
    400_000_000,
    500_000_000,
    600_000_000,
    700_000_000,
    800_000_000,
    900_000_000,
    1_000_000_000,
]

def make_args(task_cfg, algo_cfg):
    parser = argparse.ArgumentParser()
    parser.add_argument('--device_name', default='cuda:0')
    parser.add_argument('--algo_name', default='comoppo')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--model_num', type=int, default=0)
    parser.add_argument('--result_path', default=f'results/h1backflip_comoppo/seed_{SEED}')
    args = parser.parse_args([])
    return args


def evaluate(model_num, env, agent, args, n_episodes):
    stage_counts  = np.zeros(5)   # how many steps spent in each stage
    flip_success  = 0             # episodes where stage 4 (land) was reached
    ep_lengths    = []
    fail_count    = 0
    reward_totals = []

    for ep in range(n_episodes):
        with torch.no_grad():
            obs, states = env.reset(is_uniform_rollout=False)
            if hasattr(env.unwrapped, 'start_time_buf'):
                env.unwrapped.start_time_buf[:] = 0.0   # start immediately
        stages = states[:, -args.num_stages:]
        states = states[:, :-args.num_stages]

        ep_stage = np.zeros(5)
        ep_reward = 0.0
        reached_land = False

        for step in range(args.max_episode_len):
            with torch.no_grad():
                actions = agent.getAction(obs, states, stages, deterministic=True)
                obs, states, rewards, dones, infos = env.step(actions)
            stages = states[:, -args.num_stages:]
            states = states[:, :-args.num_stages]

            s = stages[0].cpu().numpy()
            ep_stage += s
            ep_reward += rewards[0].sum().item()

            if s[4] > 0.5:
                reached_land = True
            if infos['dones'][0]:
                if infos['fails'][0]:
                    fail_count += 1
                ep_lengths.append(step + 1)
                break
        else:
            ep_lengths.append(args.max_episode_len)

        stage_counts += ep_stage
        flip_success += int(reached_land)
        reward_totals.append(ep_reward)

    total_steps = stage_counts.sum()
    stage_ratio = stage_counts / (total_steps + 1e-8)
    return {
        'flip_success_rate': flip_success / n_episodes,
        'fail_rate':         fail_count   / n_episodes,
        'mean_ep_len':       np.mean(ep_lengths),
        'stage': stage_ratio,
        'mean_reward':       np.mean(reward_totals),
    }


def main():
    yaml = YAML()
    with open(TASK_CFG) as f:
        task_cfg = yaml.load(f)
    with open(ALGO_CFG) as f:
        algo_cfg = yaml.load(f)

    task_cfg['env']['num_envs'] = 1
    task_cfg['env']['history_len'] = algo_cfg['history_len']

    env_fn = lambda: task_dict[task_cfg['name']](
        cfg=task_cfg, rl_device='cuda:0', sim_device='cuda:0',
        graphics_device_id=0, headless=True,
        virtual_screen_capture=False, force_render=False
    )
    env = EnvWrapper(env_fn)

    args = make_args(task_cfg, algo_cfg)
    args.device          = env.unwrapped.rl_device
    args.n_envs          = 1
    args.max_episode_len = env.unwrapped.max_episode_length
    args.num_stages      = env.unwrapped.num_stages
    args.obs_dim         = env.unwrapped.num_obs
    args.state_dim       = env.unwrapped.num_states - args.num_stages
    args.action_dim      = env.unwrapped.num_acts
    args.reward_dim      = env.unwrapped.num_rewards
    args.cost_dim        = env.unwrapped.num_costs
    args.action_bound_min = -np.ones(args.action_dim)
    args.action_bound_max =  np.ones(args.action_dim)
    args.n_steps         = algo_cfg['n_steps']
    args.n_total_steps   = task_cfg['n_total_steps']
    args.reward_names    = task_cfg['env']['reward_names']
    args.cost_names      = task_cfg['env']['cost_names']
    args.history_len     = env.unwrapped.history_len
    args.obs_sym_mat     = env.unwrapped.obs_sym_mat
    args.state_sym_mat   = env.unwrapped.state_sym_mat
    args.joint_sym_mat   = env.unwrapped.joint_sym_mat
    args.name            = 'h1backflip_comoppo'
    args.save_dir        = f"results/h1backflip_comoppo/seed_{SEED}"
    args.save_freq       = int(1e7)
    args.wandb_freq      = int(5e4)

    agent_args = deepcopy(args)
    for k, v in algo_cfg.items():
        agent_args.__dict__[k] = v
    agent = algo_dict[args.algo_name.lower()](agent_args)

    print(f"\n{'model':>14s} | {'flip%':>6s} | {'fail%':>6s} | {'ep_len':>6s} | {'stand':>5s} | {'sit':>5s} | {'jump':>5s} | {'air':>5s} | {'land':>5s} | {'reward':>8s}")
    print("-" * 105)

    best_flip = -1
    best_ckpt = None
    for ckpt in CHECKPOINTS:
        path = f"results/h1backflip_comoppo/seed_{SEED}/checkpoint/model_{ckpt}.pt"
        if not os.path.exists(path):
            print(f"{ckpt:>14,d} | not found")
            continue

        args.model_num = ckpt
        agent.load(ckpt)

        m = evaluate(ckpt, env, agent, args, N_EPISODES)
        s = m['stage']
        print(f"{ckpt:>14,d} | {m['flip_success_rate']*100:>5.1f}% | {m['fail_rate']*100:>5.1f}% | "
              f"{m['mean_ep_len']:>6.0f} | {s[0]:>5.3f} | {s[1]:>5.3f} | {s[2]:>5.3f} | {s[3]:>5.3f} | {s[4]:>5.3f} | "
              f"{m['mean_reward']:>8.2f}", flush=True)

        if m['flip_success_rate'] > best_flip:
            best_flip = m['flip_success_rate']
            best_ckpt = ckpt

    print(f"\n==> Best checkpoint: model_{best_ckpt}.pt  (flip success {best_flip*100:.1f}%)")


if __name__ == '__main__':
    main()
