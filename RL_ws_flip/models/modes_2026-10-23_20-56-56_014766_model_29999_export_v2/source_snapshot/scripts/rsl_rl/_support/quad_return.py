"""Run preparation, state-bank provenance and return-policy evaluation."""
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
from .profiles import SCRIPT_DIR, log_root
from .biped import latest_checkpoint


def bank_for_checkpoint(checkpoint):
    path = Path(checkpoint).resolve().parent / 'params/standing_states.pt'
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint requires its original state bank: {path}')
    return path


def biped_bank_for_checkpoint(checkpoint):
    """Keep old nominal-reset checkpoints playable; never hide a lost new bank."""
    from .teachers import read_config
    checkpoint = Path(checkpoint).resolve()
    config = checkpoint.parent / 'params/env.yaml'
    saved = read_config(config) if config.is_file() else {}
    bank = checkpoint.parent / 'params/standing_states.pt'
    if saved.get('standing_states_path') or bank.is_file():
        return bank_for_checkpoint(checkpoint)
    return None


def prepare_training(args):
    """Collect before AppLauncher: source and training use separate simulator processes."""
    root = Path(args.log_root) if args.log_root else log_root(args.training_profile)
    run = root.resolve() / datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
    output = run / 'params/standing_states.pt'
    output.parent.mkdir(parents=True)
    if args.resume_path:
        source = (biped_bank_for_checkpoint(args.resume_path) if args.training_profile == 'biped'
                  else bank_for_checkpoint(args.resume_path))
        if source is None:
            # A legacy biped resume retains its original reset distribution.
            args.state_bank, args.prepared_run = None, str(run)
            return
    elif args.state_bank:
        source = Path(args.state_bank).resolve()
    else:
        source = None
    if source is not None:
        if not source.is_file():
            raise FileNotFoundError(f'Standing state bank missing: {source}')
        shutil.copy2(source, output)
        if source.with_suffix('.json').is_file():
            shutil.copy2(source.with_suffix('.json'),output.with_suffix('.json'))
    else:
        checkpoint = latest_checkpoint(log_root('stand_hold')) if args.stand_checkpoint in (None,'latest') else Path(args.stand_checkpoint).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        print(f'[INFO] Frozen stand_hold source: {checkpoint}',flush=True)
        result = subprocess.run([sys.executable,'-u','-m','_support.collect_stand_states',
                                 '--checkpoint',str(checkpoint),'--output',str(output),
                                 '--device',args.device,'--seed',str(args.seed),'--headless'],cwd=SCRIPT_DIR)
        # Kit may exit with zero after a traceback: require the validated artifact.
        if result.returncode or not output.is_file():
            raise RuntimeError('Standing-state collection failed; training was not started.')
    args.state_bank, args.prepared_run = str(output), str(run)


def evaluate(wrapped, policy, seconds):
    import torch
    env = wrapped.unwrapped
    before = {k:v.clone() for k,v in env._return_stats.items()}
    with torch.inference_mode():
        # A deterministic seed chooses the same bank rows for comparisons.
        torch.manual_seed(42)
        wrapped.reset()
        for _ in range(max(round(seconds/env.step_dt),env.max_episode_length)):
            obs,_ = wrapped.get_observations()
            wrapped.step(policy(obs))
    s = {k:(v-before[k]).item() for k,v in env._return_stats.items()}
    return dict(**s, success_rate=s['completed_successes']/max(s['completed'],1),
                mean_return_time=s['return_time_sum']/max(s['successes'],1),
                hold_5s_rate=s['hold_passed']/max(s['hold_evaluated'],1),
                body_contact_rate=s['body_contact_steps']/max(s['sample_steps'],1),
                calf_contact_rate=s['calf_contact_steps']/max(s['sample_steps'],1))
