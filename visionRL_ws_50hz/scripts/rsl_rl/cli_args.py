"""Command-line options shared by parkour training and playback."""


def add_rsl_rl_args(parser, *, training=False):
    group = parser.add_argument_group("parkour")
    group.add_argument("--experiment_name", default="b2_parkour", help="Experiment folder under logs/rsl_rl.")
    if training:
        group.add_argument("--run_name", default=None, help="Suffix for a new training run.")
        group.add_argument("--resume", action="store_true", help="Resume teacher PPO training.")
        group.add_argument("--log_interval", type=int, default=10, help="Console output interval; TensorBoard keeps every iteration.")
    group.add_argument("--load_run", default=None, help="Run name or regular expression for checkpoint selection.")
    group.add_argument("--checkpoint", default=None, help="Explicit teacher .pt path.")


def update_rsl_rl_cfg(agent_cfg, args):
    agent_cfg.experiment_name = args.experiment_name
    if args.load_run is not None:
        agent_cfg.load_run = args.load_run
    agent_cfg.resume = getattr(args, "resume", False)
    if getattr(args, "seed", None) is not None:
        agent_cfg.seed = args.seed
    if getattr(args, "device", None) is not None:
        agent_cfg.device = args.device
    if getattr(args, "max_iterations", None) is not None:
        agent_cfg.max_iterations = args.max_iterations
    if hasattr(args, "log_interval"):
        if args.log_interval < 1:
            raise ValueError("log_interval must be positive")
        agent_cfg.log_interval = args.log_interval
    return agent_cfg
