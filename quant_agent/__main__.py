"""quant_agent 入口 — python -m quant_agent."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="任务自适应量化 Agent — 让量化模型越用越好用"
    )
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="配置文件路径 (YAML)"
    )
    parser.add_argument(
        "--max-iterations", type=int, default=0,
        help="最大迭代次数 (0=无限)"
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="只加载配置并打印，不启动 Agent"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger("quant_agent")

    from .config.loader import load_config

    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)

    config = load_config(config_path)
    logger.info(f"Config loaded from {config_path}")
    logger.info(f"  target_platform: {config.hardware.target_platform}")
    logger.info(f"  peak_memory_gb: {config.hardware.peak_memory_gb}")
    logger.info(f"  model: {config.model.model_name_or_path or '(not set)'}")
    logger.info(f"  llm_enabled: {config.llm_enabled}")

    if args.dry_run:
        logger.info("Dry run — config is valid. Exiting.")
        return

    from .core.agent_loop import AgentLoop

    agent = AgentLoop(config)
    logger.info("Agent initialized. Starting main loop...")

    try:
        agent.run(max_iterations=args.max_iterations)
    except KeyboardInterrupt:
        logger.info("Agent stopped by user.")
    except Exception:
        logger.exception("Agent crashed:")
        sys.exit(1)


if __name__ == "__main__":
    main()
