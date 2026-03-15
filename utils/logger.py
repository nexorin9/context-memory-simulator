"""
Logger Utility

定义日志配置。
"""

import logging
import os
from typing import Optional


def setup_logger(
    name: Optional[str] = None,
    level: str = "INFO",
    log_file: Optional[str] = None,
) -> logging.Logger:
    """
    设置日志记录器。

    Args:
        name: 日志器名称
        level: 日志级别 ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')
        log_file: 日志文件路径（可选）

    Returns:
        配置好的 logger 实例
    """
    # 创建 logger
    logger_name = name or "simulator"
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    # 日志格式
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # 控制台 handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件 handler（可选）
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# 默认 logger
default_logger = setup_logger(
    name="simulator",
    level="INFO",
    log_file="logs/simulator.log",
)


if __name__ == "__main__":
    # 测试日志
    logger = default_logger
    logger.info("Logger test - info message")
    logger.warning("Logger test - warning message")
    logger.error("Logger test - error message")
    print("Logger setup test completed!")
