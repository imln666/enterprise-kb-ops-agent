#让注解延迟求值，避免 Python 版本差异导致的前向引用问题，对 pyright 也友好。
from __future__ import annotations


import logging
import sys
#ContextVar 是异步安全的上下文变量，适合存 trace_id，不同请求互不串。
from contextvars import ContextVar

import structlog.contextvars

trace_id_var: ContextVar[str] = ContextVar("trace_id", default="-")


def bind_trace_id(trace_id: str) -> None:
    trace_id_var.set(trace_id)
    structlog.contextvars.bind_contextvars(trace_id=trace_id) #把 trace_id 绑定到 structlog 的上下文，后续同一异步上下文里的每条日志自动带这个字段。


def clear_trace_id() -> None:
    structlog.contextvars.clear_contextvars()
    trace_id_var.set("-")


def configure_logging(level: str = "INFO") -> None:
    #配置标准库日志（第三方库可能用标准库），输出到 stdout。
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO)
    )
    #定义日志处理管道
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars, #合并上下文变量（trace_id
            structlog.processors.add_log_level, #添加日志级别
            structlog.processors.TimeStamper(fmt="iso"), #添加 ISO 时间戳
            structlog.processors.JSONRenderer(ensure_ascii=False), #输出 JSON 行，保留中文可读
        ],
        #按级别过滤
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        #把日志写到 stdout
        logger_factory=structlog.PrintLoggerFactory(),
        #性能优化，首次获取 logger 后缓存
        cache_logger_on_first_use=True
    )

#返回带名称的绑定 logger，后续 logger.info("...", key=value) 输出结构化 JSON。
def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)