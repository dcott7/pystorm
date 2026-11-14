"""Connection settings for database servers."""

from __future__ import annotations

import os
from typing import Mapping, NamedTuple, Optional

DEFAULT_HOST = "localhost"
DEFAULT_PORT = 3306

ENV_HOST = "PYSTORM_HOST"
ENV_PORT = "PYSTORM_PORT"
ENV_USER = "PYSTORM_USER"
ENV_PASSWORD = "PYSTORM_PASSWORD"


class ConnectionSpec(NamedTuple):
    """Where a database is and how to log in.

    Most simulation database servers need no login, so ``user`` and
    ``password`` default to ``None``. pystorm never writes these values to
    disk.
    """

    database: str
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    user: Optional[str] = None
    password: Optional[str] = None

    @classmethod
    def resolve(
        cls,
        database: str,
        host: Optional[str] = None,
        port: Optional[int] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        environ: Optional[Mapping[str, str]] = None,
    ) -> "ConnectionSpec":
        """Fill unset values from environment variables, then defaults.

        The variables are ``PYSTORM_HOST``, ``PYSTORM_PORT``,
        ``PYSTORM_USER`` and ``PYSTORM_PASSWORD``. An explicit argument
        always wins.
        """
        env = os.environ if environ is None else environ
        env_port = env.get(ENV_PORT)
        return cls(
            database=database,
            host=host or env.get(ENV_HOST) or DEFAULT_HOST,
            port=port if port is not None else (int(env_port) if env_port else DEFAULT_PORT),
            user=user if user is not None else env.get(ENV_USER),
            password=password if password is not None else env.get(ENV_PASSWORD),
        )

    @property
    def location(self) -> str:
        """``host:port``, for display."""
        return "{}:{}".format(self.host, self.port)
