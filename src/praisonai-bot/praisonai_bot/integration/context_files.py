"""The bot's loader of instruction files, kept for its import path.

It runs the source of :mod:`praisonaiagents.memory.instruction_files` in this module, so its
names are its own, and it can be pickled and reloaded, as when the bot had a file of its own.
The one difference from the core is that the user-global ``AGENTS.md`` is read from
``PRAISONAI_HOME``.
"""
try:
    from praisonaiagents.memory import instruction_files as _core
except ImportError as exc:
    import logging

    # Some callers skip this module silently when it cannot be imported.
    _message = (
        "Instruction files (AGENTS.md, CLAUDE.md, --instructions) are not loaded: "
        "upgrade praisonaiagents to a release newer than 1.15.0"
    )
    logging.getLogger(__name__).warning(_message)
    raise ImportError(_message) from exc

exec(_core.__spec__.loader.get_code(_core.__name__), globals())


def _user_dir():
    from praisonai_bot._paths import praisonai_home

    return praisonai_home()
