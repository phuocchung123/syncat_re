"""Replace an artifact only after its new contents have been written."""

from contextlib import contextmanager
import os
import tempfile


@contextmanager
def atomic_output_path(path):
    """Yield a same-directory temporary path and replace ``path`` on success.

    Writers must close their file handles before returning from the context.
    Write or replace failures preserve the previous destination and remove the
    temporary file when Python can run cleanup. This relies on the destination
    filesystem's rename semantics; it does not guarantee remote/cloud syncing.
    """
    destination = os.path.abspath(os.fspath(path))
    directory = os.path.dirname(destination)
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=directory,
        prefix=".%s." % os.path.basename(destination),
        suffix=".tmp",
    )
    os.close(descriptor)
    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
