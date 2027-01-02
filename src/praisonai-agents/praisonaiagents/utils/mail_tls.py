"""TLS settings for connections to a mail server."""

from __future__ import annotations

import os
from contextlib import contextmanager

from praisonaiagents._logging import get_logger

logger = get_logger(__name__)


@contextmanager
def mail_tls(host: str):
    """TLS context for the mail server ``host``, whose certificate is checked.

    ``EMAIL_CA_FILE`` names a PEM file with the certificate of a server that has its own,
    or of the CA that signed it. It is trusted next to the usual CAs. Without it, a server
    on this machine, such as ProtonMail Bridge, may use any certificate.
    """
    import ssl
    from ..gateway.protocols import is_loopback

    ctx = ssl.create_default_context()
    ca_file = os.environ.get("EMAIL_CA_FILE", "").strip()
    own_certificate = not ca_file and is_loopback(host)
    # some Python installs come without CAs
    if not own_certificate and not ctx.cert_store_stats()["x509_ca"]:
        try:
            import certifi
            ctx.load_verify_locations(cafile=certifi.where())
        except ImportError:
            logger.debug("certifi is not installed; using the system CAs only")
    if ca_file:
        try:
            ctx.load_verify_locations(cafile=os.path.expanduser(ca_file))
        except OSError as e:
            raise ValueError(f"EMAIL_CA_FILE: cannot read a PEM certificate from {ca_file}: {e}") from e
        # The file may hold the server's own or an intermediate certificate, or an older private CA.
        ctx.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
        ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
    elif own_certificate:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    try:
        yield ctx
    except ssl.SSLCertVerificationError as e:
        raise ConnectionError(
            f"The certificate of mail server {host} was not accepted: {e.verify_message}. If the server has "
            "its own certificate, set EMAIL_CA_FILE to the path of that certificate or its CA (PEM)."
        ) from e
