from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage

from src.schemas.output_contracts import EmailDeliveryResult

# TODO STEP 1: Read SMTP configuration from environment at service init.
# TODO STEP 2: Expose readiness check for conditional email enablement.
# TODO STEP 3: Build and send report email through SMTP transport.
# TODO STEP 4: Return structured EmailDeliveryResult for orchestration.
# TODO STEP 5: Fail safely with error_message when provider/send fails.


class SmtpEmailSender:
    """
    SMTP-backed email sender.

    Required env vars:
    - SMTP_HOST
    - SMTP_PORT (optional, default 587)
    - SMTP_USERNAME
    - SMTP_PASSWORD
    - SMTP_FROM
    """

    def __init__(self) -> None:
        self.host = os.getenv("SMTP_HOST", "")
        self.port = int(os.getenv("SMTP_PORT", "587"))
        self.username = os.getenv("SMTP_USERNAME", "")
        self.password = os.getenv("SMTP_PASSWORD", "")
        self.sender = os.getenv("SMTP_FROM", "")

    def is_configured(self) -> bool:
        return all([self.host, self.username, self.password, self.sender])

    async def send_report(
        self,
        recipient_email: str,
        subject: str,
        markdown_body: str,
    ) -> EmailDeliveryResult:
        if not self.is_configured():
            return EmailDeliveryResult(
                attempted=False,
                sent=False,
                error_message=None,
            )

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self.sender
        msg["To"] = recipient_email
        msg.set_content(markdown_body)

        try:
            with smtplib.SMTP(self.host, self.port, timeout=20) as smtp:
                smtp.starttls()
                smtp.login(self.username, self.password)
                smtp.send_message(msg)
            return EmailDeliveryResult(
                attempted=True,
                sent=True,
                provider_message_id=f"smtp:{recipient_email}",
                error_message=None,
            )
        except Exception as exc:  # noqa: BLE001
            return EmailDeliveryResult(
                attempted=True,
                sent=False,
                error_message=str(exc),
            )
