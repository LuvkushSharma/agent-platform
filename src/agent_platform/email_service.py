"""Transactional email port and responsive Northstar email templates."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import Protocol

from agent_platform.config import settings


class EmailSender(Protocol):
    def send(self, *, to: str, subject: str, html: str, text: str) -> None: ...


@dataclass(frozen=True)
class ResendEmailSender:
    api_key: str
    from_email: str

    def send(self, *, to: str, subject: str, html: str, text: str) -> None:
        try:
            import resend
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise RuntimeError("Install resend to send account emails") from exc
        resend.api_key = self.api_key
        resend.Emails.send({"from": self.from_email, "to": [to], "subject": subject, "html": html, "text": text})


def get_email_sender() -> EmailSender:
    api_key = settings.resend_api_key.get_secret_value().strip()
    if not api_key:
        raise RuntimeError("RESEND_API_KEY is not configured")
    if not settings.resend_from_email.strip():
        raise RuntimeError("RESEND_FROM_EMAIL is not configured")
    return ResendEmailSender(api_key=api_key, from_email=settings.resend_from_email.strip())


def _shell(*, eyebrow: str, title: str, intro: str, button: str, url: str, footer: str) -> str:
    safe_title, safe_intro, safe_button, safe_url = map(escape, (title, intro, button, url))
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light"><title>{safe_title}</title>
<style>
@media(max-width:600px){{.outer{{padding:20px 12px!important}}.card{{padding:30px 23px!important;border-radius:20px!important}}.title{{font-size:32px!important;line-height:1.12!important}}.cta{{display:block!important;text-align:center!important}}}}
@media(prefers-reduced-motion:no-preference){{.spark{{animation:glow 3s ease-in-out infinite alternate}}@keyframes glow{{from{{box-shadow:0 0 0 5px #eaf6ef,0 10px 24px #087f6c20}}to{{box-shadow:0 0 0 9px #eaf6ef,0 12px 32px #087f6c35}}}}}}
</style></head>
<body style="margin:0;background:#f3f7f3;color:#192d24;font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif">
<div style="display:none;max-height:0;overflow:hidden;opacity:0">{safe_intro}</div>
<table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="background:#f3f7f3"><tr><td class="outer" align="center" style="padding:48px 20px">
<table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="max-width:600px"><tr><td style="padding:0 8px 18px">
<table role="presentation" cellspacing="0" cellpadding="0"><tr><td class="spark" style="width:42px;height:42px;text-align:center;vertical-align:middle;border-radius:14px;background:#078873;color:#fff;font-size:23px;font-weight:700">✳</td><td style="padding-left:12px;color:#192d24;font-size:20px;font-weight:750;letter-spacing:-.7px">northstar <span style="padding-left:4px;color:#8a97a0;font-size:10px;letter-spacing:2px">STUDIO</span></td></tr></table>
</td></tr><tr><td class="card" style="padding:42px 46px;border:1px solid #dce8df;border-radius:26px;background:#fff;box-shadow:0 16px 55px #173a2810">
<div style="margin-bottom:17px;color:#71877a;font-size:11px;font-weight:750;letter-spacing:2.5px;text-transform:uppercase">{escape(eyebrow)}</div>
<h1 class="title" style="margin:0 0 18px;color:#183126;font-size:40px;line-height:1.08;letter-spacing:-1.8px">{safe_title}</h1>
<p style="margin:0 0 28px;color:#63776a;font-size:16px;line-height:1.7">{safe_intro}</p>
<table role="presentation" cellspacing="0" cellpadding="0" border="0"><tr><td class="cta" style="border-radius:13px;background:#078873"><a href="{safe_url}" style="display:inline-block;padding:15px 23px;border:1px solid #078873;border-radius:13px;background:#078873;color:#fff;font-size:15px;font-weight:700;text-decoration:none">{safe_button} &nbsp; →</a></td></tr></table>
<p style="margin:25px 0 0;color:#839188;font-size:12px;line-height:1.65">If the button doesn’t work, copy this link into your browser:<br><a href="{safe_url}" style="color:#087f6c;overflow-wrap:anywhere">{safe_url}</a></p>
<div style="height:1px;margin:28px 0 18px;background:#e8eee9"></div><p style="margin:0;color:#8a978e;font-size:12px;line-height:1.6">{escape(footer)}</p>
</td></tr><tr><td style="padding:19px 8px 0;color:#89968d;font-size:11px;line-height:1.6">Northstar Studio · Make your ideas work for you.<br>This is an account security email. Replies are not monitored.</td></tr></table>
</td></tr></table></body></html>'''


def verification_email(url: str) -> tuple[str, str, str]:
    subject = "One quick step to open your Northstar workspace"
    intro = "Your workspace is ready to take shape. Confirm this email address and you’ll be able to sign in and make it yours."
    html = _shell(eyebrow="WELCOME TO NORTHSTAR", title="Your workspace starts here.", intro=intro, button="Verify my email", url=url, footer="This verification link expires in 24 hours. If you didn’t create a Northstar account, you can safely ignore this message.")
    text = f"Your Northstar workspace is ready. Verify your email: {url}\n\nThis link expires in 24 hours. If you didn’t create this account, ignore this email."
    return subject, html, text


def password_reset_email(url: str) -> tuple[str, str, str]:
    subject = "A secure link to reset your Northstar password"
    intro = "We received a request to reset the password for your Northstar account. Use the button below to choose a new one."
    html = _shell(eyebrow="ACCOUNT SECURITY", title="Let’s get you back in.", intro=intro, button="Choose a new password", url=url, footer="This secure link expires in 30 minutes and can only be used once. If you didn’t request a password reset, you can ignore this email; your password will stay the same.")
    text = f"Reset your Northstar password: {url}\n\nThis secure link expires in 30 minutes and can only be used once. If you didn’t request a reset, ignore this email."
    return subject, html, text
