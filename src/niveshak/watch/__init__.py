# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Daily portfolio watchdog, alert deduplication, Telegram/Webex notifiers, and macOS launchd scheduling."""

from niveshak.watch.monitor import WatchAlert, WatchReport, WatchStore, run_watch
from niveshak.watch.notify import (
    dispatch_markdown,
    dispatch_notifications,
    flush_failed_alerts,
    format_report_markdown,
    format_scan_digest,
    load_dotenv,
    notify_failure,
    send_test_notification,
)

__all__ = [
    "WatchAlert",
    "WatchReport",
    "WatchStore",
    "dispatch_markdown",
    "dispatch_notifications",
    "flush_failed_alerts",
    "format_report_markdown",
    "format_scan_digest",
    "load_dotenv",
    "notify_failure",
    "run_watch",
    "send_test_notification",
]
