import unittest
from datetime import datetime, timezone
from audit_environment_timing import sleep_intervals


class TimingTests(unittest.TestCase):
    def test_full_wake_closes_sleep_and_wake_requests_do_not(self):
        log = "\n".join([
            "2026-11-14 10:00:00 -0500 Sleep               Entering Sleep state due to 'Clamshell Sleep'",
            "2026-11-14 10:00:02 -0500 Wake Requests       not a power-state event",
            "2026-11-14 10:00:10 -0500 Wake                DarkWake to FullWake from Deep Idle",
        ])
        values = sleep_intervals(log, datetime.now(timezone.utc))
        self.assertEqual([(b-a).total_seconds() for a,b,_ in values], [10])

    def test_same_second_events_keep_log_order(self):
        log = "\n".join([
            "2026-11-14 10:00:00 -0500 Sleep               Entering Sleep state due to 'Clamshell Sleep'",
            "2026-11-14 10:00:00 -0500 DarkWake            DarkWake from Deep Idle",
        ])
        values = sleep_intervals(log, datetime(2026,11,14,15,1,tzinfo=timezone.utc))
        self.assertEqual([(b-a).total_seconds() for a,b,_ in values], [0])

    def test_restricted_darkwake_is_not_reported_as_full_sleep(self):
        log = "\n".join([
            "2026-11-14 10:00:00 -0500 Sleep               Entering DarkWake state due to 'Clamshell Sleep'",
            "2026-11-14 10:00:10 -0500 Wake                DarkWake to FullWake from Deep Idle",
        ])
        self.assertEqual(sleep_intervals(log, datetime.now(timezone.utc)), [])


if __name__ == '__main__':
    unittest.main()
