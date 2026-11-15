import unittest
from datetime import datetime, timezone
from audit_power_states import power_intervals


class PowerTests(unittest.TestCase):
    def test_full_sleep_and_restricted_intervals_are_separate(self):
        log='\n'.join([
            '2026-11-14 07:00:00 +0000 Sleep               Entering Sleep state',
            '2026-11-14 07:00:02 +0000 Wake Requests       not a state change',
            '2026-11-14 07:00:10 +0000 DarkWake            DarkWake from Deep Idle',
            '2026-11-14 07:00:15 +0000 Sleep               Entering DarkWake state',
            '2026-11-14 07:00:25 +0000 Wake                FullWake'])
        intervals=power_intervals(log,datetime.now(timezone.utc))
        self.assertEqual([(s,(b-a).total_seconds()) for a,b,s in intervals],
                         [('full_sleep',10),('restricted_darkwake',5),('restricted_darkwake',10)])

    def test_attempt_can_begin_inside_existing_darkwake(self):
        log='\n'.join([
            '2026-11-14 07:32:24 +0000 DarkWake            DarkWake from Deep Idle',
            '2026-11-14 07:46:00 +0000 Sleep               Entering Sleep state'])
        start=datetime(2026,11,14,7,34,43,tzinfo=timezone.utc)
        end=datetime(2026,11,14,7,44,49,tzinfo=timezone.utc)
        intervals=power_intervals(log,datetime(2026,11,14,7,50,tzinfo=timezone.utc))
        overlap=sum((min(b,end)-max(a,start)).total_seconds() for a,b,s in intervals
                    if s=='restricted_darkwake' and a<end and b>start)
        self.assertEqual(overlap,606)

    def test_equal_second_order_is_preserved(self):
        log='\n'.join([
            '2026-11-14 07:00:00 +0000 Sleep               Entering Sleep state',
            '2026-11-14 07:00:00 +0000 DarkWake            DarkWake from Deep Idle',
            '2026-11-14 07:00:00 +0000 Wake                FullWake'])
        self.assertEqual([(b-a).total_seconds() for a,b,_ in power_intervals(log,datetime.now(timezone.utc))],[0,0])


if __name__=='__main__':unittest.main()
