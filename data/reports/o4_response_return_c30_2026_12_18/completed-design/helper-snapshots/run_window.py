"""Reserve complete capture/grading time without crossing protected jobs."""
from datetime import timedelta

def fits(now, seconds):
    if (1,30)<=(now.hour,now.minute)<(5,30):
        return False
    protected=now.replace(hour=1,minute=30,second=0,microsecond=0)
    if protected<=now:protected+=timedelta(days=1)
    return now+timedelta(seconds=seconds)<protected
